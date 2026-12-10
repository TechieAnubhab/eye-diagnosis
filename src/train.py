import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from tqdm import tqdm

if __package__:
    from .dataset import DEFAULT_RAW_DIR, get_dataloaders
    from .evaluate import evaluate_model
    from .model import (
        build_model,
        get_default_img_size,
        get_parameter_groups,
        get_supported_models,
        load_checkpoint,
        save_checkpoint,
        set_train_mode_preserving_frozen_bn,
        unfreeze_backbone,
    )
else:
    from dataset import DEFAULT_RAW_DIR, get_dataloaders
    from evaluate import evaluate_model
    from model import (
        build_model,
        get_default_img_size,
        get_parameter_groups,
        get_supported_models,
        load_checkpoint,
        save_checkpoint,
        set_train_mode_preserving_frozen_bn,
        unfreeze_backbone,
    )

PROJECT_DIR = Path(__file__).resolve().parent.parent


def calculate_class_weights(train_labels, num_classes, device):
    """Computes balanced class weights to handle imbalanced dataset distribution."""
    y_arr = np.asarray(train_labels, dtype=np.int64)
    classes = np.unique(y_arr)
    weights = compute_class_weight("balanced", classes=classes, y=y_arr)

    full_weights = np.ones(num_classes, dtype=np.float32)
    for cls_idx, w in zip(classes, weights):
        full_weights[int(cls_idx)] = float(w)

    weight_tensor = torch.tensor(full_weights, dtype=torch.float32, device=device)
    print(f"[+] Computed Class Weights for Loss Function: {weight_tensor.cpu().numpy().round(3)}")
    return weight_tensor


def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None, max_grad_norm=1.0, show_progress=True):
    set_train_mode_preserving_frozen_bn(model)
    running_loss = 0.0
    correct = 0
    total = 0
    amp_enabled = scaler is not None and scaler.is_enabled()

    iterator = tqdm(dataloader, desc="  Train", leave=False, disable=not show_progress)
    for images, targets in iterator:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images)
            loss = criterion(outputs, targets)

        if amp_enabled:
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_grad_norm
                )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_grad_norm
                )
            optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size
        iterator.set_postfix(loss=f"{running_loss / total:.4f}", acc=f"{correct / total * 100:.1f}%")

    return running_loss / total, correct / total


def validate_epoch(model, dataloader, criterion, device, show_progress=False):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    iterator = tqdm(dataloader, desc="  Val  ", leave=False, disable=not show_progress)
    with torch.no_grad():
        for images, targets in iterator:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, targets)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == targets).sum().item()
            total += batch_size

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    epoch_macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return epoch_loss, epoch_acc, epoch_macro_f1


def _is_better_checkpoint(val_loss, val_macro_f1, best_val_loss, best_val_macro_f1, selection_metric):
    if selection_metric == "macro_f1":
        if val_macro_f1 > best_val_macro_f1 + 1e-4:
            return True
        if abs(val_macro_f1 - best_val_macro_f1) <= 1e-4 and val_loss < best_val_loss:
            return True
        return False
    return val_loss < best_val_loss


def _plot_training_history(history, phase1_epochs, output_dir):
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    epochs_axis = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(epochs_axis, history["train_loss"], label="Train Loss", color="navy", marker="o", ms=3)
    axes[0].plot(epochs_axis, history["val_loss"], label="Val Loss", color="crimson", linestyle="--", marker="s", ms=3)
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_axis, [a * 100 for a in history["train_acc"]], label="Train Acc (%)", color="navy", marker="o", ms=3)
    axes[1].plot(epochs_axis, [a * 100 for a in history["val_acc"]], label="Val Acc (%)", color="crimson", linestyle="--", marker="s", ms=3)
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs_axis, [f * 100 for f in history["val_macro_f1"]], label="Val Macro F1 (%)", color="darkgreen", marker="o", ms=3)
    axes[2].set_title("Validation Macro F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1 (%)")
    axes[2].grid(True, alpha=0.3)

    if 0 < phase1_epochs < len(epochs_axis):
        for ax in axes:
            ax.axvline(x=phase1_epochs + 0.5, color="gray", linestyle=":", linewidth=1.2, label="Fine-Tuning Start")
    for ax in axes:
        ax.legend()

    plt.tight_layout()
    curve_path = os.path.join(plots_dir, "training_curves.png")
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"[+] Saved Training Curves plot to: {curve_path}")


def train_model(
    data_dir,
    model_name="efficientnet_b0",
    epochs_phase1=5,
    epochs_phase2=5,
    batch_size=32,
    lr=1e-3,
    seed=42,
    img_size=None,
    num_workers=0,
    output_dir=None,
    pretrained=True,
    crop_fundus=True,
    label_smoothing=0.05,
    patience=4,
    unfreeze_layers=2,
    selection_metric="macro_f1",
    use_amp=True,
    show_progress=True,
):
    """
    Two-phase transfer learning pipeline:
      Phase 1: Train classification head with frozen backbone & frozen BatchNorm stats.
      Phase 2: Reload best Phase 1 checkpoint, unfreeze top backbone stages, and fine-tune
               with differential learning rates + cosine annealing + early stopping.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if output_dir is None:
        output_dir = str(PROJECT_DIR)
    os.makedirs(output_dir, exist_ok=True)

    if img_size is None:
        img_size = get_default_img_size(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if device.type == "cuda" else None
    print(f"\n[+] Training '{model_name}' (img_size={img_size}) on Device: {device} (AMP={amp_enabled})")

    loaders = get_dataloaders(
        data_dir,
        batch_size=batch_size,
        img_size=img_size,
        seed=seed,
        num_workers=num_workers,
        crop_fundus=crop_fundus,
    )
    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]
    class_names = loaders["class_names"]
    class_to_idx = loaders["class_to_idx"]
    num_classes = len(class_names)

    class_weights = calculate_class_weights(loaders["train_labels"], num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_base=True,
    )
    model.to(device)

    models_dir = os.path.join(output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    best_model_path = os.path.join(models_dir, "eye_disease_model.pth")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_macro_f1": []}
    best_val_loss = float("inf")
    best_val_macro_f1 = -1.0
    total_epochs = epochs_phase1 + epochs_phase2

    print("\n==========================================")
    print("  STEP 3: TRAINING PIPELINE")
    print("==========================================")

    if epochs_phase1 > 0:
        print(f"Phase 1: Training Classification Head ({epochs_phase1} Epochs, lr={lr})")
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs_phase1), eta_min=lr / 20
        )

        no_improve = 0
        for epoch in range(1, epochs_phase1 + 1):
            t0 = time.time()
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, scaler=scaler, show_progress=show_progress
            )
            val_loss, val_acc, val_f1 = validate_epoch(model, val_loader, criterion, device)
            scheduler.step()
            elapsed = time.time() - t0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["val_macro_f1"].append(val_f1)

            improved = _is_better_checkpoint(
                val_loss, val_f1, best_val_loss, best_val_macro_f1, selection_metric
            )
            marker = ""
            if improved:
                best_val_loss = val_loss
                best_val_macro_f1 = val_f1
                save_checkpoint(
                    best_model_path,
                    model,
                    model_name=model_name,
                    class_names=class_names,
                    class_to_idx=class_to_idx,
                    img_size=img_size,
                    crop_fundus=crop_fundus,
                    epoch=epoch,
                    best_val_loss=val_loss,
                    best_val_macro_f1=val_f1,
                )
                no_improve = 0
                marker = " *"
            else:
                no_improve += 1

            print(
                f"Epoch {epoch:02d}/{total_epochs:02d} [{elapsed:.1f}s] - "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
                f"Val Macro F1: {val_f1*100:.2f}%{marker}"
            )

            if patience and no_improve >= patience:
                print(f"[!] Phase 1 early stopping triggered after {patience} epochs without improvement.")
                break

    phase1_ran = len(history["train_loss"])

    if epochs_phase2 > 0:
        if os.path.exists(best_model_path):
            print("[+] Reloading best Phase 1 checkpoint before Phase 2 fine-tuning...")
            model, _ = load_checkpoint(
                best_model_path,
                device=device,
                fallback_model_name=model_name,
                fallback_class_names=class_names,
                fallback_img_size=img_size,
            )

        head_lr = lr / 5.0
        backbone_lr = lr / 20.0
        print(
            f"\nPhase 2: Fine-Tuning Top {unfreeze_layers} Backbone Stage(s) "
            f"({epochs_phase2} Epochs, backbone_lr={backbone_lr:.1e}, head_lr={head_lr:.1e})"
        )
        model = unfreeze_backbone(model, model_name=model_name, unfreeze_layers_count=unfreeze_layers)
        param_groups = get_parameter_groups(model, model_name, head_lr=head_lr, backbone_lr=backbone_lr)
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs_phase2), eta_min=backbone_lr / 10
        )

        no_improve = 0
        for step in range(1, epochs_phase2 + 1):
            epoch = phase1_ran + step
            t0 = time.time()
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, device, scaler=scaler, show_progress=show_progress
            )
            val_loss, val_acc, val_f1 = validate_epoch(model, val_loader, criterion, device)
            scheduler.step()
            elapsed = time.time() - t0

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["val_macro_f1"].append(val_f1)

            improved = _is_better_checkpoint(
                val_loss, val_f1, best_val_loss, best_val_macro_f1, selection_metric
            )
            marker = ""
            if improved:
                best_val_loss = val_loss
                best_val_macro_f1 = val_f1
                save_checkpoint(
                    best_model_path,
                    model,
                    model_name=model_name,
                    class_names=class_names,
                    class_to_idx=class_to_idx,
                    img_size=img_size,
                    crop_fundus=crop_fundus,
                    epoch=epoch,
                    best_val_loss=val_loss,
                    best_val_macro_f1=val_f1,
                )
                no_improve = 0
                marker = " *"
            else:
                no_improve += 1

            print(
                f"Epoch {epoch:02d}/{phase1_ran + epochs_phase2:02d} [{elapsed:.1f}s] - "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
                f"Val Macro F1: {val_f1*100:.2f}%{marker}"
            )

            if patience and no_improve >= patience:
                print(f"[!] Phase 2 early stopping triggered after {patience} epochs without improvement.")
                break

    if not os.path.exists(best_model_path):
        save_checkpoint(
            best_model_path,
            model,
            model_name=model_name,
            class_names=class_names,
            class_to_idx=class_to_idx,
            img_size=img_size,
            crop_fundus=crop_fundus,
            epoch=len(history["train_loss"]),
        )

    print(
        f"\n[+] Training complete! Best Val Macro F1: {best_val_macro_f1*100:.2f}% | "
        f"Best Val Loss: {best_val_loss:.4f}"
    )
    print(f"[+] Saved best model checkpoint to: {best_model_path}")

    history_path = os.path.join(output_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    if history["train_loss"]:
        _plot_training_history(history, phase1_ran, output_dir)

    best_model, _ = load_checkpoint(
        best_model_path,
        device=device,
        fallback_model_name=model_name,
        fallback_class_names=class_names,
        fallback_img_size=img_size,
    )
    metrics_dict = evaluate_model(best_model, test_loader, class_names, device, output_dir=output_dir)

    return best_model, metrics_dict


def main():
    parser = argparse.ArgumentParser(description="Train Retinal Eye Disease Classification Model.")
    parser.add_argument("--data-dir", default=DEFAULT_RAW_DIR, help="Path to raw dataset directory")
    parser.add_argument("--output-dir", default=str(PROJECT_DIR), help="Directory for checkpoints, plots, and metrics")
    parser.add_argument("--model", default="efficientnet_b0", choices=get_supported_models(), help="Backbone architecture")
    parser.add_argument("--epochs-phase1", type=int, default=5, help="Epochs for frozen-backbone head training")
    parser.add_argument("--epochs-phase2", type=int, default=5, help="Epochs for top-backbone fine-tuning")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=None, help="Input resolution (defaults to backbone recommendation)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (0 disables)")
    parser.add_argument("--unfreeze-layers", type=int, default=2, help="Number of top backbone stages to unfreeze in Phase 2")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--selection-metric", default="macro_f1", choices=["macro_f1", "val_loss"])
    parser.add_argument("--no-crop-fundus", action="store_true", help="Disable black border cropping")
    parser.add_argument("--no-pretrained", action="store_true", help="Train from random initialization")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA mixed precision")
    parser.add_argument("--no-progress", action="store_true", help="Hide tqdm progress bars")
    args = parser.parse_args()

    if not os.path.exists(args.data_dir):
        print(
            f"[-] Dataset directory '{args.data_dir}' does not exist.\n"
            "    Run 'python download_dataset.py' first or pass '--data-dir <path>'."
        )
        sys.exit(1)

    try:
        train_model(
            data_dir=args.data_dir,
            model_name=args.model,
            epochs_phase1=args.epochs_phase1,
            epochs_phase2=args.epochs_phase2,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            img_size=args.img_size,
            num_workers=args.num_workers,
            output_dir=args.output_dir,
            pretrained=not args.no_pretrained,
            crop_fundus=not args.no_crop_fundus,
            label_smoothing=args.label_smoothing,
            patience=args.patience,
            unfreeze_layers=args.unfreeze_layers,
            selection_metric=args.selection_metric,
            use_amp=not args.no_amp,
            show_progress=not args.no_progress,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[-] Cannot start training: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
