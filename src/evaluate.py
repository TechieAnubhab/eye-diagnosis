import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
import torch

if __package__:
    from .dataset import DEFAULT_RAW_DIR, get_dataloaders
    from .model import load_checkpoint
else:
    from dataset import DEFAULT_RAW_DIR, get_dataloaders
    from model import load_checkpoint

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _compute_specificity_per_class(cm):
    """Compute per-class specificity = TN / (TN + FP) from a square confusion matrix."""
    total = np.sum(cm)
    specificities = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        specificities.append(float(tn / denom) if denom > 0 else 0.0)
    return specificities


def _compute_and_plot_roc(all_targets, all_probs, class_names, plots_dir):
    """Compute One-vs-Rest ROC-AUC scores and save ROC curve plot if computable."""
    num_classes = len(class_names)
    y_bin = label_binarize(all_targets, classes=list(range(num_classes)))

    if num_classes == 2:
        y_bin = np.column_stack([1 - y_bin[:, 0], y_bin[:, 0]])

    per_class_auc = {}
    valid_aucs = []

    plt.figure(figsize=(8, 6))
    plotted_any = False

    for idx, name in enumerate(class_names):
        y_true_cls = y_bin[:, idx]
        if len(np.unique(y_true_cls)) < 2:
            per_class_auc[name] = None
            continue
        fpr, tpr, _ = roc_curve(y_true_cls, all_probs[:, idx])
        cls_auc = float(auc(fpr, tpr))
        per_class_auc[name] = round(cls_auc, 4)
        valid_aucs.append(cls_auc)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {cls_auc:.4f})")
        plotted_any = True

    macro_auc = None
    try:
        if len(np.unique(all_targets)) == num_classes:
            macro_auc = round(
                float(roc_auc_score(all_targets, all_probs, multi_class="ovr", average="macro")),
                4,
            )
        elif valid_aucs:
            macro_auc = round(float(np.mean(valid_aucs)), 4)
    except ValueError:
        macro_auc = round(float(np.mean(valid_aucs)), 4) if valid_aucs else None

    if plotted_any:
        plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Chance (AUC = 0.50)")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontsize=11)
        plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11)
        title = "One-vs-Rest ROC Curves (Held-Out Test Set)"
        if macro_auc is not None:
            title += f"\nMacro OvR AUC = {macro_auc:.4f}"
        plt.title(title, fontsize=13, pad=10)
        plt.legend(loc="lower right", fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        roc_path = os.path.join(plots_dir, "roc_curves.png")
        plt.savefig(roc_path, dpi=300)
        print(f"[+] Saved ROC Curves plot to: {roc_path}")

    plt.close()
    return macro_auc, per_class_auc


def evaluate_model(model, test_loader, class_names, device, output_dir="."):
    """
    Evaluates the model on the held-out test set and exports metrics.json,
    a raw + normalized confusion matrix plot, and OvR ROC curves.
    """
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    print("\n==========================================")
    print("  STEP 4: EVALUATION ON HELD-OUT TEST SET")
    print("==========================================")
    print(f"  Total Test Samples: {len(test_loader.dataset)}")

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.numpy().tolist())

    all_preds = np.array(all_preds, dtype=np.int64)
    all_targets = np.array(all_targets, dtype=np.int64)
    all_probs = np.vstack(all_probs)
    label_indices = list(range(len(class_names)))

    # 1. Standard & Clinical Metrics
    accuracy = float(accuracy_score(all_targets, all_preds))
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, labels=label_indices, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, labels=label_indices, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, labels=label_indices, average="weighted", zero_division=0
    )

    cm = confusion_matrix(all_targets, all_preds, labels=label_indices)
    specificities = _compute_specificity_per_class(cm)
    macro_auc, per_class_auc = _compute_and_plot_roc(
        all_targets, all_probs, class_names, plots_dir
    )

    per_class_metrics = {}
    for idx, name in enumerate(class_names):
        per_class_metrics[name] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "specificity": round(float(specificities[idx]), 4),
            "f1_score": round(float(f1[idx]), 4),
            "roc_auc": per_class_auc.get(name),
            "support": int(np.sum(all_targets == idx)),
        }

    metrics_dict = {
        "total_test_images": int(len(test_loader.dataset)),
        "overall_accuracy": round(accuracy, 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_roc_auc": macro_auc,
        "per_class_metrics": per_class_metrics,
    }

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"[+] Saved exact metrics to: {metrics_path}")

    # 2. Classification Report
    print("\nPer-Class & Overall Performance Summary:")
    print("-" * 60)
    report_str = classification_report(
        all_targets,
        all_preds,
        labels=label_indices,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    print(report_str)
    if macro_auc is not None:
        print(f"Macro One-vs-Rest ROC-AUC: {macro_auc:.4f}")

    # 3. Confusion Matrix (Counts + Row-Normalized Recall)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix (Counts)", fontsize=13, pad=10)
    axes[0].set_xlabel("Predicted Label", fontsize=11)
    axes[0].set_ylabel("True Label", fontsize=11)

    sns.heatmap(
        cm_norm * 100.0,
        annot=True,
        fmt=".1f",
        cmap="Teal" if "Teal" in plt.colormaps() else "BuGn",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=100.0,
        ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix (Row-Normalized %)", fontsize=13, pad=10)
    axes[1].set_xlabel("Predicted Label", fontsize=11)
    axes[1].set_ylabel("True Label", fontsize=11)

    plt.tight_layout()
    cm_path = os.path.join(plots_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[+] Saved Confusion Matrix plot to: {cm_path}")
    print("==========================================\n")

    return metrics_dict


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained Eye Disease model checkpoint.")
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_DIR / "models" / "eye_disease_model.pth"),
        help="Path to saved model checkpoint (.pth)",
    )
    parser.add_argument("--data-dir", default=DEFAULT_RAW_DIR, help="Path to raw dataset directory")
    parser.add_argument("--output-dir", default=str(PROJECT_DIR), help="Directory for metrics and plots")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--fallback-model",
        default="efficientnet_b0",
        help="Fallback backbone name if loading a legacy state_dict-only checkpoint",
    )
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"[-] Checkpoint not found: {args.checkpoint}\n    Run 'python train.py' first or pass '--checkpoint <path>'.")
        raise SystemExit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[+] Evaluating on Device: {device}")

    try:
        prelim_loaders = get_dataloaders(
            args.data_dir,
            batch_size=args.batch_size,
            seed=args.seed,
            num_workers=args.num_workers,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[-] Cannot load dataset for evaluation: {exc}")
        raise SystemExit(1)
    model, meta = load_checkpoint(
        args.checkpoint,
        device=device,
        fallback_model_name=args.fallback_model,
        fallback_class_names=prelim_loaders["class_names"],
    )

    if meta["img_size"] != 224 or not meta["crop_fundus"]:
        loaders = get_dataloaders(
            args.data_dir,
            batch_size=args.batch_size,
            img_size=meta["img_size"],
            seed=args.seed,
            num_workers=args.num_workers,
            crop_fundus=meta["crop_fundus"],
        )
    else:
        loaders = prelim_loaders

    evaluate_model(model, loaders["test_loader"], meta["class_names"], device, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
