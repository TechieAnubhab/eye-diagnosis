import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

if __package__:
    from .dataset import IMAGENET_MEAN, IMAGENET_STD, VALID_IMAGE_EXTS, FundusBorderCrop
    from .model import get_gradcam_target_layer, load_checkpoint
else:
    from dataset import IMAGENET_MEAN, IMAGENET_STD, VALID_IMAGE_EXTS, FundusBorderCrop
    from model import get_gradcam_target_layer, load_checkpoint

PROJECT_DIR = Path(__file__).resolve().parent.parent


def build_inference_transform(img_size=224, crop_fundus=True):
    ops = [FundusBorderCrop(tolerance=10)] if crop_fundus else []
    ops.extend([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(ops)


def generate_gradcam(model, model_name, input_tensor, class_idx, target_image_pil):
    """
    Compute a Grad-CAM heatmap overlay for the predicted/selected class.
    Returns an RGB numpy array [H, W, 3] blended over target_image_pil.
    """
    target_layer = get_gradcam_target_layer(model, model_name)
    activations = []
    gradients = []

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    # Ensure parameters allow gradient flow cleanly during Grad-CAM
    prev_grad_flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(True)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            tensor = input_tensor.clone().detach().requires_grad_(True)
            logits = model(tensor)
            score = logits[0, class_idx]
            score.backward()

        act = activations[0][0]   # [C, H, W]
        grad = gradients[0][0]    # [C, H, W]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * act, dim=0)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

        w, h = target_image_pil.size
        cam_pil = Image.fromarray((cam_np * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        cam_resized = np.asarray(cam_pil, dtype=np.float32) / 255.0

        heatmap_rgba = plt.get_cmap("jet")(cam_resized)
        heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.float32)
        base_rgb = np.asarray(target_image_pil, dtype=np.float32)
        overlay = np.clip(0.58 * base_rgb + 0.42 * heatmap_rgb, 0, 255).astype(np.uint8)
        return overlay
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        for p, flag in zip(model.parameters(), prev_grad_flags):
            p.requires_grad_(flag)


def _save_gradcam_figure(base_img_pil, overlay_np, result, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))

    axes[0].imshow(base_img_pil)
    axes[0].set_title("Preprocessed Fundus")
    axes[0].axis("off")

    axes[1].imshow(overlay_np)
    axes[1].set_title(
        f"Grad-CAM: {result['predicted_class']}\n({result['confidence'] * 100:.1f}% confidence)"
    )
    axes[1].axis("off")

    classes = list(result["probabilities"].keys())
    probs = [result["probabilities"][c] * 100 for c in classes]
    colors = ["crimson" if c == result["predicted_class"] else "steelblue" for c in classes]
    y_pos = np.arange(len(classes))
    axes[2].barh(y_pos, probs, color=colors)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(classes)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 100)
    axes[2].set_xlabel("Probability (%)")
    axes[2].set_title("Class Probabilities")
    axes[2].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=220)
    plt.close()


def predict_image(
    image_path,
    model,
    metadata,
    device="cpu",
    save_cam_path=None,
):
    """Run prediction (and optional Grad-CAM) on a single retinal fundus image."""
    img_size = metadata["img_size"]
    crop_fundus = metadata["crop_fundus"]
    class_names = metadata["class_names"]
    model_name = metadata["model_name"]

    with Image.open(image_path) as raw_img:
        rgb_img = raw_img.convert("RGB")

    display_img = FundusBorderCrop(tolerance=10)(rgb_img) if crop_fundus else rgb_img
    display_img = display_img.resize((img_size, img_size), Image.BILINEAR)

    transform = build_inference_transform(img_size=img_size, crop_fundus=crop_fundus)
    input_tensor = transform(rgb_img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    result = {
        "image": str(image_path),
        "predicted_class": pred_class,
        "confidence": round(confidence, 4),
        "probabilities": {
            name: round(float(probs[i]), 4) for i, name in enumerate(class_names)
        },
    }

    if save_cam_path:
        overlay_np = generate_gradcam(model, model_name, input_tensor, pred_idx, display_img)
        _save_gradcam_figure(display_img, overlay_np, result, save_cam_path)
        result["gradcam_path"] = str(save_cam_path)

    return result


def main():
    parser = argparse.ArgumentParser(description="Predict eye disease from retinal fundus image(s).")
    parser.add_argument("--image", required=True, help="Path to an image file or directory of images")
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_DIR / "models" / "eye_disease_model.pth"),
        help="Path to trained model checkpoint (.pth)",
    )
    parser.add_argument("--save-cam", action="store_true", help="Generate Grad-CAM explainability plot(s)")
    parser.add_argument(
        "--cam-dir",
        default=str(PROJECT_DIR / "plots" / "gradcam"),
        help="Output directory for Grad-CAM images",
    )
    parser.add_argument("--fallback-model", default="efficientnet_b0")
    parser.add_argument(
        "--class-names",
        nargs="+",
        default=["cataract", "diabetic_retinopathy", "glaucoma", "normal"],
        help="Fallback class names if loading a legacy state_dict-only checkpoint",
    )
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Input image path not found: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata = load_checkpoint(
        args.checkpoint,
        device=device,
        fallback_model_name=args.fallback_model,
        fallback_class_names=args.class_names,
    )

    input_path = Path(args.image)
    if input_path.is_dir():
        targets = sorted(
            p for p in input_path.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
        )
        if not targets:
            raise ValueError(f"No valid images found in directory: {input_path}")
    else:
        targets = [input_path]

    results = []
    for img_path in targets:
        cam_path = None
        if args.save_cam:
            cam_path = str(Path(args.cam_dir) / f"gradcam_{img_path.stem}.png")
        res = predict_image(str(img_path), model, metadata, device=device, save_cam_path=cam_path)
        results.append(res)

    print(json.dumps(results[0] if len(results) == 1 else results, indent=4))


if __name__ == "__main__":
    main()
