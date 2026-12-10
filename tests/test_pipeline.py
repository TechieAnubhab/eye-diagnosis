import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from src.dataset import FundusBorderCrop, create_stratified_splits, load_and_verify_raw_data
from src.download_dataset import check_existing_data
from src.model import (
    build_model,
    get_supported_models,
    load_checkpoint,
    save_checkpoint,
    set_train_mode_preserving_frozen_bn,
    unfreeze_backbone,
)
from src.predict import predict_image
from src.train import train_model


PROJECT_DIR = Path(__file__).resolve().parent.parent


def _make_synthetic_fundus(path, base_color, border=16, size=96, seed=0):
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((border, border, size - border, size - border), fill=base_color)
    x = int(rng.integers(border + 6, size - border - 6))
    y = int(rng.integers(border + 6, size - border - 6))
    accent = tuple(int(min(255, c + 40)) for c in base_color)
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=accent)
    img.save(path)


@pytest.fixture
def synthetic_dataset(tmp_path):
    raw_root = tmp_path / "raw" / "dataset"
    classes = {
        "cataract": (180, 170, 150),
        "diabetic_retinopathy": (190, 90, 70),
        "glaucoma": (160, 110, 95),
        "normal": (150, 100, 80),
    }
    seed_counter = 1
    for cls_name, color in classes.items():
        cls_dir = raw_root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(8):
            _make_synthetic_fundus(cls_dir / f"{cls_name}_{idx}.png", color, seed=seed_counter)
            seed_counter += 1
    return tmp_path / "raw", sorted(classes.keys())


def test_notebook_is_valid_json():
    nb_path = PROJECT_DIR / "notebooks" / "eye_disease_classification.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5


def test_check_existing_data_handles_nested_and_ignored(synthetic_dataset):
    raw_dir, _ = synthetic_dataset
    (raw_dir / "dataset" / ".ipynb_checkpoints").mkdir(parents=True, exist_ok=True)
    assert check_existing_data(str(raw_dir)) is True


def test_dataset_deduplicates_exact_hashes_and_skips_corrupt(synthetic_dataset):
    raw_dir, class_names = synthetic_dataset
    cataract_dir = raw_dir / "dataset" / "cataract"

    src_bytes = (cataract_dir / "cataract_0.png").read_bytes()
    (cataract_dir / "cataract_0_dup.png").write_bytes(src_bytes)
    (cataract_dir / "corrupt.jpg").write_bytes(b"not-a-valid-image")

    paths, labels, found_classes, _ = load_and_verify_raw_data(str(raw_dir), verify_images=True)
    assert found_classes == class_names
    assert len(paths) == 33

    (tr_p, _), (va_p, _), (te_p, _) = create_stratified_splits(
        paths, labels, seed=42, deduplicate_hashes=True
    )
    assert len(tr_p) + len(va_p) + len(te_p) == 32


def test_fundus_border_crop_trims_black_margins(tmp_path):
    img_path = tmp_path / "fundus.png"
    _make_synthetic_fundus(img_path, (180, 100, 90), border=24, size=100, seed=7)
    with Image.open(img_path) as img:
        cropped = FundusBorderCrop(tolerance=10)(img.convert("RGB"))
    assert cropped.size[0] < 100 and cropped.size[1] < 100


@pytest.mark.parametrize("model_name", get_supported_models())
def test_supported_models_build_unfreeze_and_forward(model_name):
    model = build_model(model_name=model_name, num_classes=4, pretrained=False, freeze_base=True)
    trainable_phase1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_phase1 > 0

    set_train_mode_preserving_frozen_bn(model)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 4)

    unfreeze_backbone(model, model_name=model_name, unfreeze_layers_count=1)
    trainable_phase2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_phase2 > trainable_phase1


def test_checkpoint_roundtrip_weights_only(tmp_path):
    ckpt_path = tmp_path / "ckpt.pth"
    classes = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
    model = build_model("efficientnet_b0", num_classes=4, pretrained=False, freeze_base=True)
    save_checkpoint(
        str(ckpt_path),
        model,
        model_name="efficientnet_b0",
        class_names=classes,
        class_to_idx={c: i for i, c in enumerate(classes)},
        img_size=224,
        crop_fundus=True,
        epoch=1,
        best_val_loss=0.5,
        best_val_macro_f1=0.75,
    )
    loaded_model, meta = load_checkpoint(str(ckpt_path), device="cpu")
    assert meta["model_name"] == "efficientnet_b0"
    assert meta["class_names"] == classes
    with torch.no_grad():
        assert loaded_model(torch.randn(1, 3, 224, 224)).shape == (1, 4)


def test_end_to_end_train_eval_and_predict_gradcam(synthetic_dataset, tmp_path):
    raw_dir, _ = synthetic_dataset
    out_dir = tmp_path / "outputs"

    _, metrics = train_model(
        data_dir=str(raw_dir),
        model_name="efficientnet_b0",
        epochs_phase1=1,
        epochs_phase2=1,
        batch_size=8,
        img_size=96,
        seed=42,
        output_dir=str(out_dir),
        pretrained=False,
        show_progress=False,
    )

    assert (out_dir / "models" / "eye_disease_model.pth").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "training_history.json").exists()
    assert (out_dir / "plots" / "training_curves.png").exists()
    assert (out_dir / "plots" / "confusion_matrix.png").exists()
    assert (out_dir / "plots" / "roc_curves.png").exists()
    assert metrics["total_test_images"] > 0

    loaded_model, meta = load_checkpoint(str(out_dir / "models" / "eye_disease_model.pth"), device="cpu")
    sample_img = next((raw_dir / "dataset" / "normal").glob("*.png"))
    cam_path = out_dir / "plots" / "gradcam_sample.png"
    pred = predict_image(str(sample_img), loaded_model, meta, device="cpu", save_cam_path=str(cam_path))

    assert pred["predicted_class"] in meta["class_names"]
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.02
    assert cam_path.exists()


def test_cli_entrypoints_end_to_end(synthetic_dataset, tmp_path):
    raw_dir, _ = synthetic_dataset
    out_dir = tmp_path / "cli_out"
    cam_dir = out_dir / "cam"
    sample_img = next((raw_dir / "dataset" / "cataract").glob("*.png"))

    train_res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "src" / "train.py"),
            "--data-dir", str(raw_dir),
            "--output-dir", str(out_dir),
            "--epochs-phase1", "1",
            "--epochs-phase2", "1",
            "--batch-size", "8",
            "--img-size", "96",
            "--no-pretrained",
            "--no-progress",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Training complete!" in train_res.stdout

    ckpt_path = out_dir / "models" / "eye_disease_model.pth"
    eval_res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "src" / "evaluate.py"),
            "--checkpoint", str(ckpt_path),
            "--data-dir", str(raw_dir),
            "--output-dir", str(out_dir),
            "--batch-size", "8",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Saved exact metrics to:" in eval_res.stdout

    pred_res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "src" / "predict.py"),
            "--image", str(sample_img),
            "--checkpoint", str(ckpt_path),
            "--save-cam",
            "--cam-dir", str(cam_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(pred_res.stdout)
    assert "predicted_class" in payload
    assert Path(payload["gradcam_path"]).exists()
