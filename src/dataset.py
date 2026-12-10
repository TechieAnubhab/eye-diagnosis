import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = False

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = str(PROJECT_DIR / "data" / "raw")
VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
IGNORED_DIRS = {"__macosx", ".ipynb_checkpoints", ".git"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class FundusBorderCrop:
    """
    Top-level picklable transform that trims uniform black margins around circular
    retinal fundus images so resizing preserves maximum diagnostic detail.
    """

    def __init__(self, tolerance=10, min_retained_ratio=0.2):
        self.tolerance = tolerance
        self.min_retained_ratio = min_retained_ratio

    def __call__(self, img):
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return img

        mask = np.max(arr, axis=2) > self.tolerance
        row_mask = np.any(mask, axis=1)
        if not np.any(row_mask):
            return img
        col_mask = np.any(mask, axis=0)

        h, w = arr.shape[:2]
        y0 = int(np.argmax(row_mask))
        y1 = int(h - np.argmax(row_mask[::-1]))
        x0 = int(np.argmax(col_mask))
        x1 = int(w - np.argmax(col_mask[::-1]))

        crop_h = y1 - y0
        crop_w = x1 - x0

        # Guard against degenerate crops on overly dark images
        if crop_h < h * self.min_retained_ratio or crop_w < w * self.min_retained_ratio:
            return img

        return img.crop((int(x0), int(y0), int(x1), int(y1)))


class EyeDiseaseDataset(Dataset):
    """Custom PyTorch Dataset for Retinal Eye Disease Images."""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = list(image_paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        with Image.open(path) as img:
            image = img.convert("RGB")
        label = int(self.labels[idx])

        if self.transform:
            image = self.transform(image)

        return image, label


def _resolve_class_root(data_dir, max_depth=3):
    """
    Walk through single-folder archive wrappers (e.g. data/raw/dataset/<classes>)
    until at least two valid class folders containing images are found.
    """
    current = Path(data_dir)
    for _ in range(max_depth):
        subdirs = sorted(
            d for d in current.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name.lower() not in IGNORED_DIRS
        )
        populated = [
            d for d in subdirs
            if any(f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS for f in d.rglob("*"))
        ]
        if len(populated) >= 2:
            return current, populated
        if len(subdirs) == 1:
            current = subdirs[0]
            continue
        break
    return current, []


def _is_valid_image(path):
    """Verify image header and stream integrity without double RGB decoding."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _file_sha256(path, chunk_size=65536):
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_and_verify_raw_data(data_dir, verify_images=True):
    """
    Scans the raw data directory, finds all valid images per class folder,
    and returns deterministic lists of file paths, labels, class names, and class_to_idx.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Directory '{data_dir}' does not exist. Run download_dataset.py first."
        )

    resolved_root, class_dirs = _resolve_class_root(data_dir)
    if len(class_dirs) < 2:
        raise ValueError(
            f"Expected at least 2 class folders containing images inside '{data_dir}', "
            f"but found {len(class_dirs)}. Please run download_dataset.py or place class folders in '{data_dir}'."
        )

    class_names = sorted(d.name for d in class_dirs)
    class_to_idx = {cls_name: i for i, cls_name in enumerate(class_names)}

    print("\n==========================================")
    print("  STEP 1: DATASET CLASS DISTRIBUTION")
    print("==========================================")
    print(f"Dataset root: {resolved_root}")
    print(f"Found {len(class_names)} classes: {class_names}")

    image_paths = []
    labels = []
    class_counts = Counter()
    corrupted_files = []

    for cls_dir in sorted(class_dirs, key=lambda d: d.name):
        cls_name = cls_dir.name
        label_idx = class_to_idx[cls_name]
        candidate_files = sorted(
            f for f in cls_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS
        )
        for file_path in candidate_files:
            path_str = str(file_path)
            if verify_images and not _is_valid_image(path_str):
                corrupted_files.append(path_str)
                continue
            image_paths.append(path_str)
            labels.append(label_idx)
            class_counts[cls_name] += 1

    if corrupted_files:
        print(f"[!] Skipped {len(corrupted_files)} corrupted/unreadable image(s).")

    if not image_paths:
        raise ValueError(f"No readable images found in '{resolved_root}'.")

    print("\nExact Image Count Per Class:")
    for cls_name in class_names:
        print(f"  - {cls_name:<25}: {class_counts[cls_name]} images")
    print(f"  Total Images Loaded: {len(image_paths)}")
    print("==========================================\n")

    return image_paths, labels, class_names, class_to_idx


def create_stratified_splits(image_paths, labels, seed=42, deduplicate_hashes=True):
    """
    Splits dataset into 70% Train, 15% Validation, and 15% Test
    using stratified sampling to preserve class distribution.
    Verifies both zero path leakage and zero content-hash leakage across splits.
    """
    if len(image_paths) != len(labels):
        raise ValueError("image_paths and labels must have the same length.")

    hashes = [_file_sha256(p) for p in image_paths]

    if deduplicate_hashes:
        seen_hashes = {}
        unique_paths = []
        unique_labels = []
        unique_hashes = []
        duplicate_count = 0
        cross_class_conflicts = 0

        for path, label, digest in zip(image_paths, labels, hashes):
            if digest not in seen_hashes:
                seen_hashes[digest] = label
                unique_paths.append(path)
                unique_labels.append(label)
                unique_hashes.append(digest)
            else:
                duplicate_count += 1
                if seen_hashes[digest] != label:
                    cross_class_conflicts += 1

        if duplicate_count > 0:
            print(
                f"[!] Removed {duplicate_count} exact-duplicate image(s) before splitting "
                f"(cross-class label conflicts: {cross_class_conflicts}) to prevent split leakage."
            )

        image_paths = unique_paths
        labels = unique_labels
        hashes = unique_hashes

    label_counts = Counter(labels)
    min_count = min(label_counts.values())
    if min_count < 3:
        raise ValueError(
            f"Each class requires at least 3 unique images for stratified 70/15/15 splitting, "
            f"but smallest class has {min_count} image(s)."
        )

    indices = np.arange(len(image_paths))
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.30, stratify=labels, random_state=seed
    )
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=temp_labels, random_state=seed
    )

    train_paths = [image_paths[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_paths = [image_paths[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    test_paths = [image_paths[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]

    # Verify ZERO path leakage
    set_train, set_val, set_test = set(train_paths), set(val_paths), set(test_paths)
    assert len(set_train & set_val) == 0, "Path leakage detected between Train and Val sets!"
    assert len(set_train & set_test) == 0, "Path leakage detected between Train and Test sets!"
    assert len(set_val & set_test) == 0, "Path leakage detected between Val and Test sets!"

    # Verify ZERO content-hash leakage
    h_train = {hashes[i] for i in train_idx}
    h_val = {hashes[i] for i in val_idx}
    h_test = {hashes[i] for i in test_idx}
    assert len(h_train & h_val) == 0, "Content hash leakage detected between Train and Val sets!"
    assert len(h_train & h_test) == 0, "Content hash leakage detected between Train and Test sets!"
    assert len(h_val & h_test) == 0, "Content hash leakage detected between Val and Test sets!"

    print("==========================================")
    print("  STEP 2: STRATIFIED TRAIN/VAL/TEST SPLITS")
    print("==========================================")
    print(f"  - Train Set Size : {len(train_paths)} (70%)")
    print(f"  - Val Set Size   : {len(val_paths)} (15%)")
    print(f"  - Test Set Size  : {len(test_paths)} (15%)")
    print("  [+] Zero path & content-hash leakage verified across all splits!")
    print("==========================================\n")

    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def get_transforms(img_size=224, crop_fundus=True):
    """
    Returns image transformation pipelines for PyTorch.
    Train pipeline includes retinal fundus border cropping and conservative augmentations.
    Val/Test pipelines perform optional fundus cropping, resizing, and ImageNet normalization.
    """
    pre_ops = [FundusBorderCrop(tolerance=10)] if crop_fundus else []

    train_transform = transforms.Compose(
        pre_ops
        + [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomAffine(degrees=15, translate=(0.04, 0.04), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        pre_ops
        + [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, eval_transform


def get_dataloaders(
    data_dir,
    batch_size=32,
    img_size=224,
    seed=42,
    num_workers=0,
    crop_fundus=True,
    deduplicate_hashes=True,
    verify_images=True,
):
    image_paths, labels, class_names, class_to_idx = load_and_verify_raw_data(
        data_dir, verify_images=verify_images
    )
    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = (
        create_stratified_splits(
            image_paths, labels, seed=seed, deduplicate_hashes=deduplicate_hashes
        )
    )

    train_tf, eval_tf = get_transforms(img_size=img_size, crop_fundus=crop_fundus)

    train_dataset = EyeDiseaseDataset(train_paths, train_labels, transform=train_tf)
    val_dataset = EyeDiseaseDataset(val_paths, val_labels, transform=eval_tf)
    test_dataset = EyeDiseaseDataset(test_paths, test_labels, transform=eval_tf)

    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "train_labels": train_labels,
        "val_labels": val_labels,
        "test_labels": test_labels,
        "split_paths": {
            "train": train_paths,
            "val": val_paths,
            "test": test_paths,
        },
    }


if __name__ == "__main__":
    import sys

    if os.path.exists(DEFAULT_RAW_DIR):
        try:
            get_dataloaders(DEFAULT_RAW_DIR)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[-] Dataset not ready: {exc}")
            sys.exit(1)
    else:
        print(f"[-] Dataset directory not found at '{DEFAULT_RAW_DIR}'. Run download_dataset.py first.")
        sys.exit(1)
