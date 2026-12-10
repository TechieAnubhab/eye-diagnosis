import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_SLUG = "gunavenkatdoddi/eye-diseases-classification"
RAW_DATA_DIR = str(PROJECT_DIR / "data" / "raw")
VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
IGNORED_DIRS = {"__macosx", ".ipynb_checkpoints", ".git"}


def setup_directory_structure(data_dir=RAW_DATA_DIR):
    os.makedirs(data_dir, exist_ok=True)
    print(f"[+] Data directory initialized at: {data_dir}")


def _find_class_directories(root_dir, max_depth=3):
    """Locate class directories containing valid image files up to max_depth."""
    root_path = Path(root_dir)
    if not root_path.exists():
        return []

    current = root_path
    for _ in range(max_depth):
        subdirs = sorted(
            d for d in current.iterdir()
            if d.is_dir() and not d.name.startswith(".") and d.name.lower() not in IGNORED_DIRS
        )
        class_dirs_with_images = [
            d for d in subdirs
            if any(
                f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS
                for f in d.rglob("*")
            )
        ]
        if len(class_dirs_with_images) >= 2:
            return [d.name for d in class_dirs_with_images]
        if len(subdirs) == 1:
            current = subdirs[0]
            continue
        break
    return []


def check_existing_data(data_dir=RAW_DATA_DIR):
    if not os.path.exists(data_dir):
        return False

    class_dirs = _find_class_directories(data_dir)
    if len(class_dirs) >= 2:
        print(f"[+] Found existing class directories in {data_dir}: {class_dirs}")
        return True

    for root, _, files in os.walk(data_dir):
        for file in sorted(files):
            if file.lower().endswith(".zip"):
                zip_path = os.path.join(root, file)
                print(f"[+] Found zip archive: {zip_path}. Extracting to {data_dir}...")
                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(data_dir)
                print("[+] Extraction complete!")
                if _find_class_directories(data_dir):
                    return True
    return False


def _copy_dataset_tree(src_dir, dst_dir):
    """Copy downloaded dataset contents into RAW_DATA_DIR cleanly."""
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    os.makedirs(dst_path, exist_ok=True)

    for item in src_path.iterdir():
        if item.name.startswith(".") or item.name.lower() in IGNORED_DIRS:
            continue
        target = dst_path / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def download_via_kaggle(dataset_slug=DATASET_SLUG, data_dir=RAW_DATA_DIR):
    """Attempt download via kagglehub (supports public datasets without API key), then legacy kaggle API."""
    print(f"[*] Attempting download of '{dataset_slug}' via kagglehub...")
    try:
        import kagglehub

        cached_path = kagglehub.dataset_download(dataset_slug)
        print(f"[+] Downloaded to kagglehub cache: {cached_path}")
        _copy_dataset_tree(cached_path, data_dir)
        if _find_class_directories(data_dir):
            print(f"[+] Dataset copied and verified in: {data_dir}")
            return True
    except BaseException as exc:
        print(f"[-] kagglehub download did not succeed: {exc}")

    print(f"[*] Attempting fallback download of '{dataset_slug}' using legacy Kaggle API...")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(dataset_slug, path=data_dir, unzip=True)
        if _find_class_directories(data_dir):
            print("[+] Download & extraction successful via Kaggle API!")
            return True
        raise RuntimeError("Download finished, but valid class folders with images were not found.")
    except SystemExit as exc:
        print(f"[-] Kaggle API authentication required or exited (code {exc.code}).")
    except BaseException as exc:
        print(f"[-] Kaggle download failed: {exc}")

    print("\n--- INSTRUCTIONS FOR DATASET DOWNLOAD ---")
    print("Option 1: Authenticate via Kaggle CLI (OAuth or Token):")
    print("  kaggle auth login")
    print("  # OR set environment variable KAGGLE_API_TOKEN (from https://www.kaggle.com/settings)")
    print("  python download_dataset.py\n")
    print("Option 2: Legacy Kaggle API Key:")
    print("  1. Download 'kaggle.json' from https://www.kaggle.com/settings")
    print(f"  2. Place 'kaggle.json' in: {os.path.expanduser('~/.kaggle/kaggle.json')}")
    print("  3. Re-run: python download_dataset.py\n")
    print("Option 3: Direct Manual Zip Download:")
    print(f"  1. Download dataset from Kaggle: https://www.kaggle.com/datasets/{dataset_slug}")
    print(f"  2. Place the zip file or extracted class folders into: {data_dir}")
    return False


def main():
    parser = argparse.ArgumentParser(description="Download and prepare the Eye Disease retinal fundus dataset.")
    parser.add_argument("--data-dir", default=RAW_DATA_DIR, help="Target raw data directory")
    parser.add_argument("--dataset", default=DATASET_SLUG, help="Kaggle dataset slug")
    args = parser.parse_args()

    setup_directory_structure(args.data_dir)
    if check_existing_data(args.data_dir):
        print("[+] Dataset is ready for preprocessing and splitting!")
    else:
        success = download_via_kaggle(dataset_slug=args.dataset, data_dir=args.data_dir)
        if not success:
            sys.exit(1)


if __name__ == "__main__":
    main()
