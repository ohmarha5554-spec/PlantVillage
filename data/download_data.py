"""
data/download_data.py
Owner: Adham Mohamed Waheed (24100500) — Role 2: Data Engineer
Work Package: Dataset acquisition (Kaggle CLI), smoke-test generator, folder normalization,
and image integrity verification.
"""

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

MENDELEY_CLASS_ALIASES = {
    "Cherry___Powdery_mildew": "Cherry_(including_sour)___Powdery_mildew",
    "Cherry___healthy": "Cherry_(including_sour)___healthy",
}
EXCLUDED_NON_LEAF_DIRS = {"Background_without_leaves"}

PLANT_VILLAGE_CLASSES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def create_smoke_test_dataset(dest_dir: Path, samples_per_class: int = 10) -> None:
    """
    Creates a small synthetic dataset of valid PNG images across all 38 classes
    for immediate end-to-end verification of pipelines and tests without multi-GB downloads.
    """
    print(f"Creating smoke-test dataset at {dest_dir} with {samples_per_class} samples/class...")
    rng = np.random.default_rng(42)
    for cls_idx, cls in enumerate(PLANT_VILLAGE_CLASSES):
        cls_dir = dest_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            img_path = cls_dir / f"smoke_{i:03d}.png"
            if not img_path.exists():
                base_color = np.array(
                    [(34 + cls_idx * 3) % 200, 139, (34 + cls_idx * 5) % 200],
                    dtype=np.int16,
                )
                noise = rng.integers(-25, 26, (224, 224, 3), dtype=np.int16)
                img_arr = np.clip(base_color + noise, 0, 255).astype(np.uint8)
                Image.fromarray(img_arr).save(img_path)
    print(f"Smoke test dataset ready at {dest_dir} ({len(PLANT_VILLAGE_CLASSES) * samples_per_class} images total).")


def _merge_move_dir(src_dir: Path, dst_dir: Path) -> None:
    """Moves src_dir into dst_dir, merging files cleanly when dst_dir already exists."""
    if not src_dir.is_dir():
        return
    if not dst_dir.exists():
        shutil.move(str(src_dir), str(dst_dir))
        return
    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.is_dir():
            _merge_move_dir(item, target)
        elif not target.exists():
            shutil.move(str(item), str(target))
    shutil.rmtree(src_dir, ignore_errors=True)


def _flatten_nested_plantvillage_dir(dest_dir: Path) -> None:
    """Flattens Kaggle's or Mendeley's nested root directory if present after extraction."""
    candidate_names = [
        "PlantVillage",
        "Plant_leaf_diseases_dataset_with_augmentation",
        "Plant_leaf_diseases_dataset_without_augmentation",
    ]
    top_dirs = [d for d in dest_dir.iterdir() if d.is_dir()]
    nested = next((dest_dir / name for name in candidate_names if (dest_dir / name).is_dir()), None)
    if nested is None and len(top_dirs) == 1 and top_dirs[0].name not in PLANT_VILLAGE_CLASSES:
        inner_classes = [d for d in top_dirs[0].iterdir() if d.is_dir()]
        if inner_classes:
            nested = top_dirs[0]

    if nested is None or not nested.is_dir():
        return

    # Some archives extract <root>/<root>/<class_name>
    inner_nested = nested / nested.name
    source_root = inner_nested if inner_nested.is_dir() else nested

    for sub in source_root.iterdir():
        if sub.is_dir():
            _merge_move_dir(sub, dest_dir / sub.name)
    shutil.rmtree(nested, ignore_errors=True)


def normalize_mendeley_folders(dest_dir: Path) -> None:
    """Drops background-only folders and normalizes Mendeley class names to canonical labels."""
    for excluded in EXCLUDED_NON_LEAF_DIRS:
        excluded_dir = dest_dir / excluded
        if excluded_dir.is_dir():
            shutil.rmtree(excluded_dir, ignore_errors=True)
            print(f"Removed non-leaf folder: {excluded}")

    for alias, canonical in MENDELEY_CLASS_ALIASES.items():
        alias_dir = dest_dir / alias
        if alias_dir.is_dir():
            _merge_move_dir(alias_dir, dest_dir / canonical)


def extract_local_zip(zip_path: Path, dest_dir: Path, replace_smoke: bool = True) -> Path:
    """Extracts a local PlantVillage/Mendeley zip archive and normalizes its 38 class folders."""
    archive = Path(zip_path).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset zip archive not found: {archive}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    if replace_smoke:
        removed_smoke = 0
        for smoke_file in dest_dir.rglob("smoke_*.png"):
            smoke_file.unlink()
            removed_smoke += 1
        for d in sorted((p for p in dest_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
            if not any(d.iterdir()):
                d.rmdir()
        if removed_smoke:
            print(f"Removed {removed_smoke} placeholder smoke-test images before extraction.")

    print(f"Extracting local dataset zip: {archive} -> {dest_dir}")
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            member_path = (dest_root / member.filename).resolve()
            if not str(member_path).startswith(str(dest_root)):
                raise ValueError(f"Unsafe zip path detected: {member.filename}")
        zf.extractall(dest_root)

    _flatten_nested_plantvillage_dir(dest_dir)
    normalize_mendeley_folders(dest_dir)
    print(f"Extraction and folder normalization complete at {dest_dir}")
    return dest_dir


def download_kaggle(dest_dir: Path) -> None:
    """Downloads PlantVillage dataset using Kaggle CLI and normalizes folder layout."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = "emmarex/plantdisease"
    print(f"Executing Kaggle API command for dataset: {dataset_name}...")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_name, "-p", str(dest_dir), "--unzip"],
            check=True,
        )
        _flatten_nested_plantvillage_dir(dest_dir)
        print(f"Dataset successfully downloaded and extracted to {dest_dir}")
    except FileNotFoundError:
        print("Error: 'kaggle' CLI is not installed or not in PATH.", file=sys.stderr)
        print("Install via: pip install kaggle, and configure ~/.kaggle/kaggle.json", file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Kaggle download failed with code {e.returncode}.", file=sys.stderr)


def download_tfds(dest_dir: Path) -> None:
    """Downloads PlantVillage via TensorFlow Datasets (TFDS) and exports class folders."""
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError(
            "tensorflow_datasets is required for --source tfds. Install via: pip install tensorflow-datasets"
        ) from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    ds, info = tfds.load("plant_village", split="train", with_info=True, as_supervised=True)
    names = info.features["label"].names
    for name in names:
        (dest_dir / name).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for img, label in tfds.as_numpy(ds):
        cls_name = names[int(label)]
        counts[cls_name] = counts.get(cls_name, 0) + 1
        Image.fromarray(img).save(dest_dir / cls_name / f"{counts[cls_name]:05d}.jpg", quality=95)
    print(f"Exported {sum(counts.values())} TFDS images across {len(counts)} classes to {dest_dir}")


def verify_dataset(dest_dir: Path) -> bool:
    """Scans and verifies readability of images in the raw directory."""
    print(f"Verifying dataset in: {dest_dir}")
    if not dest_dir.exists():
        print(f"Directory {dest_dir} does not exist.")
        return False

    subdirs = [d for d in dest_dir.iterdir() if d.is_dir()]
    print(f"Found {len(subdirs)} class folders.")

    total_images = 0
    corrupt_images = 0

    for d in subdirs:
        for img_path in d.glob("*.*"):
            if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                total_images += 1
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                except Exception:
                    corrupt_images += 1
                    print(f"Corrupt image detected: {img_path}")

    print(f"Total valid images: {total_images - corrupt_images}")
    print(f"Corrupt images found: {corrupt_images}")
    return corrupt_images == 0


def download_plantdoc(dest_dir: Path = Path("data/external/plantdoc")) -> Path:
    """Downloads the public PlantDoc field-leaf dataset from GitHub for cross-domain generalization tests."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if (dest_dir / "test").is_dir() and any((dest_dir / "test").iterdir()):
        print(f"PlantDoc already present at {dest_dir}")
        return dest_dir

    repo_url = "https://github.com/pratikkayal/PlantDoc-Dataset.git"
    staging = dest_dir.parent / "_plantdoc_clone"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    print(f"Cloning PlantDoc field evaluation dataset from {repo_url}...")
    try:
        subprocess.run(["git", "clone", "--depth", "1", repo_url, str(staging)], check=True)
        for sub_name in ("test", "train"):
            src_sub = staging / sub_name
            if src_sub.is_dir():
                _merge_move_dir(src_sub, dest_dir / sub_name)
        shutil.rmtree(staging, ignore_errors=True)
        print(f"PlantDoc dataset ready at {dest_dir}")
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        print(f"PlantDoc download unavailable ({exc}). Place PlantDoc under {dest_dir} manually.", file=sys.stderr)
    return dest_dir


def main() -> None:
    """CLI entry point for dataset acquisition (Kaggle/TFDS/local zip/PlantDoc/smoke-test) and verification."""
    parser = argparse.ArgumentParser(description="PlantVillage Data Download and Verification")
    parser.add_argument("--dest", type=str, default="data/raw/plantvillage", help="Destination path for raw images")
    parser.add_argument(
        "--source",
        choices=["kaggle", "tfds", "zip", "plantdoc", "smoke-test", "verify"],
        default="smoke-test",
        help="Data source mode: kaggle, tfds, zip, plantdoc, smoke-test, or verify",
    )
    parser.add_argument(
        "--zip-path",
        type=str,
        default=None,
        help="Path to local dataset archive (e.g. Plant_leaf_diseases_dataset_with_augmentation.zip) when using --source zip",
    )
    parser.add_argument("--samples-per-class", type=int, default=10, help="Samples per class for smoke-test")

    args = parser.parse_args()
    dest_path = Path(args.dest)

    if args.source == "zip":
        if not args.zip_path:
            raise ValueError("--zip-path is required when --source zip is selected.")
        extract_local_zip(Path(args.zip_path), dest_path)
        verify_dataset(dest_path)
    elif args.source == "kaggle":
        download_kaggle(dest_path)
        verify_dataset(dest_path)
    elif args.source == "tfds":
        download_tfds(dest_path)
        verify_dataset(dest_path)
    elif args.source == "plantdoc":
        ext_dest = Path("data/external/plantdoc") if str(args.dest) == "data/raw/plantvillage" else dest_path
        download_plantdoc(ext_dest)
    elif args.source == "smoke-test":
        create_smoke_test_dataset(dest_path, samples_per_class=args.samples_per_class)
        verify_dataset(dest_path)
    elif args.source == "verify":
        verify_dataset(dest_path)


if __name__ == "__main__":
    main()
