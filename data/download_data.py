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
from pathlib import Path

import numpy as np
from PIL import Image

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


def _flatten_nested_plantvillage_dir(dest_dir: Path) -> None:
    """Flattens Kaggle's nested PlantVillage/ subdirectory if present after extraction."""
    nested = dest_dir / "PlantVillage"
    if not nested.is_dir():
        return

    # Some archives extract PlantVillage/PlantVillage/<class_name>
    inner_nested = nested / "PlantVillage"
    source_root = inner_nested if inner_nested.is_dir() else nested

    for sub in source_root.iterdir():
        if sub.is_dir():
            target = dest_dir / sub.name
            if not target.exists():
                shutil.move(str(sub), str(target))
    shutil.rmtree(nested, ignore_errors=True)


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


def main() -> None:
    """CLI entry point for dataset acquisition (Kaggle/TFDS/smoke-test) and verification."""
    parser = argparse.ArgumentParser(description="PlantVillage Data Download and Verification")
    parser.add_argument("--dest", type=str, default="data/raw/plantvillage", help="Destination path for raw images")
    parser.add_argument(
        "--source",
        choices=["kaggle", "tfds", "smoke-test", "verify"],
        default="smoke-test",
        help="Data source mode: kaggle, tfds, smoke-test, or verify",
    )
    parser.add_argument("--samples-per-class", type=int, default=10, help="Samples per class for smoke-test")

    args = parser.parse_args()
    dest_path = Path(args.dest)

    if args.source == "kaggle":
        download_kaggle(dest_path)
        verify_dataset(dest_path)
    elif args.source == "tfds":
        download_tfds(dest_path)
        verify_dataset(dest_path)
    elif args.source == "smoke-test":
        create_smoke_test_dataset(dest_path, samples_per_class=args.samples_per_class)
        verify_dataset(dest_path)
    elif args.source == "verify":
        verify_dataset(dest_path)


if __name__ == "__main__":
    main()
