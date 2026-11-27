"""
data/download_data.py
Script to acquire and verify the PlantVillage dataset for disease classification.
Supports downloading via Kaggle, TFDS, or generating a smoke-test dataset for validation.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from PIL import Image
import numpy as np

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
    "Tomato___healthy"
]


def create_smoke_test_dataset(dest_dir: Path, samples_per_class: int = 5):
    """
    Creates a small synthetic dataset of valid PNG images across all 38 classes
    to allow immediate end-to-end verification of pipelines and tests without multi-GB downloads.
    """
    print(f"Creating smoke-test dataset at {dest_dir} with {samples_per_class} samples/class...")
    np.random.seed(42)
    for cls in PLANT_VILLAGE_CLASSES:
        cls_dir = dest_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            img_path = cls_dir / f"smoke_{i:03d}.png"
            if not img_path.exists():
                # Generate a 224x224 RGB image with green hues simulating leaf textures
                base_color = np.array([34, 139, 34], dtype=np.uint8)  # ForestGreen
                noise = np.random.randint(-20, 21, (224, 224, 3), dtype=np.int16)
                img_arr = np.clip(base_color + noise, 0, 255).astype(np.uint8)
                img = Image.fromarray(img_arr)
                img.save(img_path)
    print(f"Smoke test dataset ready at {dest_dir} ({len(PLANT_VILLAGE_CLASSES) * samples_per_class} images total).")


def download_kaggle(dest_dir: Path):
    """Downloads PlantVillage dataset using Kaggle CLI."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dataset_name = "emmarex/plantdisease"
    print(f"Executing Kaggle API command for dataset: {dataset_name}...")
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_name, "-p", str(dest_dir), "--unzip"],
            check=True
        )
        print(f"Dataset successfully downloaded and extracted to {dest_dir}")
    except FileNotFoundError:
        print("Error: 'kaggle' CLI is not installed or not in PATH.", file=sys.stderr)
        print("Please install via: pip install kaggle, or configure your ~/.kaggle/kaggle.json", file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Kaggle download failed with code {e.returncode}.", file=sys.stderr)


def verify_dataset(dest_dir: Path):
    """Scans and verifies images in the raw directory."""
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
            if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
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


def main():
    parser = argparse.ArgumentParser(description="PlantVillage Data Download and Verification")
    parser.add_argument("--dest", type=str, default="data/raw/plantvillage", help="Destination path for raw images")
    parser.add_argument("--source", choices=["kaggle", "smoke-test", "verify"], default="smoke-test",
                        help="Data source mode: kaggle, smoke-test, or verify")
    parser.add_argument("--samples-per-class", type=int, default=10, help="Samples per class for smoke-test")

    args = parser.parse_args()
    dest_path = Path(args.dest)

    if args.source == "kaggle":
        download_kaggle(dest_path)
        verify_dataset(dest_path)
    elif args.source == "smoke-test":
        create_smoke_test_dataset(dest_path, samples_per_class=args.samples_per_class)
        verify_dataset(dest_path)
    elif args.source == "verify":
        verify_dataset(dest_path)


if __name__ == "__main__":
    main()
