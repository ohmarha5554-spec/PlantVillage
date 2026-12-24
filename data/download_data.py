"""
data/download_data.py
Owner: Adham Mohamed Waheed (24100500) — Role 2: Data Engineer
Work Package: Real-dataset acquisition (GitHub / Kaggle / TFDS / local zip / PlantDoc),
folder normalization, and image integrity verification.
"""

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from PIL import Image

PLANT_VILLAGE_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
KAGGLE_DATASET = "abdallahalidev/plantvillage-dataset"
# Maps each original photo name to the physical leaf it shows; src.data uses it for splitting.
LEAF_MAP_NAME = "leaf-map.json"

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


def extract_local_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Extracts a local PlantVillage/Mendeley zip archive and normalizes its 38 class folders."""
    archive = Path(zip_path).expanduser().resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Dataset zip archive not found: {archive}")

    dest_dir.mkdir(parents=True, exist_ok=True)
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


def _install_color_images(color_dir: Path, dest_dir: Path) -> int:
    """Moves the 38 class folders of an RGB PlantVillage copy into dest_dir; returns the image count."""
    missing = [name for name in PLANT_VILLAGE_CLASSES if not (color_dir / name).is_dir()]
    if missing:
        raise RuntimeError(f"{color_dir} is not the 38-class PlantVillage release; missing folders: {missing}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in PLANT_VILLAGE_CLASSES:
        _merge_move_dir(color_dir / name, dest_dir / name)
    return sum(1 for name in PLANT_VILLAGE_CLASSES for f in (dest_dir / name).iterdir() if f.is_file())


def _remove_clone(clone_dir: Path) -> None:
    """Deletes a temporary git clone, including the read-only pack files git creates on Windows."""
    def _retry_writable(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if clone_dir.exists():
        shutil.rmtree(clone_dir, onerror=_retry_writable)


def download_github(dest_dir: Path) -> None:
    """
    Downloads the 38 RGB class folders and leaf-map.json from the PlantVillage authors'
    repository. Needs only git: no account and no TensorFlow Datasets. The segmented and
    grayscale copies are skipped (sparse checkout).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    clone_dir = dest_dir.parent / "_plantvillage_clone"
    _remove_clone(clone_dir)
    print(f"Downloading PlantVillage colour images from {PLANT_VILLAGE_REPO} ...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", PLANT_VILLAGE_REPO, str(clone_dir)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(clone_dir), "-c", "core.longpaths=true", "sparse-checkout", "set", "raw/color"],
            check=True,
        )
        leaf_map_src = clone_dir / LEAF_MAP_NAME
        if not leaf_map_src.is_file():
            subprocess.run(
                ["git", "-C", str(clone_dir), "checkout", "HEAD", "--", LEAF_MAP_NAME],
                check=False,
            )
        if leaf_map_src.is_file():
            shutil.copy2(leaf_map_src, dest_dir / LEAF_MAP_NAME)
        total = _install_color_images(clone_dir / "raw" / "color", dest_dir)
    finally:
        _remove_clone(clone_dir)
    print(f"PlantVillage ready at {dest_dir}: {total} images in {len(PLANT_VILLAGE_CLASSES)} classes.")


def download_kaggle(dest_dir: Path) -> None:
    """Downloads the 38-class Kaggle mirror with kagglehub and keeps its colour images."""
    import kagglehub

    root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    color_dir = next((p for p in root.rglob("color") if p.is_dir()), None)
    if color_dir is None:
        raise RuntimeError(f"No 'color' folder found in the Kaggle download at {root}")
    total = _install_color_images(color_dir, dest_dir)
    print(f"PlantVillage ready at {dest_dir}: {total} images in {len(PLANT_VILLAGE_CLASSES)} classes.")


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
    _remove_clone(staging)
    print(f"Cloning PlantDoc field evaluation dataset from {repo_url}...")
    try:
        # Only the test folder is evaluated; the whole repository is about 1 GB. Some file names contain
        # characters such as "?" that Windows refuses, so git cannot check them out: read a tar instead.
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", repo_url, str(staging)], check=True
        )
        archive = staging / "test.tar"
        subprocess.run(
            ["git", "-C", str(staging), "-c", "core.protectNTFS=false", "archive", "-o", "test.tar", "HEAD", "test"],
            check=True,
        )
        with tarfile.open(archive) as tar:
            for member in tar:
                if member.isfile():
                    _, class_name, file_name = member.name.split("/")
                    target = dest_dir / "test" / class_name / re.sub(r'[<>:"|?*]', "_", file_name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(tar.extractfile(member).read())
        print(f"PlantDoc dataset ready at {dest_dir}")
    except Exception as exc:
        print(f"PlantDoc download unavailable ({exc}). Place PlantDoc under {dest_dir} manually.", file=sys.stderr)
    finally:
        _remove_clone(staging)
    return dest_dir


def main() -> None:
    """CLI entry point for dataset acquisition (GitHub/Kaggle/TFDS/local zip/PlantDoc) and verification."""
    parser = argparse.ArgumentParser(description="PlantVillage Data Download and Verification")
    parser.add_argument("--dest", type=str, default="data/raw/plantvillage", help="Destination path for raw images")
    parser.add_argument(
        "--source",
        choices=["github", "kaggle", "tfds", "zip", "plantdoc", "verify"],
        default="github",
        help="Data source mode: github (default, no account needed), kaggle, tfds, zip, plantdoc, or verify",
    )
    parser.add_argument(
        "--zip-path",
        type=str,
        default=None,
        help="Path to local dataset archive (e.g. Plant_leaf_diseases_dataset_with_augmentation.zip) when using --source zip",
    )

    args = parser.parse_args()
    dest_path = Path(args.dest)

    if args.source == "zip":
        if not args.zip_path:
            raise ValueError("--zip-path is required when --source zip is selected.")
        extract_local_zip(Path(args.zip_path), dest_path)
        verify_dataset(dest_path)
    elif args.source == "github":
        download_github(dest_path)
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
    elif args.source == "verify":
        verify_dataset(dest_path)


if __name__ == "__main__":
    main()
