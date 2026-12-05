"""
src/data.py
Owner: Adham Mohamed Waheed (24100500) — Role 2: Data Engineer
Work Package: Data loading, cleaning, corruption & hash-based deduplication,
stratified leak-free splitting with leakage checks, scaling, class-weight
computation, training-only augmentation, and shared inference preprocessing.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

if TYPE_CHECKING:
    import tensorflow as tf


VALID_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _require_tensorflow():
    """Lazily imports TensorFlow when TF/Keras pipeline functions are invoked."""
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for tf.data or ImageDataGenerator pipelines. "
            "Install dependencies via: pip install -r requirements.txt"
        ) from exc


def resolve_path_column(dataframe: pd.DataFrame) -> str:
    """Returns the image filepath column name ('filepath' or 'image_path')."""
    for column in ("filepath", "image_path"):
        if column in dataframe.columns:
            return column
    raise ValueError("DataFrame must contain a 'filepath' or 'image_path' column.")


def resolve_label_id_column(dataframe: pd.DataFrame) -> str:
    """Returns the integer class index column name ('class_idx' or 'label_id')."""
    for column in ("class_idx", "label_id"):
        if column in dataframe.columns:
            return column
    raise ValueError("DataFrame must contain a 'class_idx' or 'label_id' column.")


# =====================================================================
# 1. Hashing, Corruption & Deduplication Utilities
# =====================================================================

def compute_image_hash(image_path: Union[str, Path], hash_size: int = 8) -> str:
    """Computes a difference hash (dHash) to detect duplicate and near-duplicate images."""
    try:
        with Image.open(image_path) as img:
            img = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
            pixels = np.array(img, dtype=np.float32)
            diff = pixels[:, 1:] > pixels[:, :-1]
            return hashlib.md5(diff.tobytes()).hexdigest()
    except Exception:
        return ""


def find_corrupted_images(data_dir: Union[str, Path]) -> Set[str]:
    """Scans all image files in data_dir and returns resolved paths of corrupted files."""
    data_path = Path(data_dir)
    corrupted_images: Set[str] = set()

    for img_path in data_path.glob("**/*"):
        if img_path.is_file() and img_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
            try:
                with Image.open(img_path) as img:
                    img.verify()
            except Exception:
                corrupted_images.add(str(img_path.resolve()))

    return corrupted_images


def find_duplicates(data_dir: Union[str, Path]) -> Tuple[Dict[str, List[str]], Set[str]]:
    """
    Computes exact MD5 file hashes across all images in data_dir.

    Returns:
        duplicates: dict mapping hash -> list of duplicate filepaths (len > 1)
        duplicate_paths_to_skip: set of extra duplicate filepaths (retaining first copy)
    """
    data_path = Path(data_dir)
    image_hashes: Dict[str, List[str]] = defaultdict(list)

    for img_path in sorted(data_path.glob("**/*")):
        if img_path.is_file() and img_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
            try:
                with open(img_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                image_hashes[file_hash].append(str(img_path.resolve()))
            except Exception:
                continue

    duplicates = {h: paths for h, paths in image_hashes.items() if len(paths) > 1}
    duplicate_paths_to_skip: Set[str] = set()
    for paths in duplicates.values():
        for extra_copy in paths[1:]:
            duplicate_paths_to_skip.add(extra_copy)

    return duplicates, duplicate_paths_to_skip


# =====================================================================
# 2. DataFrame Construction, EDA Stats & Leak-Free Splitting
# =====================================================================

def scan_and_catalog_dataset(
    data_dir: Union[str, Path],
    skip_corrupted: bool = True,
    skip_exact_duplicates: bool = False
) -> pd.DataFrame:
    """
    Scans the raw class-folder dataset directory, verifies readability,
    and computes perceptual hashes for duplicate-safe splitting.

    Returns a DataFrame with columns: ['filepath', 'label', 'class_idx', 'hash'].
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        return pd.DataFrame(columns=["filepath", "label", "class_idx", "hash"])

    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

    skip_dups: Set[str] = set()
    if skip_exact_duplicates:
        _, skip_dups = find_duplicates(data_path)

    records = []
    for cls_name in classes:
        cls_dir = data_path / cls_name
        for img_file in sorted(cls_dir.glob("*.*")):
            if img_file.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                continue

            resolved = str(img_file.resolve())
            if resolved in skip_dups:
                continue

            img_hash = compute_image_hash(img_file)
            if skip_corrupted and not img_hash:
                continue

            records.append({
                "filepath": resolved,
                "label": cls_name,
                "class_idx": class_to_idx[cls_name],
                "hash": img_hash,
            })

    return pd.DataFrame(records)


def build_dataframe(
    data_dir: Union[str, Path],
    corrupted_images: Optional[Set[str]] = None,
    duplicate_paths_to_skip: Optional[Set[str]] = None,
    include_hash: bool = True
) -> Tuple[pd.DataFrame, List[str], Dict[str, int]]:
    """
    Builds a clean pandas DataFrame from a class-folder dataset directory,
    filtering out corrupted images and duplicate image copies.

    Returns:
        dataframe: pd.DataFrame with ['image_path', 'label', 'label_id'] (+ 'hash' if include_hash)
        class_names: sorted list of class names
        label_to_id: dictionary mapping class_name to integer index
    """
    data_path = Path(data_dir)
    corrupted_set = {str(Path(p).resolve()) for p in (corrupted_images or [])}
    duplicate_set = {str(Path(p).resolve()) for p in (duplicate_paths_to_skip or [])}

    class_names = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    label_to_id = {name: idx for idx, name in enumerate(class_names)}

    records = []
    for class_name in class_names:
        class_dir = data_path / class_name
        for img_file in sorted(class_dir.glob("*.*")):
            if img_file.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                continue

            resolved_path = str(img_file.resolve())
            if resolved_path in corrupted_set or resolved_path in duplicate_set:
                continue

            row: Dict[str, Any] = {
                "image_path": resolved_path,
                "label": class_name,
                "label_id": label_to_id[class_name],
            }
            if include_hash:
                row["hash"] = compute_image_hash(img_file)
            records.append(row)

    dataframe = pd.DataFrame(records)
    return dataframe, class_names, label_to_id


def analyze_image_properties(
    df: pd.DataFrame,
    max_samples: int = 500,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Samples images from the dataset DataFrame to collect width, height,
    aspect ratio, color mode, and mean/std pixel statistics for EDA.
    """
    path_col = resolve_path_column(df)
    sample_df = df.sample(n=min(len(df), max_samples), random_state=random_state) if len(df) > max_samples else df

    stats = []
    for _, row in sample_df.iterrows():
        path = Path(row[path_col])
        try:
            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode
                arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                stats.append({
                    "filepath": str(path),
                    "label": row["label"],
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / max(height, 1), 3),
                    "mode": mode,
                    "file_size_kb": round(path.stat().st_size / 1024.0, 2),
                    "mean_r": float(arr[:, :, 0].mean()),
                    "mean_g": float(arr[:, :, 1].mean()),
                    "mean_b": float(arr[:, :, 2].mean()),
                })
        except Exception:
            continue

    return pd.DataFrame(stats)


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits dataset into stratified Train/Val/Test (70/15/15 by default),
    grouping by perceptual hash so duplicate/near-duplicate images stay in
    the exact same split to eliminate data leakage.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    path_col = resolve_path_column(df)
    label_col = resolve_label_id_column(df)

    if "hash" in df.columns and df["hash"].astype(bool).all():
        grouped = df.groupby("hash", sort=True).agg({
            path_col: list,
            "label": "first",
            label_col: "first",
        }).reset_index()

        test_and_val_ratio = val_ratio + test_ratio
        train_groups, test_val_groups = train_test_split(
            grouped,
            test_size=test_and_val_ratio,
            stratify=grouped[label_col],
            random_state=random_state,
        )

        relative_test_ratio = test_ratio / test_and_val_ratio
        val_groups, test_groups = train_test_split(
            test_val_groups,
            test_size=relative_test_ratio,
            stratify=test_val_groups[label_col],
            random_state=random_state,
        )

        train_df = df[df["hash"].isin(train_groups["hash"])].copy().reset_index(drop=True)
        val_df = df[df["hash"].isin(val_groups["hash"])].copy().reset_index(drop=True)
        test_df = df[df["hash"].isin(test_groups["hash"])].copy().reset_index(drop=True)
        return train_df, val_df, test_df

    test_and_val_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=test_and_val_ratio,
        stratify=df[label_col],
        random_state=random_state,
    )
    relative_test_ratio = test_ratio / test_and_val_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df[label_col],
        random_state=random_state,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def split_dataframe(
    dataframe: pd.DataFrame,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits DataFrame into stratified 70% Train, 15% Validation, and 15% Test partitions.
    Automatically delegates to hash-grouped splitting when 'hash' is present.
    """
    if "hash" in dataframe.columns:
        return split_dataset(dataframe, random_state=random_state)

    train_df, temp_df = train_test_split(
        dataframe,
        test_size=0.30,
        random_state=random_state,
        stratify=dataframe["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def verify_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Verifies zero path overlap, zero perceptual-hash overlap, and label consistency
    across train, validation, and test splits. Raises AssertionError on leakage.
    """
    path_col = resolve_path_column(train_df)
    train_paths = set(train_df[path_col].astype(str))
    val_paths = set(val_df[path_col].astype(str))
    test_paths = set(test_df[path_col].astype(str))

    path_overlap = {
        "train_val": len(train_paths & val_paths),
        "train_test": len(train_paths & test_paths),
        "val_test": len(val_paths & test_paths),
    }
    assert all(v == 0 for v in path_overlap.values()), f"Filepath leakage detected: {path_overlap}"

    hash_overlap = {"train_val": 0, "train_test": 0, "val_test": 0}
    if all("hash" in split.columns for split in (train_df, val_df, test_df)):
        train_hashes = set(train_df["hash"].dropna().astype(str)) - {""}
        val_hashes = set(val_df["hash"].dropna().astype(str)) - {""}
        test_hashes = set(test_df["hash"].dropna().astype(str)) - {""}
        hash_overlap = {
            "train_val": len(train_hashes & val_hashes),
            "train_test": len(train_hashes & test_hashes),
            "val_test": len(val_hashes & test_hashes),
        }
        assert all(v == 0 for v in hash_overlap.values()), f"Hash leakage detected: {hash_overlap}"

    train_labels = set(train_df["label"].astype(str))
    unseen_val = set(val_df["label"].astype(str)) - train_labels
    unseen_test = set(test_df["label"].astype(str)) - train_labels
    assert not unseen_val and not unseen_test, (
        f"Unseen labels outside training split: val={unseen_val}, test={unseen_test}"
    )

    return {
        "is_leak_free": True,
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
        "path_overlap": path_overlap,
        "hash_overlap": hash_overlap,
        "num_classes": len(train_labels),
    }


# =====================================================================
# 3. Class Weight Calculation & Shared Inference Preprocessing
# =====================================================================

def calculate_class_weights(train_df: pd.DataFrame) -> Dict[int, float]:
    """Computes balanced inverse-frequency class weights from the training split only."""
    col = resolve_label_id_column(train_df)
    classes = np.unique(train_df[col])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df[col].values,
    )
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def get_class_weights(train_df: pd.DataFrame) -> Dict[int, float]:
    """Alias for calculate_class_weights for notebook compatibility."""
    return calculate_class_weights(train_df)


def preprocess_pil_image(
    image_input: Union[str, Path, Image.Image],
    target_size: Tuple[int, int] = (224, 224),
    add_batch_dim: bool = True
) -> np.ndarray:
    """
    Single shared RGB image preprocessing function used by inference and baselines.
    Resizes with bilinear interpolation and scales pixel values to [0.0, 1.0].
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            rgb = img.convert("RGB")
            resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
            img_arr = np.asarray(resized, dtype=np.float32) / 255.0
    elif isinstance(image_input, Image.Image):
        rgb = image_input.convert("RGB") if image_input.mode != "RGB" else image_input
        resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
        img_arr = np.asarray(resized, dtype=np.float32) / 255.0
    else:
        raise TypeError(f"Expected file path or PIL.Image.Image, got {type(image_input).__name__}")

    return np.expand_dims(img_arr, axis=0) if add_batch_dim else img_arr


# =====================================================================
# 4. Keras ImageDataGenerator Pipeline
# =====================================================================

def get_data_generators(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment: bool = True,
    brightness_range: Optional[Tuple[float, float]] = None,
    seed: int = 42
):
    """
    Creates Keras DataFrameIterators with training-only data augmentation
    and deterministic [0, 1] pixel rescaling on validation and test splits.
    """
    tf = _require_tensorflow()
    ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator

    filepath_col = resolve_path_column(train_df)
    classes = sorted(train_df["label"].astype(str).unique().tolist())

    if augment:
        aug_kwargs: Dict[str, Any] = {
            "rescale": 1.0 / 255.0,
            "rotation_range": 20,
            "width_shift_range": 0.1,
            "height_shift_range": 0.1,
            "shear_range": 0.1,
            "zoom_range": 0.15,
            "horizontal_flip": True,
            "vertical_flip": True,
            "fill_mode": "nearest",
        }
        if brightness_range is not None:
            aug_kwargs["brightness_range"] = list(brightness_range)
        train_datagen = ImageDataGenerator(**aug_kwargs)
    else:
        train_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col=filepath_col,
        y_col="label",
        classes=classes,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=seed,
    )

    val_generator = val_test_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col=resolve_path_column(val_df),
        y_col="label",
        classes=classes,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    test_generator = val_test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col=resolve_path_column(test_df),
        y_col="label",
        classes=classes,
        target_size=target_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, val_generator, test_generator


# =====================================================================
# 5. High-Performance tf.data Pipeline
# =====================================================================

def preprocess_image(
    image_path: "tf.Tensor",
    label: "tf.Tensor",
    num_classes: Optional[int] = None,
    img_size: int = 224
) -> Tuple["tf.Tensor", "tf.Tensor"]:
    """Reads, decodes, resizes, and scales an image tensor to [0.0, 1.0]."""
    tf = _require_tensorflow()
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [img_size, img_size])
    image = image / 255.0

    if num_classes is not None:
        label = tf.one_hot(label, depth=num_classes)

    return image, label


def create_dataset(
    dataframe: pd.DataFrame,
    num_classes: Optional[int] = None,
    img_size: int = 224,
    batch_size: int = 32,
    training: bool = False,
    seed: int = 42
) -> "tf.data.Dataset":
    """Creates an optimized tf.data.Dataset with parallel mapping, batching, and prefetching."""
    tf = _require_tensorflow()
    path_col = resolve_path_column(dataframe)
    label_col = resolve_label_id_column(dataframe)

    paths = dataframe[path_col].values
    labels = dataframe[label_col].values.astype("int32")

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(buffer_size=min(len(dataframe), 10000), seed=seed)

    dataset = dataset.map(
        lambda p, l: preprocess_image(p, l, num_classes=num_classes, img_size=img_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def create_augmentation() -> "tf.keras.Sequential":
    """Creates a tf.keras sequential data augmentation model for training."""
    tf = _require_tensorflow()
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
    ], name="data_augmentation")


# =====================================================================
# 6. Serialization & Persistence Utilities
# =====================================================================

def save_processed_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Union[str, Path] = "data/processed"
) -> None:
    """Saves train, validation, and test manifest CSVs and ordered class names JSON."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_path / "train.csv", index=False)
    val_df.to_csv(out_path / "val.csv", index=False)
    test_df.to_csv(out_path / "test.csv", index=False)

    class_names = sorted(train_df["label"].astype(str).unique().tolist())
    with open(out_path / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Splits and class names saved to {out_dir}")
