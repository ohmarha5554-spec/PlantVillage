"""
src/data.py
Dataset loading, cleaning, hash-based deduplication, stratified splitting,
augmentation pipelines, class-weight computation, and tf.data pipelines for PlantVillage.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Set, Union
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# =====================================================================
# 1. Hashing & Deduplication Utilities
# =====================================================================

def compute_image_hash(image_path: Union[str, Path], hash_size: int = 8) -> str:
    """Computes a difference hash (dHash) to detect duplicate and near-duplicate images."""
    try:
        with Image.open(image_path) as img:
            img = img.convert('L').resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
            pixels = np.array(img, dtype=np.float32)
            # Compare adjacent pixels
            diff = pixels[:, 1:] > pixels[:, :-1]
            return hashlib.md5(diff.tobytes()).hexdigest()
    except Exception:
        return ""


def find_corrupted_images(data_dir: Union[str, Path]) -> Set[str]:
    """Scans all image files in data_dir and identifies unreadable/corrupted files."""
    data_path = Path(data_dir)
    corrupted_images = set()

    for img_path in data_path.glob("**/*"):
        if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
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
        duplicates: dict mapping hash to list of filepaths with that hash (size > 1)
        duplicate_paths_to_skip: set of extra duplicate filepaths (keeps the first copy)
    """
    data_path = Path(data_dir)
    image_hashes = defaultdict(list)

    for img_path in data_path.glob("**/*"):
        if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            try:
                with open(img_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                image_hashes[file_hash].append(str(img_path.resolve()))
            except Exception:
                continue

    duplicates = {h: paths for h, paths in image_hashes.items() if len(paths) > 1}
    duplicate_paths_to_skip = set()
    for paths in duplicates.values():
        for extra_copy in paths[1:]:
            duplicate_paths_to_skip.add(extra_copy)

    return duplicates, duplicate_paths_to_skip


# =====================================================================
# 2. DataFrame Construction & Splitting
# =====================================================================

def scan_and_catalog_dataset(data_dir: Union[str, Path]) -> pd.DataFrame:
    """
    Scans the raw dataset directory, extracts labels, file paths, and hashes for deduplication.
    Returns a DataFrame with columns: ['filepath', 'label', 'class_idx', 'hash']
    """
    data_path = Path(data_dir)
    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

    records = []
    for cls_name in classes:
        cls_dir = data_path / cls_name
        for img_file in cls_dir.glob("*.*"):
            if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                img_hash = compute_image_hash(img_file)
                records.append({
                    "filepath": str(img_file.resolve()),
                    "label": cls_name,
                    "class_idx": class_to_idx[cls_name],
                    "hash": img_hash
                })

    df = pd.DataFrame(records)
    return df


def build_dataframe(
    data_dir: Union[str, Path],
    corrupted_images: Optional[Set[str]] = None,
    duplicate_paths_to_skip: Optional[Set[str]] = None
) -> Tuple[pd.DataFrame, List[str], Dict[str, int]]:
    """
    Builds a clean pandas DataFrame from a class-folder dataset directory,
    filtering out corrupted images and duplicate image copies.
    Returns:
        dataframe: pd.DataFrame with ['image_path', 'label', 'label_id']
        class_names: sorted list of class names
        label_to_id: dictionary mapping class_name to integer index
    """
    data_path = Path(data_dir)
    corrupted_images = set(corrupted_images or [])
    duplicate_paths_to_skip = set(duplicate_paths_to_skip or [])

    class_names = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    label_to_id = {name: idx for idx, name in enumerate(class_names)}

    image_paths = []
    labels = []

    for class_name in class_names:
        class_dir = data_path / class_name
        for img_file in class_dir.glob("*.*"):
            if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue

            resolved_path = str(img_file.resolve())
            if resolved_path in corrupted_images:
                continue
            if resolved_path in duplicate_paths_to_skip:
                continue

            image_paths.append(resolved_path)
            labels.append(class_name)

    df = pd.DataFrame({
        "image_path": image_paths,
        "label": labels
    })
    df["label_id"] = df["label"].map(label_to_id)

    return df, class_names, label_to_id


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits dataset into stratified Train/Val/Test (70/15/15 by default),
    ensuring that duplicate images (identical hash) stay in the same split to avoid data leakage.
    """
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Splits must sum to 1.0"

    grouped = df.groupby('hash').agg({
        'filepath': list,
        'label': 'first',
        'class_idx': 'first'
    }).reset_index()

    test_and_val_ratio = val_ratio + test_ratio
    train_groups, test_val_groups = train_test_split(
        grouped,
        test_size=test_and_val_ratio,
        stratify=grouped['class_idx'],
        random_state=random_state
    )

    relative_test_ratio = test_ratio / test_and_val_ratio
    val_groups, test_groups = train_test_split(
        test_val_groups,
        test_size=relative_test_ratio,
        stratify=test_val_groups['class_idx'],
        random_state=random_state
    )

    train_df = df[df['hash'].isin(train_groups['hash'])].copy().reset_index(drop=True)
    val_df = df[df['hash'].isin(val_groups['hash'])].copy().reset_index(drop=True)
    test_df = df[df['hash'].isin(test_groups['hash'])].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def split_dataframe(
    dataframe: pd.DataFrame,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits DataFrame into stratified 70% Train, 15% Validation, and 15% Test partitions.
    """
    train_df, temp_df = train_test_split(
        dataframe,
        test_size=0.30,
        random_state=random_state,
        stratify=dataframe["label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_df["label"]
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


# =====================================================================
# 3. Class Weight Calculation
# =====================================================================

def calculate_class_weights(train_df: pd.DataFrame) -> Dict[int, float]:
    """Computes inverse frequency class weights to counteract class imbalance."""
    col = 'class_idx' if 'class_idx' in train_df.columns else 'label_id'
    classes = np.unique(train_df[col])
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=train_df[col].values
    )
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def get_class_weights(train_df: pd.DataFrame) -> Dict[int, float]:
    """Alias for calculate_class_weights for notebook compatibility."""
    return calculate_class_weights(train_df)


# =====================================================================
# 4. Keras ImageDataGenerator Pipeline
# =====================================================================

def get_data_generators(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment: bool = True
) -> Tuple[ImageDataGenerator, ImageDataGenerator, ImageDataGenerator]:
    """Creates Keras ImageDataGenerators with optional data augmentation for training."""
    filepath_col = 'filepath' if 'filepath' in train_df.columns else 'image_path'

    if augment:
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.15,
            horizontal_flip=True,
            vertical_flip=True,
            fill_mode="nearest"
        )
    else:
        train_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col=filepath_col,
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_test_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col=filepath_col,
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    test_generator = val_test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col=filepath_col,
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator


# =====================================================================
# 5. High-Performance tf.data Pipeline
# =====================================================================

def preprocess_image(
    image_path: tf.Tensor,
    label: tf.Tensor,
    num_classes: Optional[int] = None,
    img_size: int = 224
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Reads, decodes, resizes, and normalizes an image tensor."""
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
    training: bool = False
) -> tf.data.Dataset:
    """
    Creates an optimized tf.data.Dataset with parallel mapping, batching, and prefetching.
    """
    path_col = "image_path" if "image_path" in dataframe.columns else "filepath"
    label_col = "label_id" if "label_id" in dataframe.columns else "class_idx"

    paths = dataframe[path_col].values
    labels = dataframe[label_col].values.astype("int32")

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(buffer_size=min(len(dataframe), 10000), seed=42)

    dataset = dataset.map(
        lambda p, l: preprocess_image(p, l, num_classes=num_classes, img_size=img_size),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def create_augmentation() -> tf.keras.Sequential:
    """Creates a tf.keras sequential data augmentation model."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10)
    ], name="data_augmentation")


# =====================================================================
# 6. Serialization & Persistence Utilities
# =====================================================================

def save_processed_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Union[str, Path] = "data/processed"
):
    """Saves the train, validation, and test manifest CSVs and class names mapping."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_path / "train.csv", index=False)
    val_df.to_csv(out_path / "val.csv", index=False)
    test_df.to_csv(out_path / "test.csv", index=False)

    class_names = sorted(train_df['label'].unique().tolist())
    with open(out_path / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"Splits and class names saved to {out_dir}")
