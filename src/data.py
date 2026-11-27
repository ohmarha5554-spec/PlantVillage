"""
src/data.py
Dataset loading, cleaning, hash-based deduplication, stratified splitting,
augmentation pipelines, and class-weight computation for PlantVillage.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def compute_image_hash(image_path: Path, hash_size: int = 8) -> str:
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


def scan_and_catalog_dataset(data_dir: str or Path) -> pd.DataFrame:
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

    # Group by hash to ensure near-identical images are never split across train and test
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

    # Explode groups back to original individual records
    train_df = df[df['hash'].isin(train_groups['hash'])].copy().reset_index(drop=True)
    val_df = df[df['hash'].isin(val_groups['hash'])].copy().reset_index(drop=True)
    test_df = df[df['hash'].isin(test_groups['hash'])].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def calculate_class_weights(train_df: pd.DataFrame) -> Dict[int, float]:
    """Computes inverse frequency class weights to counteract class imbalance."""
    classes = np.unique(train_df['class_idx'])
    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=train_df['class_idx'].values
    )
    return {int(cls): float(w) for cls, w in zip(classes, weights)}


def get_data_generators(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment: bool = True
) -> Tuple[ImageDataGenerator, ImageDataGenerator, ImageDataGenerator]:
    """Creates Keras ImageDataGenerators with data augmentation for training."""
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
        x_col='filepath',
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_test_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col='filepath',
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    test_generator = val_test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='filepath',
        y_col='label',
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator


def save_processed_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, out_dir: str = "data/processed"):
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
