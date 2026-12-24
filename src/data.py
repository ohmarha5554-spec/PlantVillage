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
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.utils.config import portable_path

if TYPE_CHECKING:
    import tensorflow as tf


VALID_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
LEAF_MAP_NAME = "leaf-map.json"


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
    """
    Orientation-invariant difference hash (dHash) used to keep near-duplicates in one split.

    The image is shrunk to a (hash_size + 1) x (hash_size + 1) grayscale square. For each of
    its 8 orientations (4 rotations x horizontal flip) a dHash is taken: compare every pixel
    with its right neighbour on the first hash_size rows. The smallest of the 8 hashes is
    returned, so resized, re-compressed, rotated (90/180/270) and flipped copies of the same
    leaf get the same hash. Returns "" when the file cannot be read (corrupted image).
    """
    try:
        with Image.open(image_path) as img:
            small = img.convert("L").resize((hash_size + 1, hash_size + 1), Image.Resampling.BILINEAR)
            pixels = np.array(small, dtype=np.float32)
    except Exception:
        return ""

    candidates = []
    for flipped in (pixels, np.fliplr(pixels)):
        for k in range(4):
            view = np.rot90(flipped, k)[:hash_size, :]
            diff = view[:, 1:] > view[:, :-1]
            candidates.append(hashlib.md5(diff.tobytes()).hexdigest())
    return min(candidates)


def load_leaf_map(data_dir: Union[str, Path]) -> Dict[str, List[str]]:
    """Reads the dataset authors' leaf-map.json (photo name -> physical leaf ids); {} when absent."""
    path = Path(data_dir) / LEAF_MAP_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def leaf_id_for_image(image_path: Union[str, Path], label: str, leaf_map: Dict[str, List[str]]) -> str:
    """
    Returns the physical-leaf id of a PlantVillage photo, or "" when it is not in the map.
    Files are named "<uuid>___<photo name>.JPG"; the map is keyed by the lower-case photo name.
    """
    photo_name = Path(image_path).stem.split("___")[-1].strip().lower()
    return next((leaf for leaf in leaf_map.get(photo_name, []) if leaf.startswith(f"{label}:::")), "")


def assign_split_groups(hashes: List[str], leaf_ids: List[str]) -> List[str]:
    """
    Joins images that share a near-duplicate hash OR a physical leaf into one group
    (union-find, so links chain), and returns a group id per image. split_dataset keeps
    each group inside a single split.
    """
    parent = list(range(len(hashes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen: Dict[Tuple[str, str], int] = {}
    for i, (img_hash, leaf) in enumerate(zip(hashes, leaf_ids)):
        for key in (("hash", img_hash), ("leaf", leaf)):
            if key[1]:
                parent[find(i)] = find(first_seen.setdefault(key, i))
    return [hashes[find(i)] or f"image-{find(i)}" for i in range(len(hashes))]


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

def _list_class_images(data_path: Path) -> Tuple[List[str], List[Tuple[str, Path]]]:
    """Returns sorted class-folder names and every (class_name, image_file) pair under data_path."""
    classes = sorted(d.name for d in data_path.iterdir() if d.is_dir())
    files: List[Tuple[str, Path]] = []
    for cls_name in classes:
        for img_file in sorted((data_path / cls_name).glob("*.*")):
            if img_file.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                files.append((cls_name, img_file))
    return classes, files


def scan_and_catalog_dataset(
    data_dir: Union[str, Path],
    skip_corrupted: bool = True,
    skip_exact_duplicates: bool = False
) -> pd.DataFrame:
    """
    Scans the raw class-folder dataset directory, verifies readability,
    and computes perceptual hashes for duplicate-safe splitting.

    Returns a DataFrame with columns: ['filepath', 'label', 'class_idx', 'hash', 'group'].
    'group' joins near-duplicates and photos of the same physical leaf (assign_split_groups).
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        return pd.DataFrame(columns=["filepath", "label", "class_idx", "hash", "group"])

    classes, image_files = _list_class_images(data_path)
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

    skip_dups: Set[str] = set()
    if skip_exact_duplicates:
        _, skip_dups = find_duplicates(data_path)

    kept = [(cls_name, img) for cls_name, img in image_files if str(img.resolve()) not in skip_dups]
    # Image decoding releases the GIL, so threads speed up hashing; map() keeps the file order.
    with ThreadPoolExecutor() as pool:
        hashes = list(pool.map(compute_image_hash, [img for _, img in kept]))

    leaf_map = load_leaf_map(data_path)
    records = []
    leaf_ids = []
    for (cls_name, img_file), img_hash in zip(kept, hashes):
        if skip_corrupted and not img_hash:
            continue

        leaf_ids.append(leaf_id_for_image(img_file, cls_name, leaf_map))
        records.append({
            "filepath": str(img_file.resolve()),
            "label": cls_name,
            "class_idx": class_to_idx[cls_name],
            "hash": img_hash,
        })

    catalog = pd.DataFrame(records)
    if not catalog.empty:
        catalog["group"] = assign_split_groups(catalog["hash"].tolist(), leaf_ids)
    return catalog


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

    class_names, image_files = _list_class_images(data_path)
    label_to_id = {name: idx for idx, name in enumerate(class_names)}

    records = []
    for class_name, img_file in image_files:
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
    keeping every group in one split to eliminate data leakage. A group is the
    'group' column (same physical leaf or near-duplicate) when the catalog has it,
    otherwise the perceptual 'hash' alone.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    path_col = resolve_path_column(df)
    label_col = resolve_label_id_column(df)

    group_col = "group" if "group" in df.columns else "hash"
    if group_col in df.columns and df[group_col].astype(bool).all():
        grouped = df.groupby(group_col, sort=True).agg({
            path_col: list,
            "label": "first",
            label_col: "first",
        }).reset_index()

        class_counts = grouped[label_col].value_counts()
        can_group_split = (
            len(grouped) >= 3
            and len(class_counts) >= 2
            and int(class_counts.min()) >= 3
        )
        if can_group_split:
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

            train_df = df[df[group_col].isin(train_groups[group_col])].copy().reset_index(drop=True)
            val_df = df[df[group_col].isin(val_groups[group_col])].copy().reset_index(drop=True)
            test_df = df[df[group_col].isin(test_groups[group_col])].copy().reset_index(drop=True)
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


def subsample_split(split_df: pd.DataFrame, fraction: float, random_state: int = 42) -> pd.DataFrame:
    """Returns a class-stratified fraction of one split, keeping at least one image per class."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    label_col = resolve_label_id_column(split_df)
    parts = [
        group.sample(n=max(1, round(len(group) * fraction)), random_state=random_state)
        for _, group in split_df.groupby(label_col)
    ]
    return pd.concat(parts).sort_index().reset_index(drop=True)


def split_dataframe(
    dataframe: pd.DataFrame,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Notebook-compatible wrapper: stratified 70 / 15 / 15 split through split_dataset,
    which groups duplicate images by hash when a 'hash' column is present.
    """
    return split_dataset(dataframe, random_state=random_state)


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

    group_overlap = {"train_val": 0, "train_test": 0, "val_test": 0}
    if all("group" in split.columns for split in (train_df, val_df, test_df)):
        train_g, val_g, test_g = (set(split["group"].astype(str)) for split in (train_df, val_df, test_df))
        group_overlap = {
            "train_val": len(train_g & val_g),
            "train_test": len(train_g & test_g),
            "val_test": len(val_g & test_g),
        }
        assert all(v == 0 for v in group_overlap.values()), f"Same-leaf leakage detected: {group_overlap}"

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
        "group_overlap": group_overlap,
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


def _resize_and_scale(image: Image.Image, target_size: Tuple[int, int]) -> np.ndarray:
    """Converts to RGB, resizes bilinearly to target_size (height, width) and scales to [0, 1]."""
    height, width = int(target_size[0]), int(target_size[1])
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    resized = rgb.resize((width, height), Image.Resampling.BILINEAR)  # PIL takes (width, height)
    return np.asarray(resized, dtype=np.float32) / 255.0


def preprocess_pil_image(
    image_input: Union[str, Path, Image.Image],
    target_size: Tuple[int, int] = (224, 224),
    add_batch_dim: bool = True
) -> np.ndarray:
    """
    The single image preprocessing function of the project.

    Used by training (DataFrameImageSequence), the tf.data pipeline (create_dataset),
    the baselines, evaluation and inference (src.predict), so a raw image always becomes
    the same tensor: RGB, bilinear resize to target_size = (height, width), pixels / 255.
    """
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            img_arr = _resize_and_scale(img, target_size)
    elif isinstance(image_input, Image.Image):
        img_arr = _resize_and_scale(image_input, target_size)
    else:
        raise TypeError(f"Expected file path or PIL.Image.Image, got {type(image_input).__name__}")

    return np.expand_dims(img_arr, axis=0) if add_batch_dim else img_arr


# =====================================================================
# 4. Cross-Version Batch Sequence / Data Generator Pipeline
# =====================================================================

try:
    import tensorflow as _tf_seq_mod
    _SequenceBase = _tf_seq_mod.keras.utils.Sequence
    _IS_KERAS_SEQUENCE = True
except Exception:
    _SequenceBase = object
    _IS_KERAS_SEQUENCE = False


def _augment_pil_image(
    img: Image.Image,
    rng: np.random.Generator,
    brightness_range: Optional[Tuple[float, float]] = None,
) -> Image.Image:
    """Applies deterministic-seeded training-only geometric and photometric augmentations."""
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    angle = float(rng.uniform(-20.0, 20.0))
    if abs(angle) > 0.5:
        img = img.rotate(angle, resample=Image.Resampling.BILINEAR)

    width, height = img.size
    zoom = float(rng.uniform(0.85, 1.0))
    if zoom < 0.99:
        crop_w = max(1, int(round(width * zoom)))
        crop_h = max(1, int(round(height * zoom)))
        max_dx = max(0, width - crop_w)
        max_dy = max(0, height - crop_h)
        left = int(rng.integers(0, max_dx + 1)) if max_dx > 0 else 0
        top = int(rng.integers(0, max_dy + 1)) if max_dy > 0 else 0
        img = img.crop((left, top, left + crop_w, top + crop_h)).resize(
            (width, height), Image.Resampling.BILINEAR
        )

    if brightness_range is not None and len(brightness_range) == 2:
        low, high = float(brightness_range[0]), float(brightness_range[1])
        factor = float(rng.uniform(min(low, high), max(low, high)))
        img = ImageEnhance.Brightness(img).enhance(factor)

    return img


class DataFrameImageSequence(_SequenceBase):  # type: ignore[misc]
    """
    Keras 2 & Keras 3 compatible batch sequence loading images directly from a split DataFrame.
    Supports training-only augmentation, deterministic shuffling, one-hot labels, and both
    Keras Sequence indexing (`seq[i]`, `for x, y in seq`) and iterator stepping (`next(seq)`).
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        classes: List[str],
        target_size: Tuple[int, int] = (224, 224),
        batch_size: int = 32,
        shuffle: bool = False,
        augment: bool = False,
        brightness_range: Optional[Tuple[float, float]] = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        if _IS_KERAS_SEQUENCE:
            super().__init__(**kwargs)

        if dataframe.empty:
            raise ValueError("DataFrameImageSequence received an empty DataFrame.")

        self.dataframe = dataframe.reset_index(drop=True)
        self.path_col = resolve_path_column(self.dataframe)
        self.classes_list = list(classes)
        self.class_indices: Dict[str, int] = {cls: idx for idx, cls in enumerate(self.classes_list)}
        self.num_classes = len(self.classes_list)

        mapped = self.dataframe["label"].astype(str).map(self.class_indices)
        if mapped.isna().any():
            unknown = sorted(self.dataframe.loc[mapped.isna(), "label"].astype(str).unique())
            raise ValueError(f"Unknown labels in split DataFrame: {unknown}")

        self.classes = mapped.to_numpy(dtype=np.int64)
        self.filepaths = self.dataframe[self.path_col].astype(str).tolist()
        self.target_size = (int(target_size[0]), int(target_size[1]))
        self.batch_size = int(batch_size)
        self.samples = len(self.filepaths)
        self.shuffle = bool(shuffle)
        self.augment = bool(augment)
        self.brightness_range = brightness_range
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._indices = np.arange(self.samples, dtype=np.int64)
        self._cursor = 0
        self.reset()

    def __len__(self) -> int:
        return max(1, math.ceil(self.samples / self.batch_size))

    def _shuffle_indices(self) -> None:
        self._indices = np.arange(self.samples, dtype=np.int64)
        if self.shuffle:
            self._rng.shuffle(self._indices)

    def reset(self) -> None:
        """Resets batch iteration cursor and refreshes permutation."""
        self._cursor = 0
        self._rng = np.random.default_rng(self.seed)
        self._shuffle_indices()

    def on_epoch_end(self) -> None:
        """Shuffles dataset indices at epoch boundaries when shuffle=True."""
        if self.shuffle:
            self._rng.shuffle(self._indices)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Batch index {idx} out of range for {len(self)} batches.")
        start = idx * self.batch_size
        end = min(start + self.batch_size, self.samples)
        batch_idx = self._indices[start:end]

        h, w = self.target_size
        x_batch = np.empty((len(batch_idx), h, w, 3), dtype=np.float32)
        y_batch = np.zeros((len(batch_idx), self.num_classes), dtype=np.float32)

        for out_pos, sample_idx in enumerate(batch_idx):
            with Image.open(self.filepaths[sample_idx]) as img:
                rgb = img.convert("RGB")
                if self.augment:
                    rgb = _augment_pil_image(rgb, self._rng, self.brightness_range)
                x_batch[out_pos] = preprocess_pil_image(rgb, target_size=self.target_size, add_batch_dim=False)
            y_batch[out_pos, int(self.classes[sample_idx])] = 1.0

        return x_batch, y_batch

    def __iter__(self):
        for batch_i in range(len(self)):
            yield self[batch_i]

    def __next__(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._cursor >= len(self):
            self._cursor = 0
            self.on_epoch_end()
        batch = self[self._cursor]
        self._cursor += 1
        return batch


def create_dataframe_sequences(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment: bool = True,
    brightness_range: Optional[Tuple[float, float]] = None,
    seed: int = 42,
) -> Tuple[DataFrameImageSequence, DataFrameImageSequence, DataFrameImageSequence]:
    """Creates train, validation, and test DataFrameImageSequence objects without TensorFlow dependency."""
    classes = sorted(train_df["label"].astype(str).unique().tolist())

    train_seq = DataFrameImageSequence(
        dataframe=train_df,
        classes=classes,
        target_size=target_size,
        batch_size=batch_size,
        shuffle=True,
        augment=augment,
        brightness_range=brightness_range,
        seed=seed,
    )
    val_seq = DataFrameImageSequence(
        dataframe=val_df,
        classes=classes,
        target_size=target_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        seed=seed,
    )
    test_seq = DataFrameImageSequence(
        dataframe=test_df,
        classes=classes,
        target_size=target_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
        seed=seed,
    )
    return train_seq, val_seq, test_seq


def get_data_generators(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    augment: bool = True,
    brightness_range: Optional[Tuple[float, float]] = None,
    seed: int = 42,
):
    """
    Creates Keras-compatible DataFrameImageSequence generators with training-only
    augmentation and deterministic [0, 1] pixel rescaling on validation and test splits.
    """
    _require_tensorflow()
    return create_dataframe_sequences(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        target_size=target_size,
        batch_size=batch_size,
        augment=augment,
        brightness_range=brightness_range,
        seed=seed,
    )


# =====================================================================
# 5. High-Performance tf.data Pipeline
# =====================================================================

def preprocess_image(
    image_path: "tf.Tensor",
    label: "tf.Tensor",
    num_classes: Optional[int] = None,
    img_size: int = 224
) -> Tuple["tf.Tensor", "tf.Tensor"]:
    """
    tf.data mapping function: loads one image with the shared preprocess_pil_image,
    so tf.data batches hold exactly the same pixels as training and inference.
    """
    tf = _require_tensorflow()

    def _load(path_bytes: bytes) -> np.ndarray:
        path = path_bytes.decode("utf-8") if isinstance(path_bytes, bytes) else str(path_bytes)
        return preprocess_pil_image(path, target_size=(img_size, img_size), add_batch_dim=False)

    image = tf.numpy_function(_load, [image_path], tf.float32)
    image.set_shape([img_size, img_size, 3])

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


def create_augmentation(rotation_degrees: float = 20.0, zoom: float = 0.15) -> "tf.keras.Sequential":
    """
    Keras augmentation layers for the tf.data notebooks, with the same ranges as the
    training Sequence (_augment_pil_image / configs/default_config.yaml): horizontal and
    vertical flips, rotation of +/- rotation_degrees, zoom-in of up to `zoom`.
    The layers are active only when training=True, so validation, test and inference
    images are never augmented.
    """
    tf = _require_tensorflow()
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(rotation_degrees / 360.0),  # factor is a fraction of 2*pi
        tf.keras.layers.RandomZoom(height_factor=(-zoom, 0.0)),    # negative = zoom in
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


def save_preprocessing_config(
    out_path: Union[str, Path] = "models/preprocessing_config.json",
    image_size: Tuple[int, int] = (224, 224),
    num_classes: int = 38,
    class_names_path: Union[str, Path] = "models/class_names.json",
    split_ratios: Optional[Dict[str, float]] = None,
    seed: int = 42,
) -> Path:
    """Saves shared preprocessing metadata alongside the trained model artifacts."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_size": [int(image_size[0]), int(image_size[1])],
        "num_channels": 3,
        "color_mode": "RGB",
        "interpolation": "bilinear",
        "rescale_factor": 1.0 / 255.0,
        "pixel_range": [0.0, 1.0],
        "transfer_model_preprocessing": "ImageNetPreprocessLayer (RGB [0,1] -> BGR [0,255] - [103.939, 116.779, 123.68])",
        "imagenet_bgr_means": [103.939, 116.779, 123.68],
        "num_classes": int(num_classes),
        "class_names_path": portable_path(class_names_path),
        "split_ratios": split_ratios or {"train": 0.70, "val": 0.15, "test": 0.15},
        "deduplication": "same_leaf_and_orientation_invariant_dHash_grouped_split",
        "random_seed": int(seed),
    }
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return dest
