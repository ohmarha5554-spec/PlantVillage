"""
src/utils/feature_cache.py
Pooled features of the frozen ImageNet backbone, computed once per image.

In Model B the backbone is frozen and runs in inference mode, so without augmentation its
2,048-value output for an image never changes. Computing it once lets every experiment on the
classifier head use the full training split in seconds on a CPU. Images go through the same
preprocess_pil_image as training and inference, and through the same layers as Model B.

    python -m src.utils.feature_cache --splits val train test

Extraction saves its progress after every block, so an interrupted run continues.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.data import preprocess_pil_image, resolve_label_id_column, resolve_path_column
from src.utils.config import HOME_RAW_DIR, PROJECT_ROOT, resolve_raw_dir

BLOCK_SIZE = 512
BATCH_SIZE = 32


def cache_dir() -> Path:
    """
    Folder of the cached features, next to the raw dataset (never inside git). A cache that already
    exists next to the home copy is kept when a second copy of the dataset appears elsewhere:
    entries are checked by image list, not by location.
    """
    beside_dataset = resolve_raw_dir().parent / "_features"
    beside_home_copy = HOME_RAW_DIR.parent / "_features"
    if not beside_dataset.is_dir() and beside_home_copy.is_dir():
        return beside_home_copy
    return beside_dataset


def _fingerprint(paths: List[str], backbone: str) -> str:
    """Identifies a split by its ordered image list, so a changed split is recomputed."""
    names = "\n".join(f"{Path(p).parent.name}/{Path(p).name}" for p in paths)
    return hashlib.sha256(f"{backbone}\n{names}".encode("utf-8")).hexdigest()


def _processing_order(split: str, n: int) -> np.ndarray:
    """Training images in a fixed random order, so an unfinished cache is a random sample of the split."""
    return np.random.default_rng(42).permutation(n) if split == "train" else np.arange(n)


def build_feature_extractor(backbone: str = "resnet50"):
    """Model B cut after global average pooling: raw [0, 1] image in, pooled feature vector out."""
    import tensorflow as tf

    from src.models import build_transfer_model

    model = build_transfer_model(base_name=backbone, freeze_base=True)
    return tf.keras.Model(model.input, model.get_layer("global_average_pooling").output)


def extract_split(split_csv: Path, split: str, backbone: str = "resnet50", extractor=None) -> Path:
    """Computes (or resumes) the features of one split CSV and returns the .npy path."""
    paths = pd.read_csv(split_csv).pipe(lambda d: d[resolve_path_column(d)]).astype(str).tolist()
    out_dir = cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = out_dir / f"{backbone}_{split}.npy"
    meta_path = out_dir / f"{backbone}_{split}.json"
    fingerprint = _fingerprint(paths, backbone)

    done = 0
    if npy_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["fingerprint"] == fingerprint:
            done = int(meta["done"])
    if done == len(paths):
        print(f"{split}: {done} features already cached.", flush=True)
        return npy_path

    extractor = extractor or build_feature_extractor(backbone)
    shape = (len(paths), int(extractor.output_shape[-1]))
    store = np.lib.format.open_memmap(
        npy_path, mode="r+" if done else "w+", dtype=np.float32, shape=None if done else shape
    )
    order = _processing_order(split, len(paths))
    start, first = time.time(), done
    with ThreadPoolExecutor(max_workers=4) as pool:
        load = lambda block: np.stack(  # noqa: E731
            [preprocess_pil_image(p, add_batch_dim=False) for p in block]
        )
        for begin in range(done, len(paths), BLOCK_SIZE):
            rows = order[begin:begin + BLOCK_SIZE]
            block = [paths[i] for i in rows]
            batches = [block[i:i + BATCH_SIZE] for i in range(0, len(block), BATCH_SIZE)]
            store[rows] = np.concatenate(
                [extractor.predict_on_batch(x) for x in pool.map(load, batches)]
            )
            store.flush()
            done = begin + len(block)
            meta_path.write_text(json.dumps({"fingerprint": fingerprint, "done": done}), encoding="utf-8")
            rate = (done - first) / max(time.time() - start, 1e-6)
            print(f"{split}: {done}/{len(paths)} ({rate:.0f} images/s)", flush=True)
    return npy_path


def load_split(
    split_csv: Path, split: str, backbone: str = "resnet50", allow_partial: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (features, integer labels) of a split; fails when its cache is missing or stale.
    With allow_partial=True an unfinished cache returns the images computed so far.
    """
    df = pd.read_csv(split_csv)
    paths = df[resolve_path_column(df)].astype(str).tolist()
    meta_path = cache_dir() / f"{backbone}_{split}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    done = int(meta.get("done", 0)) if meta.get("fingerprint") == _fingerprint(paths, backbone) else 0
    if done == 0 or (done < len(paths) and not allow_partial):
        raise FileNotFoundError(
            f"Features of '{split}' are missing or belong to another split. "
            f"Run: python -m src.utils.feature_cache --splits {split}"
        )
    rows = np.sort(_processing_order(split, len(paths))[:done])
    features = np.load(cache_dir() / f"{backbone}_{split}.npy", mmap_mode="r")[rows]
    return features, df[resolve_label_id_column(df)].to_numpy(dtype=np.int64)[rows]


def main() -> None:
    """CLI entry point: caches the features of the requested splits."""
    parser = argparse.ArgumentParser(description="Cache frozen-backbone features.")
    parser.add_argument("--splits", nargs="+", default=["val", "test", "train"], choices=["train", "val", "test"])
    parser.add_argument("--backbone", default="resnet50", choices=["resnet50", "vgg16"])
    args = parser.parse_args()
    extractor = build_feature_extractor(args.backbone)
    for split in args.splits:
        extract_split(PROJECT_ROOT / "data" / "processed" / f"{split}.csv", split, args.backbone, extractor)


if __name__ == "__main__":
    main()
