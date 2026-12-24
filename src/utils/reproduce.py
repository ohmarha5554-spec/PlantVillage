"""
One command that reproduces the final model's held-out test metrics from a fresh clone.

Owner: Omar Hany Adel (24100597), Role 1: Tech Lead.

    python -m src.utils.reproduce

Steps (each one is skipped when its output already exists):
  1. Download PlantVillage into data/raw/plantvillage from data.source in the config (the authors'
     GitHub repository, which the committed results were produced from; or TFDS, or a local zip).
  2. Download the released final model (models/plant_disease_model.keras) from
     ``output.final_model_url`` in configs/default_config.yaml.
  3. Rebuild the same leak-free 70/15/15 split (fixed seed from the config) and check it.
  4. Evaluate the final model and both baselines once on test.csv.
  5. Compare the new numbers with the committed reference
     (experiments/evaluation/test_metrics.json) and print MATCH / DIFF.

This does not retrain anything, so it fits inside the 10-minute pitch. Full retraining
of the final configuration over 3 seeds is ``python -m src.train --reproduce``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from src.utils.config import PROJECT_ROOT, load_experiment_config, resolve_raw_dir

REFERENCE_KEYS = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "macro_auc")


def ensure_dataset(raw_dir: Path, source: str = "github", zip_path: Optional[str] = None) -> None:
    """Downloads or extracts PlantVillage into raw_dir unless it already holds class folders."""
    if raw_dir.is_dir() and any(p.is_dir() for p in raw_dir.iterdir()):
        n = sum(1 for p in raw_dir.iterdir() if p.is_dir())
        print(f"[1/5] Dataset found in {raw_dir} ({n} class folders).")
        return
    from data.download_data import download_github, download_tfds, extract_local_zip

    print(f"[1/5] Dataset missing; fetching it with source={source} ...")
    if source == "zip":
        if not zip_path:
            raise ValueError("--zip-path is required with --data-source zip")
        extract_local_zip(Path(zip_path), raw_dir)
    elif source == "tfds":
        download_tfds(raw_dir)
    else:
        download_github(raw_dir)


def ensure_model(model_path: Path, url: Optional[str]) -> None:
    """Downloads the released final model to model_path unless it is already there."""
    if model_path.is_file():
        print(f"[2/5] Final model found: {model_path} ({model_path.stat().st_size / 1e6:.1f} MB).")
        return
    if not url:
        raise FileNotFoundError(
            f"{model_path} is missing and output.final_model_url is empty in configs/default_config.yaml. "
            "Upload the final model as a GitHub release asset and put its download URL there, "
            "or pass --model-url."
        )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(model_path.suffix + ".tmp")
    print(f"[2/5] Downloading final model from {url} ...")
    with requests.get(url, stream=True, timeout=180, allow_redirects=True) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(model_path)
    print(f"      saved {model_path} ({model_path.stat().st_size / 1e6:.1f} MB).")


def rebuild_split(config: Dict[str, Any]) -> Path:
    """Recreates the fixed-seed 70/15/15 split used in training and checks it for leakage."""
    from src.data import save_processed_splits, scan_and_catalog_dataset, split_dataset, verify_no_leakage

    data_cfg = config.get("data", {})
    splits = data_cfg.get("splits", {})
    raw_dir = resolve_raw_dir(data_cfg.get("raw_dir"))
    processed_dir = PROJECT_ROOT / data_cfg.get("processed_dir", "data/processed")
    skip_dups = bool(data_cfg.get("deduplication", {}).get("enable", True))

    df = scan_and_catalog_dataset(raw_dir, skip_corrupted=True, skip_exact_duplicates=skip_dups)
    train_df, val_df, test_df = split_dataset(
        df,
        train_ratio=float(splits.get("train", 0.70)),
        val_ratio=float(splits.get("val", 0.15)),
        test_ratio=float(splits.get("test", 0.15)),
        random_state=int(config.get("random_seed", 42)),
    )
    report = verify_no_leakage(train_df, val_df, test_df)
    if not report.get("is_leak_free", False):
        raise RuntimeError(f"Leakage check failed: {report}")
    save_processed_splits(train_df, val_df, test_df, processed_dir)
    print(f"[3/5] Split rebuilt: {len(train_df)} train / {len(val_df)} val / {len(test_df)} test, leak-free.")
    return processed_dir


def compare_with_reference(new: Dict[str, Any], reference_path: Path, tolerance: float = 1e-3) -> bool:
    """Prints new vs reference test metrics and returns True when every shared metric matches."""
    if not reference_path.is_file():
        print(f"[5/5] No reference at {reference_path}; nothing to compare (first run).")
        return True
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    all_match = True
    print(f"[5/5] Comparison with {reference_path}:")
    for key in REFERENCE_KEYS:
        if new.get(key) is None or reference.get(key) is None:
            continue
        ok = abs(float(new[key]) - float(reference[key])) <= tolerance
        all_match &= ok
        print(f"      {key:<16} new={float(new[key]):.4f}  reference={float(reference[key]):.4f}  {'MATCH' if ok else 'DIFF'}")
    return all_match


def main() -> None:
    """CLI entry point: fetch data and model, rebuild the split, evaluate once, compare."""
    parser = argparse.ArgumentParser(description="Reproduce the final model's held-out test metrics.")
    parser.add_argument("--config", default="configs/default_config.yaml", help="Config with data/output settings")
    parser.add_argument("--model", default=None, help="Final model path (default: output.final_model_path)")
    parser.add_argument("--model-url", default=None, help="Override output.final_model_url")
    parser.add_argument(
        "--data-source",
        choices=["github", "tfds", "zip"],
        default=None,
        help="Where to get the images (default: data.source in the config, the source the final model was trained on)",
    )
    parser.add_argument("--zip-path", default=None, help="Local PlantVillage zip when --data-source zip")
    parser.add_argument("--skip-baselines", action="store_true", help="Evaluate only the final model")
    parser.add_argument("--output-dir", default="experiments/evaluation_reproduced", help="Where to write the new metrics")
    args = parser.parse_args()

    start = time.time()
    config = load_experiment_config(PROJECT_ROOT / args.config)
    output_cfg = config.get("output", {})
    model_path = PROJECT_ROOT / (args.model or output_cfg.get("final_model_path", "models/plant_disease_model.keras"))
    raw_dir = resolve_raw_dir(config.get("data", {}).get("raw_dir"))

    data_source = args.data_source or str(config.get("data", {}).get("source", "github"))

    t0 = time.time()
    ensure_dataset(raw_dir, source=data_source, zip_path=args.zip_path)
    print(f"      step 1 elapsed: {time.time() - t0:.1f}s")

    t1 = time.time()
    ensure_model(model_path, args.model_url or output_cfg.get("final_model_url"))
    print(f"      step 2 elapsed: {time.time() - t1:.1f}s")

    t2 = time.time()
    processed_dir = rebuild_split(config)
    print(f"      step 3 elapsed: {time.time() - t2:.1f}s")

    from src.evaluate import evaluate_test_set

    t3 = time.time()
    print("[4/5] Evaluating on the held-out test set (used once, no tuning) ...")
    metrics = evaluate_test_set(
        model_path=str(model_path),
        test_csv=str(processed_dir / "test.csv"),
        train_csv=str(processed_dir / "train.csv"),
        class_names_path=str(PROJECT_ROOT / output_cfg.get("class_names_path", "models/class_names.json")),
        output_dir=str(PROJECT_ROOT / args.output_dir),
        include_baselines=not args.skip_baselines,
    )
    print(f"      step 4 elapsed: {time.time() - t3:.1f}s")
    reference = PROJECT_ROOT / output_cfg.get("eval_dir", "experiments/evaluation") / "test_metrics.json"
    ok = compare_with_reference(metrics, reference)
    print(f"Done in {(time.time() - start) / 60:.1f} min. Result: {'REPRODUCED' if ok else 'DIFFERS FROM REFERENCE'}")


if __name__ == "__main__":
    main()
