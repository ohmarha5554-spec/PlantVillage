"""
src/utils/export_web.py
Prepares the public Vercel demo in web/ from the final trained model.

    python -m src.utils.export_web
    python -m src.utils.export_web --model models/model_b_transfer.keras

Writes web/model/ (TFLite model with 8-bit weights, class names) and web/public/ (sample leaves, demo.json).
The compressed model is compared with the Keras model on random validation images before it is accepted.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data import preprocess_pil_image, resolve_path_column
from src.utils.config import PROJECT_ROOT, project_path
from src.utils.optimize import _convert_single_tflite, predict_tflite_dataframe

WEB_DIR = PROJECT_ROOT / "web"
MIN_AGREEMENT = 0.98


def compare_on_validation(model, tflite_path: Path, val_csv: Path, images: int) -> Dict[str, Any]:
    """Accuracy of both models, and how often they agree, on the same random validation images."""
    val = pd.read_csv(val_csv)
    val = val.sample(n=min(images, len(val)), random_state=42)
    names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    y_true = val["label"].map({name: i for i, name in enumerate(names)}).to_numpy()
    paths = list(val[resolve_path_column(val)])
    keras_pred = np.concatenate([
        model.predict_on_batch(np.stack([preprocess_pil_image(p, add_batch_dim=False) for p in paths[i:i + 32]]))
        for i in range(0, len(paths), 32)
    ]).argmax(axis=1)
    lite_pred = predict_tflite_dataframe(tflite_path, val)[0].argmax(axis=1)
    return {
        "images": len(val),
        "keras_accuracy": float(np.mean(keras_pred == y_true)),
        "tflite_accuracy": float(np.mean(lite_pred == y_true)),
        "agreement": float(np.mean(keras_pred == lite_pred)),
    }


def copy_samples(public_dir: Path) -> List[Dict[str, Any]]:
    """Copies the held-out sample leaves and failure cases of the local demo, with their true classes."""
    source, target = PROJECT_ROOT / "app" / "samples", public_dir / "samples"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    test = pd.read_csv(PROJECT_ROOT / "experiments" / "evaluation" / "misclassified_images.csv")
    truth = {Path(p).name: c for p, c in zip(test["demo_filepath"].fillna(""), test["true_class"]) if p}
    # export_demo_samples replaces characters such as parentheses in file names.
    by_file_name = {re.sub(r"[^A-Za-z0-9_,-]+", "_", name): name for name in names}
    samples = []
    for image in sorted(source.glob("*.*")) + sorted((source / "failures").glob("*.*")):
        failure = image.parent.name == "failures"
        true_class = truth.get(image.name) if failure else by_file_name.get(image.stem.rsplit("__", 1)[0])
        if true_class not in names:
            continue  # left over from an earlier evaluation
        shutil.copy2(image, target / image.name)
        samples.append({"file": f"samples/{image.name}", "true_class": true_class, "failure": failure})
    return samples


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Prepare web/ for the public Vercel demo.")
    parser.add_argument("--model", default="models/plant_disease_model.keras")
    parser.add_argument("--images", type=int, default=500, help="Validation images for the comparison")
    args = parser.parse_args()

    import tensorflow as tf

    import src.models  # noqa: F401 - registers ImageNetPreprocessLayer

    model = tf.keras.models.load_model(str(project_path(args.model)))
    tflite_path = _convert_single_tflite(model, WEB_DIR / "model" / "model.tflite", optimize=True)
    check = compare_on_validation(model, tflite_path, PROJECT_ROOT / "data" / "processed" / "val.csv", args.images)
    print(json.dumps(check, indent=2))
    if check["agreement"] < MIN_AGREEMENT:
        raise SystemExit(f"The compressed model agrees on only {check['agreement']:.1%} of the images.")

    shutil.copy2(PROJECT_ROOT / "models" / "class_names.json", WEB_DIR / "model" / "class_names.json")
    metrics = json.loads(
        (PROJECT_ROOT / "experiments" / "evaluation" / "test_metrics.json").read_text(encoding="utf-8")
    )
    demo = {
        "model": metrics["model"],
        "test": {k: metrics.get(k) for k in ("accuracy", "macro_f1", "macro_auc")},
        "test_images": int(len(pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test.csv", usecols=["label"]))),
        "compressed_check": check,
        "size_mb": round(tflite_path.stat().st_size / 2**20, 1),
        "classes": json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8")),
        "samples": copy_samples(WEB_DIR / "public"),
    }
    (WEB_DIR / "public" / "demo.json").write_text(json.dumps(demo, indent=1), encoding="utf-8")
    print(f"web/ is ready: {demo['size_mb']} MB model, {len(demo['samples'])} sample leaves")


if __name__ == "__main__":
    main()
