"""
src/baselines.py
Owner: Khaled Mohamed Ahmed (24100541) — Role 3: Baseline & Analysis Engineer
Work Package: Trivial (Majority-class) and simple learned (Logistic Regression)
baselines, plus comparative validation/test benchmarking against Model A & neural checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.data import preprocess_pil_image, resolve_path_column
from src.models import MajorityClassBaseline, build_logistic_regression_baseline


def _load_split(path: Path, split_name: str) -> pd.DataFrame:
    """Loads and validates a train/val/test split CSV."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{split_name} split not found: {path}. Run training or EDA first to create "
            "the shared data/processed split manifests."
        )

    dataframe = pd.read_csv(path)
    if "label" not in dataframe.columns:
        raise ValueError(f"{split_name} CSV must contain a 'label' column: {path}")
    if dataframe.empty:
        raise ValueError(f"{split_name} CSV contains no samples: {path}")
    resolve_path_column(dataframe)
    return dataframe


def _pixel_features(
    dataframe: pd.DataFrame,
    path_column: str,
    pixel_size: int,
) -> np.ndarray:
    """Loads RGB images using the shared preprocessor as flattened low-resolution vectors."""
    features = np.empty(
        (len(dataframe), pixel_size * pixel_size * 3),
        dtype=np.float32,
    )
    for index, image_path in enumerate(dataframe[path_column]):
        arr = preprocess_pil_image(
            image_path,
            target_size=(pixel_size, pixel_size),
            add_batch_dim=False,
        )
        features[index] = arr.reshape(-1)
    return features


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int],
) -> Dict[str, float]:
    """Computes accuracy, macro-precision, macro-recall, and macro-F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
    }


def _evaluate_keras_model(
    model_path: Path,
    eval_df: pd.DataFrame,
    eval_path_column: str,
    class_names: List[str],
    y_true: np.ndarray,
) -> Dict[str, float]:
    """Evaluates a saved .keras neural model on the same split as the baselines."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    model = tf.keras.models.load_model(model_path)
    output_classes = model.output_shape[-1]
    if output_classes != len(class_names):
        raise ValueError(
            f"Model outputs {output_classes} classes, but the training split has "
            f"{len(class_names)} classes."
        )

    target_size = tuple(model.input_shape[1:3])
    generator = ImageDataGenerator(rescale=1.0 / 255.0).flow_from_dataframe(
        dataframe=eval_df,
        x_col=eval_path_column,
        y_col="label",
        classes=class_names,
        target_size=target_size,
        batch_size=32,
        class_mode="categorical",
        shuffle=False,
    )
    probabilities = model.predict(generator, verbose=1)
    predictions = np.argmax(probabilities, axis=1)
    if len(predictions) != len(y_true):
        raise RuntimeError(
            f"Model returned {len(predictions)} predictions for {len(y_true)} samples."
        )
    return compute_classification_metrics(y_true, predictions, list(range(len(class_names))))


def run_baselines(
    train_csv: Path,
    eval_csv: Path,
    output_csv: Path,
    pixel_size: int = 32,
    max_iter: int = 200,
    random_state: int = 42,
    model_path: Optional[Path] = None,
    split_label: str = "Validation",
) -> pd.DataFrame:
    """Fits majority and pixel-logistic baselines on train_csv and evaluates on eval_csv."""
    if pixel_size < 1:
        raise ValueError("pixel_size must be at least 1.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    train_df = _load_split(train_csv, "Training")
    eval_df = _load_split(eval_csv, split_label)
    train_path_column = resolve_path_column(train_df)
    eval_path_column = resolve_path_column(eval_df)

    class_names = sorted(train_df["label"].astype(str).unique())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    train_labels = train_df["label"].astype(str).map(class_to_index)
    eval_labels = eval_df["label"].astype(str).map(class_to_index)
    if eval_labels.isna().any():
        unseen = sorted(eval_df.loc[eval_labels.isna(), "label"].astype(str).unique())
        raise ValueError(f"{split_label} split contains labels missing from training: {unseen}")
    if len(class_names) < 2:
        raise ValueError("Logistic regression requires at least two training classes.")

    y_train = train_labels.to_numpy(dtype=np.int64)
    y_eval = eval_labels.to_numpy(dtype=np.int64)
    all_labels = list(range(len(class_names)))
    results: List[Dict[str, object]] = []

    majority = MajorityClassBaseline(num_classes=len(class_names)).fit(y_train)
    majority_predictions = majority.predict(y_eval)
    results.append({
        "model": "Majority baseline (Trivial)",
        "split": split_label.lower(),
        **compute_classification_metrics(y_eval, majority_predictions, all_labels),
    })

    print(f"Loading {len(train_df)} training images at {pixel_size}x{pixel_size}...")
    x_train = _pixel_features(train_df, train_path_column, pixel_size)
    print(f"Loading {len(eval_df)} {split_label.lower()} images at {pixel_size}x{pixel_size}...")
    x_eval = _pixel_features(eval_df, eval_path_column, pixel_size)

    logistic = build_logistic_regression_baseline(max_iter=max_iter, random_state=random_state)
    logistic.fit(x_train, y_train)
    results.append({
        "model": f"Logistic regression ({pixel_size}x{pixel_size} pixels)",
        "split": split_label.lower(),
        **compute_classification_metrics(y_eval, logistic.predict(x_eval), all_labels),
    })

    if model_path is not None:
        results.append({
            "model": f"Neural checkpoint ({model_path.name})",
            "split": split_label.lower(),
            **_evaluate_keras_model(model_path, eval_df, eval_path_column, class_names, y_eval),
        })

    result_df = pd.DataFrame(results)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    print(result_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved baseline comparison to {output_csv}")
    return result_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare majority and logistic-regression baselines with a saved neural model."
    )
    parser.add_argument("--train-csv", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/processed/val.csv"),
                        help="Evaluation split CSV (validation by default, or test.csv at final evaluation).")
    parser.add_argument(
        "--split-label",
        type=str,
        default="Validation",
        help="Display label for the evaluation split (e.g. Validation or Test).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Optional saved neural model (.keras) checkpoint to include in the comparison.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/baseline_comparison.csv"),
    )
    parser.add_argument(
        "--pixel-size",
        type=int,
        default=32,
        help="Width and height used to downsample images for logistic regression.",
    )
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    run_baselines(
        train_csv=args.train_csv,
        eval_csv=args.val_csv,
        output_csv=args.output,
        pixel_size=args.pixel_size,
        max_iter=args.max_iter,
        random_state=args.random_state,
        model_path=args.model,
        split_label=args.split_label,
    )


if __name__ == "__main__":
    main()
