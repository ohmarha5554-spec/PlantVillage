"""Train simple baselines and compare them with a saved Model A checkpoint."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def _image_path_column(dataframe: pd.DataFrame) -> str:
    for column in ("filepath", "image_path"):
        if column in dataframe.columns:
            return column
    raise ValueError("Split CSV must contain a 'filepath' or 'image_path' column.")


def _load_split(path: Path, split_name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{split_name} split not found: {path}. Train Model A first to create "
            "the shared data/processed split manifests."
        )

    dataframe = pd.read_csv(path)
    if "label" not in dataframe.columns:
        raise ValueError(f"{split_name} CSV must contain a 'label' column: {path}")
    if dataframe.empty:
        raise ValueError(f"{split_name} CSV contains no samples: {path}")
    _image_path_column(dataframe)
    return dataframe


def _pixel_features(
    dataframe: pd.DataFrame,
    path_column: str,
    pixel_size: int,
) -> np.ndarray:
    """Load RGB images as normalized, flattened, low-resolution pixel vectors."""
    features = np.empty(
        (len(dataframe), pixel_size * pixel_size * 3),
        dtype=np.float32,
    )
    for index, image_path in enumerate(dataframe[path_column]):
        with Image.open(image_path) as image:
            resized = image.convert("RGB").resize(
                (pixel_size, pixel_size),
                Image.Resampling.BILINEAR,
            )
            features[index] = np.asarray(resized, dtype=np.float32).reshape(-1) / 255.0
    return features


def _metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int],
) -> Dict[str, float]:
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


def run_baselines(
    train_csv: Path,
    val_csv: Path,
    output_csv: Path,
    pixel_size: int = 32,
    max_iter: int = 200,
    random_state: int = 42,
    model_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Fit majority and pixel-logistic baselines; optionally score Model A."""
    if pixel_size < 1:
        raise ValueError("pixel_size must be at least 1.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")

    train_df = _load_split(train_csv, "Training")
    val_df = _load_split(val_csv, "Validation")
    train_path_column = _image_path_column(train_df)
    val_path_column = _image_path_column(val_df)

    class_names = sorted(train_df["label"].astype(str).unique())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    train_labels = train_df["label"].astype(str).map(class_to_index)
    val_labels = val_df["label"].astype(str).map(class_to_index)
    if val_labels.isna().any():
        unseen = sorted(val_df.loc[val_labels.isna(), "label"].astype(str).unique())
        raise ValueError(f"Validation split contains labels missing from training: {unseen}")
    if len(class_names) < 2:
        raise ValueError("Logistic regression requires at least two training classes.")

    y_train = train_labels.to_numpy(dtype=np.int64)
    y_val = val_labels.to_numpy(dtype=np.int64)
    all_labels = list(range(len(class_names)))
    results: List[Dict[str, object]] = []

    majority_class = int(np.bincount(y_train).argmax())
    majority_predictions = np.full(y_val.shape, majority_class, dtype=np.int64)
    results.append({
        "model": "Majority baseline",
        **_metrics(y_val, majority_predictions, all_labels),
    })

    print(f"Loading {len(train_df)} training images at {pixel_size}x{pixel_size}...")
    x_train = _pixel_features(train_df, train_path_column, pixel_size)
    print(f"Loading {len(val_df)} validation images at {pixel_size}x{pixel_size}...")
    x_val = _pixel_features(val_df, val_path_column, pixel_size)

    logistic = LogisticRegression(
        solver="lbfgs",
        max_iter=max_iter,
        random_state=random_state,
    )
    logistic.fit(x_train, y_train)
    results.append({
        "model": f"Logistic regression ({pixel_size}x{pixel_size} pixels)",
        **_metrics(y_val, logistic.predict(x_val), all_labels),
    })

    if model_path is not None:
        results.append({
            "model": "Model A: Custom CNN",
            **_evaluate_model_a(model_path, val_df, val_path_column, class_names, y_val),
        })

    result_df = pd.DataFrame(results)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_csv, index=False)
    print(result_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved comparison to {output_csv}")
    return result_df


def _evaluate_model_a(
    model_path: Path,
    val_df: pd.DataFrame,
    val_path_column: str,
    class_names: List[str],
    y_val: np.ndarray,
) -> Dict[str, float]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model A checkpoint not found: {model_path}")

    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    model = tf.keras.models.load_model(model_path)
    output_classes = model.output_shape[-1]
    if output_classes != len(class_names):
        raise ValueError(
            f"Model A outputs {output_classes} classes, but the training split has "
            f"{len(class_names)} classes."
        )

    generator = ImageDataGenerator(rescale=1.0 / 255.0).flow_from_dataframe(
        dataframe=val_df,
        x_col=val_path_column,
        y_col="label",
        classes=class_names,
        target_size=tuple(model.input_shape[1:3]),
        batch_size=32,
        class_mode="categorical",
        shuffle=False,
    )
    probabilities = model.predict(generator, verbose=1)
    predictions = np.argmax(probabilities, axis=1)
    if len(predictions) != len(y_val):
        raise RuntimeError(
            f"Model A returned {len(predictions)} predictions for {len(y_val)} "
            "validation samples."
        )
    return _metrics(y_val, predictions, list(range(len(class_names))))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare majority and logistic-regression baselines with Model A."
    )
    parser.add_argument("--train-csv", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/processed/val.csv"))
    parser.add_argument(
        "--model",
        type=Path,
        help="Optional saved Model A (.keras) checkpoint to include in the comparison.",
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
        val_csv=args.val_csv,
        output_csv=args.output,
        pixel_size=args.pixel_size,
        max_iter=args.max_iter,
        random_state=args.random_state,
        model_path=args.model,
    )


if __name__ == "__main__":
    main()
