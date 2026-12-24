"""
src/utils/frozen_head.py
Tuning, ablations and the 3-seed run of Model B's classifier head on cached backbone features.

    python -m src.utils.frozen_head --all              # everything below, in order

    python -m src.utils.feature_cache                  # once: frozen ResNet-50 output per image
    python -m src.utils.frozen_head --study            # one factor at a time, validation only
    python -m src.utils.frozen_head --final            # best validation config, 3 seeds, full .keras model
    python -m src.utils.frozen_head --test             # held-out test metrics and error analysis

The head has the same layers as Model B (Dense, Dropout, softmax). After training, its weights are
copied into the complete Model B, so the saved file takes raw images like every other model.
Every run is appended to experiments/experiment_log.csv. --study and --final read only the training
and validation splits; --test scores the saved model once on the test split, after the choice is made.
An interrupted --study continues with the runs that are not in the log yet, and no run is logged twice.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

from src.train import append_experiment_log, get_optimizer, plot_and_save_curves, set_global_seeds
from src.utils.config import CURVES_DIR, EXPERIMENT_LOG_PATH, PROJECT_ROOT, load_experiment_config, project_path
from src.utils.feature_cache import build_feature_extractor, extract_split, load_split

CONFIG_PATH = PROJECT_ROOT / "configs" / "frozen_head_study.yaml"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "frozen_head"
SECTION = {
    "learning_rate": "training", "batch_size": "training", "optimizer": "training",
    "dense_units": "model", "dropout_rate": "model", "use_class_weights": "data",
}
SHORT = {
    "learning_rate": "LR", "batch_size": "BS", "optimizer": "OPT",
    "dense_units": "UNITS", "dropout_rate": "DROPOUT", "use_class_weights": "CLASSWEIGHTS",
}

Split = Tuple[np.ndarray, np.ndarray]


def build_head(feature_dim: int, num_classes: int, dense_units: int, dropout_rate: float):
    """The layers Model B places after global average pooling, with the same names."""
    import tensorflow as tf

    layers = tf.keras.layers
    inputs = tf.keras.Input(shape=(feature_dim,), name="pooled_features")
    x = layers.Dense(dense_units, activation="relu", name="classifier_dense")(inputs)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="model_b_head")


def with_factor(config: Dict[str, Any], factor: str, value: Any) -> Dict[str, Any]:
    """Copy of the reference config with exactly one factor changed."""
    changed = copy.deepcopy(config)
    changed[SECTION[factor]][factor] = value
    return changed


def finished_run(
    config: Dict[str, Any], seed: int, run_id: str, train_images: int, log_path: Path = EXPERIMENT_LOG_PATH
) -> Dict[str, Any] | None:
    """Logged result of this exact run (same ID, settings, seed and number of training images), or None."""
    wanted = {
        "learning_rate": float(config["training"]["learning_rate"]),
        "batch_size": int(config["training"]["batch_size"]),
        "optimizer": config["training"]["optimizer"],
        "dense_units": int(config["model"]["dense_units"]),
        "dropout_rate": float(config["model"]["dropout_rate"]),
        "class_weights": bool(config["data"]["use_class_weights"]),
        "random_seed": int(seed),
    }
    metrics = ("train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "training_time_sec")
    # Rows of a log that was locked by another program wait in the pending file.
    for path in (log_path, log_path.with_name(f"{log_path.stem}_pending.csv")):
        if not path.is_file():
            continue
        log = pd.read_csv(path, dtype=str, keep_default_na=False)
        for _, row in log[log["run_id"] == run_id].iterrows():
            same = all(
                row[k] == str(v) if isinstance(v, (str, bool)) else row[k] != "" and float(row[k]) == v
                for k, v in wanted.items()
            )
            if same and f"; {train_images} of " in row["notes"]:
                seed_value = wanted.pop("random_seed")
                return {"run_id": run_id, "seed": seed_value, **wanted, "epochs": int(row["epochs"]),
                        **{k: float(row[k]) for k in metrics}, "train_images": train_images}
    return None


def train_head(
    config: Dict[str, Any], seed: int, run_id: str, author: str, train: Split, val: Split, train_total: int
) -> Dict[str, Any]:
    """Trains one head, logs the run, saves its curves and per-class recall, and returns the result."""
    import tensorflow as tf

    x_train, y_train = train
    x_val, y_val = val
    model_cfg, train_cfg, data_cfg = config["model"], config["training"], config["data"]
    num_classes = int(data_cfg["num_classes"])
    one_hot = lambda y: tf.keras.utils.to_categorical(y, num_classes)  # noqa: E731

    set_global_seeds(seed)
    head = build_head(x_train.shape[1], num_classes, int(model_cfg["dense_units"]), float(model_cfg["dropout_rate"]))
    head.compile(
        optimizer=get_optimizer(
            train_cfg["optimizer"], float(train_cfg["learning_rate"]), float(train_cfg.get("momentum", 0.9))
        ),
        loss=train_cfg["loss"],
        metrics=["accuracy"],
    )
    class_weight = None
    if data_cfg["use_class_weights"]:
        classes = np.arange(num_classes)
        class_weight = dict(enumerate(compute_class_weight("balanced", classes=classes, y=y_train)))

    start = time.perf_counter()
    history = head.fit(
        x_train, one_hot(y_train),
        validation_data=(x_val, one_hot(y_val)),
        epochs=int(train_cfg["epochs"]),
        batch_size=int(train_cfg["batch_size"]),
        class_weight=class_weight,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(train_cfg["early_stopping"]["patience"]),
            restore_best_weights=True,
        )],
        verbose=0,
    ).history
    seconds = time.perf_counter() - start

    pred = head.predict(x_val, batch_size=1024, verbose=0).argmax(axis=1)
    best = int(np.argmin(history["val_loss"]))
    result = {
        "run_id": run_id,
        "seed": seed,
        "learning_rate": float(train_cfg["learning_rate"]),
        "batch_size": int(train_cfg["batch_size"]),
        "optimizer": train_cfg["optimizer"],
        "dense_units": int(model_cfg["dense_units"]),
        "dropout_rate": float(model_cfg["dropout_rate"]),
        "class_weights": bool(data_cfg["use_class_weights"]),
        "epochs": len(history["loss"]),
        "best_epoch": best + 1,
        "train_loss": history["loss"][best],
        "train_acc": history["accuracy"][best],
        "val_loss": history["val_loss"][best],
        "val_acc": float(np.mean(pred == y_val)),
        "val_macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "val_macro_recall": float(recall_score(y_val, pred, average="macro", zero_division=0)),
        "train_images": len(y_train),
        "training_time_sec": round(seconds, 2),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(RESULTS_DIR / f"{run_id}_epochs.csv", index=False)
    plot_and_save_curves(history, RESULTS_DIR / "curves", run_id)

    print(f"{run_id}: val macro-F1 {result['val_macro_f1']:.4f}, val acc {result['val_acc']:.4f}, "
          f"val loss {result['val_loss']:.4f}, {seconds:.0f}s", flush=True)
    result = {**result, "head": head, "val_pred": pred}
    logged = finished_run(config, seed, run_id, len(y_train))
    if logged:
        print(f"{run_id} is already in the log with val macro-F1 {logged['val_macro_f1']:.4f}; not logged again.")
        return result

    backbone_params = 23_587_712  # ResNet-50 without top, counted by hand in report/param_count.md
    append_experiment_log({
        **{k: result[k] for k in ("run_id", "learning_rate", "batch_size", "optimizer", "dense_units",
                                  "dropout_rate", "class_weights", "epochs", "training_time_sec")},
        "date": date.today().isoformat(),
        "author": author,
        "model": "Model_B_ResNet50_Frozen",
        "augmentation": False,
        "random_seed": seed,
        "parameters": backbone_params + head.count_params(),
        **{k: round(result[k], 4) for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1")},
        "notes": f"Head on cached frozen features; {len(y_train)} of {train_total} training images; "
                 "time excludes feature extraction",
    })
    return result


def _load_data(config: Dict[str, Any]) -> Tuple[Split, Split, int]:
    """Cached train and validation features plus the size of the whole training split."""
    processed = project_path(config["data"].get("processed_dir", "data/processed"))
    train = load_split(processed / "train.csv", "train")
    val = load_split(processed / "val.csv", "val")
    total = len(pd.read_csv(processed / "train.csv", usecols=["label"]))
    print(f"Training on {len(train[1])} of {total} images; validating on {len(val[1])}.")
    return train, val, total


def _save_recall_comparison(with_cw: np.ndarray, without_cw: np.ndarray, y_val: np.ndarray, train_y: np.ndarray) -> None:
    """Per-class validation recall with and without class weights, rarest class first (spec 3.2)."""
    from src.utils.experiments import _plot_class_weight_recall

    names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    labels = np.arange(len(names))
    recall = lambda pred: recall_score(y_val, pred, labels=labels, average=None, zero_division=0)  # noqa: E731
    table = pd.DataFrame({
        "class_name": names,
        "train_images": np.bincount(train_y, minlength=len(names)),
        "support": np.bincount(y_val, minlength=len(names)),
        "recall_with_cw": recall(with_cw).round(4),
        "recall_no_cw": recall(without_cw).round(4),
    })
    table["recall_delta"] = (table["recall_with_cw"] - table["recall_no_cw"]).round(4)
    table = table.sort_values("train_images").reset_index(drop=True)
    table.to_csv(PROJECT_ROOT / "experiments" / "class_weights_per_class_recall_comparison.csv", index=False)
    _plot_class_weight_recall(table, CURVES_DIR / "class_weights_per_class_recall.png")


def run_study(config: Dict[str, Any], author: str) -> pd.DataFrame:
    """Reference run plus one run per value in config['study'], each changing a single factor."""
    train, val, total = _load_data(config)
    seed = int(config["random_seed"])
    # The reference is always trained: its validation predictions are needed for the recall comparison.
    reference = train_head(config, seed, "FH_REF", author, train, val, total)
    rows: List[Dict[str, Any]] = [{"factor": "reference", **reference}]
    for factor, values in config["study"].items():
        for value in values:
            run_id = f"FH_{SHORT[factor]}_{str(value).upper()}"
            changed = with_factor(config, factor, value)
            res = None if factor == "use_class_weights" else finished_run(changed, seed, run_id, len(train[1]))
            if res:
                print(f"{run_id}: finished earlier, val macro-F1 {res['val_macro_f1']:.4f}", flush=True)
            else:
                res = train_head(changed, seed, run_id, author, train, val, total)
            rows.append({"factor": factor, **res})
            if factor == "use_class_weights":
                _save_recall_comparison(reference["val_pred"], res["val_pred"], val[1], train[1])
    table = pd.DataFrame(rows).drop(columns=["head", "val_pred"])
    table.to_csv(RESULTS_DIR / "study_results.csv", index=False)
    return table


def select_config(config: Dict[str, Any], table: pd.DataFrame) -> Dict[str, Any]:
    """Configuration of the study run with the highest validation macro-F1."""
    best = table.loc[table["val_macro_f1"].idxmax()]
    if best["factor"] == "reference":
        return copy.deepcopy(config)
    column = "class_weights" if best["factor"] == "use_class_weights" else best["factor"]
    value = best[column]
    return with_factor(config, best["factor"], value.item() if hasattr(value, "item") else value)


def export_full_model(head, config: Dict[str, Any], out_path: Path):
    """Copies the trained head into the complete Model B and saves it as a raw-image classifier."""
    from src.models import build_transfer_model

    model = build_transfer_model(
        base_name=config["model"]["architecture"],
        num_classes=int(config["data"]["num_classes"]),
        freeze_base=True,
        dropout_rate=float(config["model"]["dropout_rate"]),
        dense_units=int(config["model"]["dense_units"]),
        model_name="model_b",
    )
    for name in ("classifier_dense", "predictions"):
        model.get_layer(name).set_weights(head.get_layer(name).get_weights())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    return model


def run_final(config: Dict[str, Any], author: str, as_final: bool = False) -> Dict[str, Any]:
    """Trains the best validation configuration over all seeds and saves the best seed as a full model."""
    train, val, total = _load_data(config)
    study_csv = RESULTS_DIR / "study_results.csv"
    if study_csv.is_file():
        chosen = select_config(config, pd.read_csv(study_csv))
    else:
        print("No study results yet: training the reference configuration.")
        chosen = config
    runs = [
        train_head(chosen, int(seed), f"FH_FINAL_seed{seed}", author, train, val, total)
        for seed in chosen["seeds"]
    ]
    best = max(runs, key=lambda r: r["val_macro_f1"])
    out_path = project_path(chosen["output"]["final_model_path"])
    export_full_model(best["head"], chosen, out_path)
    if as_final:
        final_path = PROJECT_ROOT / "models" / "plant_disease_model.keras"
        shutil.copy2(out_path, final_path)
        print(f"Copied to {final_path}")

    summary: Dict[str, Any] = {
        "model": "Model B: frozen ResNet-50, head trained on cached features",
        "selected_on": "validation macro-F1" if study_csv.is_file() else "reference configuration (no study yet)",
        "best_seed": best["seed"],
        "train_images": len(train[1]),
        "train_images_total": total,
        "runs": [{k: v for k, v in r.items() if k not in ("head", "val_pred")} for r in runs],
    }
    for metric in ("val_acc", "val_macro_f1", "val_loss"):
        values = [r[metric] for r in runs]
        summary[f"{metric}_mean"] = float(np.mean(values))
        summary[f"{metric}_std"] = float(np.std(values, ddof=1))
    (RESULTS_DIR / "final_three_seeds.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"3 seeds: val macro-F1 {summary['val_macro_f1_mean']:.4f} ± {summary['val_macro_f1_std']:.4f}; "
          f"saved {out_path}")
    return summary


def run_test(config: Dict[str, Any], out_dir: Path, timing_images: int = 30) -> Dict[str, Any]:
    """
    Full test-set report of the saved Model B and both baselines, with Model B scored from cached features (src.evaluate gives the same numbers
    from raw images, but repeats the backbone pass). The two routes are first compared on real images.
    """
    import tensorflow as tf

    from src.data import preprocess_pil_image, resolve_path_column
    from src.evaluate import _slugify, evaluate_model_predictions, export_demo_samples
    from src.utils.baselines import fit_and_predict_baselines
    import src.models  # noqa: F401 - registers ImageNetPreprocessLayer

    model_path = project_path(config["output"]["final_model_path"])
    model = tf.keras.models.load_model(str(model_path))
    dense, predictions = model.get_layer("classifier_dense"), model.get_layer("predictions")
    test_csv = project_path(config["data"].get("processed_dir", "data/processed")) / "test.csv"
    features, y_true = load_split(test_csv, "test")
    probs = np.concatenate([
        np.asarray(predictions(dense(features[i:i + 1024]))) for i in range(0, len(features), 1024)
    ])

    test_df = pd.read_csv(test_csv)
    path_col = resolve_path_column(test_df)
    times: List[float] = []
    for i, idx in enumerate(np.random.default_rng(42).choice(len(test_df), timing_images + 1, replace=False)):
        image = preprocess_pil_image(test_df.iloc[idx][path_col])
        start = time.perf_counter()
        direct = model.predict(image, verbose=0)[0]
        if i:  # the first call also builds the graph
            times.append((time.perf_counter() - start) * 1000.0)
        if np.abs(direct - probs[idx]).max() > 1e-3:
            raise RuntimeError(f"Cached features disagree with the full model on test image {idx}")
    print(f"Cached route equals the full model on {timing_images + 1} raw images.")
    names = json.loads((PROJECT_ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    payload = evaluate_model_predictions(
        y_true=y_true, y_pred_probs=probs, eval_df=test_df, class_names=names, out_dir=out_dir,
        model_label="Model B: frozen ResNet-50", avg_infer_ms=float(np.mean(times)),
        model_size_mb=model_path.stat().st_size / (1024 * 1024),
    )
    rows = [payload]
    y_base, baselines, _ = fit_and_predict_baselines(
        train_df=pd.read_csv(test_csv.with_name("train.csv")), eval_df=test_df, class_names=names
    )
    for label, base_probs in baselines.items():
        rows.append(evaluate_model_predictions(
            y_true=y_base, y_pred_probs=base_probs, eval_df=test_df, class_names=names,
            out_dir=out_dir / _slugify(label), model_label=label,
        ))
    pd.DataFrame(rows).drop(columns="error_analysis").to_csv(out_dir / "test_model_comparison.csv", index=False)
    export_demo_samples(test_csv=test_csv, eval_dir=out_dir, samples_dir=PROJECT_ROOT / "app" / "samples")
    return payload


def main() -> None:
    """CLI entry point for the head study and the final 3-seed run."""
    parser = argparse.ArgumentParser(description="Head studies on cached frozen ResNet-50 features.")
    parser.add_argument("--all", action="store_true", help="Feature cache, study, final 3 seeds and test, in order")
    parser.add_argument("--study", action="store_true", help="Run the one-factor-at-a-time study")
    parser.add_argument("--final", action="store_true", help="Train the best config over 3 seeds and save the model")
    parser.add_argument("--as-final", action="store_true",
                        help="With --final: also copy the model to models/plant_disease_model.keras")
    parser.add_argument("--test", action="store_true", help="Evaluate the saved model on the held-out test split")
    parser.add_argument("--author", default="Omar Hany Adel", help="Author written to the experiment log")
    args = parser.parse_args()
    if args.all:
        extractor = build_feature_extractor()
        for split in ("val", "test", "train"):
            extract_split(PROJECT_ROOT / "data" / "processed" / f"{split}.csv", split, extractor=extractor)
        args.study = args.final = args.as_final = args.test = True
    if not (args.study or args.final or args.test):
        parser.error("choose --all, --study, --final and/or --test")
    config = load_experiment_config(CONFIG_PATH)
    if args.study:
        run_study(config, args.author)
    if args.final:
        run_final(config, args.author, as_final=args.as_final)
    if args.test:
        run_test(config, PROJECT_ROOT / "experiments" / "evaluation")


if __name__ == "__main__":
    main()
