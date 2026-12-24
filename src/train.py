"""
src/train.py
Owner: Omar Hany Adel (24100597) — Role 1: Tech Lead
Work Package: Training entry point, config integration, callbacks, multi-seed final
model training (mean +/- std), and unified results logging.
Uses: src.data (Adham Mohamed Waheed), src.models & GradientTape (Nouran Reda Moustafa),
and logs to experiments/experiment_log.csv (Shahd Emad Eldeen Mossad).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import shutil
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, recall_score

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.utils.config import EXPERIMENT_LOG_PATH, load_experiment_config, project_path, resolve_raw_dir
from src.data import (
    calculate_class_weights,
    get_data_generators,
    save_preprocessing_config,
    save_processed_splits,
    scan_and_catalog_dataset,
    split_dataset,
    subsample_split,
    verify_no_leakage,
)
from src.models import (
    build_custom_cnn,
    build_mlp_baseline,
    build_transfer_model,
    compute_hand_parameter_counts,
    demonstrate_gradient_tape_training,
    manual_train_step,
)


EXPERIMENT_LOG_COLUMNS = [
    "run_id",
    "date",
    "author",
    "model",
    "learning_rate",
    "batch_size",
    "optimizer",
    "dense_units",
    "dropout_rate",
    "augmentation",
    "class_weights",
    "epochs",
    "random_seed",
    "training_time_sec",
    "parameters",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "val_macro_f1",
    "notes",
]


def manual_gradient_tape_step(model, optimizer, loss_fn, x_batch, y_batch) -> float:
    """Executes one manual tf.GradientTape training step and returns the batch loss."""
    return float(manual_train_step(model, x_batch, y_batch, optimizer, loss_fn))


def _append_log_rows(rows: List[Dict[str, Any]], log_path: Path) -> None:
    """Appends rows to a CSV with the experiment-log columns, writing the header for a new file."""
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_LOG_COLUMNS)
        if log_path.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(rows)


def append_experiment_log(row: Dict[str, Any], log_path: Path = EXPERIMENT_LOG_PATH) -> None:
    """
    Appends one run to the unified experiment CSV table.

    Excel locks an open CSV on Windows. A finished run must not be lost for that, so the row then
    goes to <name>_pending.csv, and the next successful append moves the pending rows into the log.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pending_path = log_path.with_name(f"{log_path.stem}_pending.csv")
    sanitized = {col: row.get(col, "") for col in EXPERIMENT_LOG_COLUMNS}
    pending: List[Dict[str, Any]] = []
    if pending_path.is_file():
        with open(pending_path, newline="", encoding="utf-8") as f:
            pending = list(csv.DictReader(f))
    try:
        _append_log_rows([*pending, sanitized], log_path)
    except PermissionError:
        _append_log_rows([sanitized], pending_path)
        print(f"{log_path.name} is open in another program; saved '{sanitized['run_id']}' to {pending_path}")
        return
    pending_path.unlink(missing_ok=True)
    print(f"Logged experiment '{sanitized['run_id']}' to {log_path}")


def plot_and_save_curves(history: Dict[str, list], output_dir: Path, exp_name: str) -> Path:
    """Plots and saves training/validation loss and accuracy learning curves."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.get("loss", []), label="Train Loss", color="#1f77b4", lw=2)
    if "val_loss" in history:
        axes[0].plot(history.get("val_loss", []), label="Val Loss", color="#ff7f0e", lw=2)
    axes[0].set_title(f"{exp_name} - Loss Curve", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend()

    axes[1].plot(history.get("accuracy", []), label="Train Accuracy", color="#2ca02c", lw=2)
    if "val_accuracy" in history:
        axes[1].plot(history.get("val_accuracy", []), label="Val Accuracy", color="#d62728", lw=2)
    axes[1].set_title(f"{exp_name} - Accuracy Curve", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    curve_path = output_dir / f"{exp_name}_learning_curves.png"
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"Saved learning curves to {curve_path}")
    return curve_path


def get_optimizer(name: str, lr: float, momentum: float = 0.9):
    """Creates a Keras optimizer from config name."""
    import tensorflow as tf

    normalized = name.lower()
    if normalized == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    if normalized in ("sgd", "sgd_momentum"):
        return tf.keras.optimizers.SGD(
            learning_rate=lr,
            momentum=momentum if normalized == "sgd_momentum" else 0.0,
        )
    raise ValueError(f"Unknown optimizer: {name}. Choose from adam, sgd, sgd_momentum.")


def set_global_seeds(seed: int) -> None:
    """Pins Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def build_model_from_config(config: Dict[str, Any], img_size: tuple, num_classes: int):
    """Constructs Baseline MLP, Model A, B, or C according to the experiment configuration."""
    model_cfg = config.get("model", {})
    arch = model_cfg.get("architecture", "custom_cnn").lower()
    dropout = float(model_cfg.get("dropout_rate", 0.5))
    dense_units = int(model_cfg.get("dense_units", 512))
    input_shape = (int(img_size[0]), int(img_size[1]), 3)

    if arch == "baseline_mlp":
        return build_mlp_baseline(
            input_shape=input_shape,
            num_classes=num_classes,
            hidden_units=dense_units,
            dropout_rate=dropout,
        )
    if arch == "custom_cnn":
        return build_custom_cnn(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=dropout,
            dense_units=dense_units,
            filters=tuple(model_cfg.get("filters", [32, 64, 128, 256])),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            activation=str(model_cfg.get("activation", "relu")),
            use_batch_norm=bool(model_cfg.get("use_batch_norm", True)),
            l2_reg=float(model_cfg.get("l2_reg", 0.0)),
            kernel_initializer=str(model_cfg.get("kernel_initializer", "he_normal")),
        )
    if arch in ("resnet50", "vgg16"):
        freeze = bool(model_cfg.get("freeze_base", True))
        unfreeze_n = int(model_cfg.get("unfreeze_last_n_layers", 0))
        resolved_name = None
        if arch == "resnet50":
            resolved_name = "model_b" if freeze else "model_c"
        return build_transfer_model(
            base_name=arch,
            input_shape=input_shape,
            num_classes=num_classes,
            freeze_base=freeze,
            unfreeze_last_n_layers=unfreeze_n,
            dropout_rate=dropout,
            dense_units=dense_units,
            model_name=resolved_name,
        )
    raise ValueError(f"Unknown architecture: {arch}")


def train_single_run(
    config: Dict[str, Any],
    seed: int = 42,
    author: str = "Omar Hany Adel",
    run_id: Optional[str] = None,
    notes: str = "",
    final_model_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Executes one complete training run with leakage check, logging, and curve saving."""
    import tensorflow as tf

    # tf.keras attribute access works with Keras 3 (TF >= 2.16); the
    # `from tensorflow.keras.callbacks import ...` module path does not.
    CSVLogger = tf.keras.callbacks.CSVLogger
    EarlyStopping = tf.keras.callbacks.EarlyStopping
    ModelCheckpoint = tf.keras.callbacks.ModelCheckpoint
    ReduceLROnPlateau = tf.keras.callbacks.ReduceLROnPlateau

    set_global_seeds(seed)

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    output_cfg = config.get("output", {})

    raw_dir = resolve_raw_dir(data_cfg.get("raw_dir"))
    processed_dir = project_path(data_cfg.get("processed_dir", "data/processed"))
    dedup_cfg = data_cfg.get("deduplication", {})
    skip_exact_dups = bool(dedup_cfg.get("enable", True))
    print(f"\n--- Starting Training [Seed {seed}] ---")

    df = scan_and_catalog_dataset(raw_dir, skip_corrupted=True, skip_exact_duplicates=skip_exact_dups)
    if df.empty:
        raise RuntimeError(f"No image data found in {raw_dir}. Run data/download_data.py first.")

    splits_cfg = data_cfg.get("splits", {})
    split_ratios = {
        "train": float(splits_cfg.get("train", 0.70)),
        "val": float(splits_cfg.get("val", 0.15)),
        "test": float(splits_cfg.get("test", 0.15)),
    }
    # Keep the 70/15/15 held-out partition fixed across multi-seed runs so test.csv never leaks across seeds.
    split_seed = int(config.get("random_seed", 42))
    train_df, val_df, test_df = split_dataset(
        df,
        train_ratio=split_ratios["train"],
        val_ratio=split_ratios["val"],
        test_ratio=split_ratios["test"],
        random_state=split_seed,
    )
    leakage_report = verify_no_leakage(train_df, val_df, test_df)
    print(f"Leakage check passed: {leakage_report}")
    save_processed_splits(train_df, val_df, test_df, processed_dir)

    # Tuning studies may train on a stratified fraction of the training split; val/test stay whole.
    train_fraction = float(data_cfg.get("train_fraction", 1.0))
    if train_fraction < 1.0:
        train_df = subsample_split(train_df, train_fraction, random_state=split_seed)
        print(f"Training on a stratified {train_fraction:.0%} subset: {len(train_df)} images.")

    use_class_weights = bool(data_cfg.get("use_class_weights", True))
    class_weights = calculate_class_weights(train_df) if use_class_weights else None
    if class_weights:
        print(f"Computed class weights for {len(class_weights)} classes.")

    img_size = tuple(data_cfg.get("image_size", [224, 224]))
    batch_size = int(train_cfg.get("batch_size", 32))
    aug_cfg = data_cfg.get("augmentation", {})
    augment = bool(aug_cfg.get("enable", True))
    brightness_range = aug_cfg.get("brightness_range")

    train_gen, val_gen, _ = get_data_generators(
        train_df,
        val_df,
        test_df,
        target_size=img_size,
        batch_size=batch_size,
        augment=augment,
        brightness_range=tuple(brightness_range) if brightness_range else None,
        seed=seed,
    )

    models_dir = project_path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(train_gen.class_indices.keys())
    class_names_path = project_path(output_cfg.get("class_names_path", "models/class_names.json"))
    class_names_path.parent.mkdir(parents=True, exist_ok=True)
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    num_classes = len(class_names)
    save_preprocessing_config(
        out_path=class_names_path.parent / "preprocessing_config.json",
        image_size=img_size,
        num_classes=num_classes,
        class_names_path=class_names_path,
        split_ratios=split_ratios,
        seed=seed,
    )

    model = build_model_from_config(config, img_size, num_classes)

    param_info = compute_hand_parameter_counts(model)
    print(
        f"Model: {model.name} | Total Params: {param_info['total_params']:,} | "
        f"Trainable: {param_info['trainable_params']:,} | "
        f"Hand-formula match: {param_info['all_layers_match']}"
    )

    lr = float(train_cfg.get("learning_rate", 0.001))
    opt_name = str(train_cfg.get("optimizer", "adam"))
    momentum = float(train_cfg.get("momentum", 0.9))

    if bool(train_cfg.get("use_gradient_tape", True)):
        print("\nDemonstrating manual tf.GradientTape training steps...")
        sample_x, sample_y = next(train_gen)
        train_gen.reset()
        tape_opt = get_optimizer(opt_name, lr, momentum)
        loss_fn = tf.keras.losses.CategoricalCrossentropy()
        tape_res = demonstrate_gradient_tape_training(
            model, sample_x, sample_y, optimizer=tape_opt, loss_fn=loss_fn, num_steps=4, restore_weights=True
        )
        print(
            f"GradientTape losses across 4 steps: {[round(v, 4) for v in tape_res['losses']]} "
            f"(decreased={tape_res['loss_decreased']})\n"
        )

    model.compile(
        optimizer=get_optimizer(opt_name, lr, momentum),
        loss=train_cfg.get("loss", "categorical_crossentropy"),
        metrics=["accuracy"],
    )

    exp_name = config.get("experiment_name", "experiment")
    chkpt_dir = project_path(output_cfg.get("checkpoints_dir", "models/checkpoints"))
    chkpt_dir.mkdir(parents=True, exist_ok=True)
    chkpt_path = chkpt_dir / f"{exp_name}_seed{seed}_best.keras"

    log_file = project_path(output_cfg.get("experiments_log_path", "experiments/experiment_log.csv"))
    exp_dir = log_file.parent
    csv_log_path = exp_dir / f"{exp_name}_seed{seed}_epochs.csv"
    csv_log_path.parent.mkdir(parents=True, exist_ok=True)

    es_cfg = train_cfg.get("early_stopping", {})
    rlr_cfg = train_cfg.get("reduce_lr", {})
    callbacks = [
        ModelCheckpoint(str(chkpt_path), monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(
            monitor=es_cfg.get("monitor", "val_loss"),
            patience=int(es_cfg.get("patience", 6)),
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=float(rlr_cfg.get("factor", 0.2)),
            patience=int(rlr_cfg.get("patience", 3)),
            min_lr=float(rlr_cfg.get("min_lr", 1e-6)),
            verbose=1,
        ),
        CSVLogger(str(csv_log_path)),
    ]

    epochs = int(train_cfg.get("epochs", 20))
    start_time = time.perf_counter()
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    training_time_sec = round(time.perf_counter() - start_time, 2)

    final_model_path = final_model_override or project_path(output_cfg.get("final_model_path", "models/plant_disease_model.keras"))
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(final_model_path))

    curves_dir = project_path(output_cfg.get("curves_dir", "experiments/curves"))
    plot_and_save_curves(history.history, curves_dir, f"{exp_name}_seed{seed}")

    val_gen.reset()
    val_res = model.evaluate(val_gen, verbose=0)
    val_gen.reset()
    val_probs = model.predict(val_gen, verbose=0)
    val_pred = np.argmax(val_probs, axis=1)
    val_true = np.asarray(val_gen.classes)
    val_macro_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))
    val_macro_recall = float(recall_score(val_true, val_pred, average="macro", zero_division=0))

    per_class_report = classification_report(
        val_true,
        val_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = [
        {
            "class_name": cls_name,
            "precision": round(float(per_class_report[cls_name]["precision"]), 4),
            "recall": round(float(per_class_report[cls_name]["recall"]), 4),
            "f1": round(float(per_class_report[cls_name]["f1-score"]), 4),
            "support": int(per_class_report[cls_name]["support"]),
        }
        for cls_name in class_names
    ]
    per_class_csv = exp_dir / f"{exp_name}_seed{seed}_per_class_val.csv"
    per_class_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_class_rows).to_csv(per_class_csv, index=False)

    best_epoch = int(np.argmin(history.history.get("val_loss", [0.0])))
    train_loss = float(history.history["loss"][best_epoch])
    train_acc = float(history.history["accuracy"][best_epoch])
    val_loss = float(val_res[0])
    val_acc = float(val_res[1])

    print(
        f"Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc:.4f} | "
        f"Validation Macro-F1: {val_macro_f1:.4f} | Macro-Recall: {val_macro_recall:.4f} | "
        f"Time: {training_time_sec}s"
    )

    effective_run_id = run_id or f"{exp_name}_seed{seed}"
    append_experiment_log(
        {
            "run_id": effective_run_id,
            "date": date.today().isoformat(),
            "author": author,
            "model": model.name,
            "learning_rate": lr,
            "batch_size": batch_size,
            "optimizer": opt_name,
            "dense_units": int(model_cfg.get("dense_units", 512)),
            "dropout_rate": float(model_cfg.get("dropout_rate", 0.5)),
            "augmentation": augment,
            "class_weights": use_class_weights,
            "epochs": len(history.history["loss"]),
            "random_seed": seed,
            "training_time_sec": training_time_sec,
            "parameters": param_info["total_params"],
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "notes": notes or f"Config: {exp_name}",
        },
        log_path=log_file,
    )

    return {
        "run_id": effective_run_id,
        "seed": seed,
        "model_path": str(final_model_path),
        "parameters": param_info["total_params"],
        "training_time_sec": training_time_sec,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_macro_f1,
        "val_macro_recall": val_macro_recall,
        "per_class_val_csv": str(per_class_csv),
        "history": history.history,
        "model": model,
    }


def _apply_cli_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Applies command-line hyperparameter overrides onto a loaded YAML config."""
    cfg = copy.deepcopy(config)
    cfg.setdefault("data", {}).setdefault("augmentation", {})
    cfg.setdefault("model", {})
    cfg.setdefault("training", {})

    if args.learning_rate is not None:
        cfg["training"]["learning_rate"] = args.learning_rate
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.optimizer is not None:
        cfg["training"]["optimizer"] = args.optimizer
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.dropout is not None:
        cfg["model"]["dropout_rate"] = args.dropout
    if args.dense_units is not None:
        cfg["model"]["dense_units"] = args.dense_units
    if args.no_augment:
        cfg["data"]["augmentation"]["enable"] = False
    if args.no_class_weights:
        cfg["data"]["use_class_weights"] = False
    if args.demo_gradient_tape:
        cfg["training"]["use_gradient_tape"] = True
    if getattr(args, "data_dir", None):
        raw_arg = str(args.data_dir)
        if raw_arg.lower().endswith(".zip"):
            cfg["data"]["zip_path"] = raw_arg
        else:
            cfg["data"]["raw_dir"] = raw_arg
    if getattr(args, "data_zip", None):
        cfg["data"]["zip_path"] = str(args.data_zip)
    if getattr(args, "checkpoints_dir", None):
        cfg.setdefault("output", {})["checkpoints_dir"] = str(args.checkpoints_dir)
    return cfg


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PlantVillage Training Script")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to YAML config file")
    parser.add_argument("--multi-seed", action="store_true", help="Run across 3 seeds (mean +/- std)")
    parser.add_argument("--evaluate", action="store_true", help="Run held-out test-set evaluation after training")
    parser.add_argument(
        "--reproduce",
        action="store_true",
        help="Single reproducibility command: trains Model C across 3 seeds and evaluates on held-out test set",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="With --multi-seed: load seeds that already finished (saved model + result JSON) instead of retraining",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--optimizer", type=str, default=None, help="Override optimizer (adam, sgd, sgd_momentum)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--dropout", type=float, default=None, help="Override dropout rate")
    parser.add_argument("--dense-units", type=int, default=None, help="Override classifier dense units")
    parser.add_argument("--no-augment", action="store_true", help="Disable training augmentation (ablation)")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class weights (ablation)")
    parser.add_argument("--demo-gradient-tape", action="store_true", help="Run multi-step tf.GradientTape proof")
    parser.add_argument("--data-dir", type=str, default=None, help="Override raw dataset directory (or pass a .zip archive)")
    parser.add_argument(
        "--checkpoints-dir", type=str, default=None,
        help="Where to keep checkpoints during training (e.g. outside a folder synced by OneDrive)",
    )
    parser.add_argument("--data-zip", type=str, default=None, help="Path to local PlantVillage/Mendeley .zip archive")
    parser.add_argument("--author", type=str, default="Omar Hany Adel", help="Author logged to experiment_log.csv")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run ID for experiment_log.csv")
    parser.add_argument("--notes", type=str, default="", help="Optional notes for experiment_log.csv")
    return parser


def ensure_raw_data(config: Dict[str, Any]) -> Path:
    """Returns raw_dir, extracting zip_path into it when configured; fails when no dataset is there."""
    data_cfg = config.get("data", {})
    raw_dir = resolve_raw_dir(data_cfg.get("raw_dir"))
    processed_dir = project_path(data_cfg.get("processed_dir", "data/processed"))
    zip_path = data_cfg.get("zip_path")

    if zip_path:
        archive = Path(str(zip_path)).expanduser().resolve()
        marker = raw_dir / ".extracted_source"
        already_extracted = (
            marker.is_file()
            and marker.read_text(encoding="utf-8").strip() == str(archive)
            and any(raw_dir.iterdir())
        )
        if not already_extracted:
            from data.download_data import extract_local_zip

            extract_local_zip(archive, raw_dir)
            marker.write_text(str(archive), encoding="utf-8")
            for split_csv in ("train.csv", "val.csv", "test.csv"):
                stale = processed_dir / split_csv
                if stale.is_file():
                    stale.unlink()
        return raw_dir

    if not raw_dir.is_dir() or not any(p.is_dir() for p in raw_dir.iterdir()):
        raise FileNotFoundError(
            f"PlantVillage images not found in {raw_dir}. Download them with: python data/download_data.py"
        )
    return raw_dir


def run_multi_seed_training(
    config: Dict[str, Any],
    author: str = "Omar Hany Adel",
    notes: str = "",
    final_model_path: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Trains a configuration across all configured seeds and logs mean +/- std summary.

    Each finished seed writes experiments/<exp>_seed<seed>_result.json next to its saved model.
    With resume=True a seed that already has both is loaded instead of retrained, so a Colab
    session that disconnects after seed 1 or 2 continues from the next seed.
    """
    output_cfg = config.get("output", {})
    target_final_path = project_path(
        final_model_path or output_cfg.get("final_model_path", "models/plant_disease_model.keras")
    )
    seeds = config.get("seeds", [42, 123, 999])
    exp_name = config.get("experiment_name", "experiment")
    seed_dir = project_path(output_cfg.get("checkpoints_dir", "models/checkpoints")) / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    results_dir = project_path(output_cfg.get("experiments_log_path", "experiments/experiment_log.csv")).parent
    results_dir.mkdir(parents=True, exist_ok=True)
    run_results: List[Dict[str, Any]] = []
    for seed in seeds:
        seed_model_path = seed_dir / f"{exp_name}_seed{seed}.keras"
        seed_result_path = results_dir / f"{exp_name}_seed{seed}_result.json"
        if resume and seed_model_path.is_file() and seed_result_path.is_file():
            res = json.loads(seed_result_path.read_text(encoding="utf-8"))
            print(f"Seed {seed} already trained ({seed_model_path}); loaded its result, not retraining.")
        else:
            res = train_single_run(
                config,
                seed=seed,
                author=author,
                notes=notes,
                final_model_override=seed_model_path,
            )
            seed_result_path.write_text(
                json.dumps({k: v for k, v in res.items() if k not in ("history", "model")}, indent=2),
                encoding="utf-8",
            )
        run_results.append(res)

    best_run = max(run_results, key=lambda r: (r["val_macro_f1"], -r["val_loss"]))
    best_model_file = Path(best_run["model_path"])
    if best_model_file.exists():
        shutil.copy2(best_model_file, target_final_path)
        print(f"Selected best seed ({best_run['seed']}) checkpoint -> {target_final_path}")

    accuracies = [r["val_accuracy"] for r in run_results]
    losses = [r["val_loss"] for r in run_results]
    macro_f1s = [r["val_macro_f1"] for r in run_results]

    summary_payload = {
        "experiment_name": exp_name,
        "seeds": list(seeds),
        "best_seed": best_run["seed"],
        "final_model_path": str(target_final_path),
        "val_accuracy_mean": float(np.mean(accuracies)),
        "val_accuracy_std": float(np.std(accuracies)),
        "val_macro_f1_mean": float(np.mean(macro_f1s)),
        "val_macro_f1_std": float(np.std(macro_f1s)),
        "val_loss_mean": float(np.mean(losses)),
        "val_loss_std": float(np.std(losses)),
        "runs": [
            {k: v for k, v in r.items() if k not in ("history", "model")}
            for r in run_results
        ],
    }
    summary_path = results_dir / f"{exp_name}_multiseed_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n================ MULTI-SEED SUMMARY ================")
    print(f"Seeds: {seeds} | Best seed: {best_run['seed']}")
    print(f"Validation Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
    print(f"Validation Macro-F1: {np.mean(macro_f1s):.4f} ± {np.std(macro_f1s):.4f}")
    print(f"Validation Loss:     {np.mean(losses):.4f} ± {np.std(losses):.4f}")
    print("====================================================")
    return summary_payload


def main() -> None:
    """CLI entry point for single-seed, multi-seed, and --reproduce training."""
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.reproduce:
        if args.config == "configs/default_config.yaml":
            args.config = "configs/model_c_finetune.yaml"
        args.multi_seed = True
        args.evaluate = True

    base_config = load_experiment_config(Path(args.config))
    config = _apply_cli_overrides(base_config, args)
    ensure_raw_data(config)

    output_cfg = config.get("output", {})
    final_model_path = project_path(output_cfg.get("final_model_path", "models/plant_disease_model.keras"))

    if args.multi_seed:
        run_multi_seed_training(
            config,
            author=args.author,
            notes=args.notes,
            final_model_path=final_model_path,
            resume=args.resume,
        )
    else:
        run_seed = args.seed if args.seed is not None else int(config.get("random_seed", 42))
        train_single_run(
            config,
            seed=run_seed,
            author=args.author,
            run_id=args.run_id,
            notes=args.notes,
        )

    if args.evaluate:
        from src.evaluate import evaluate_test_set

        processed_dir = project_path(config.get("data", {}).get("processed_dir", "data/processed"))
        evaluate_test_set(
            model_path=str(final_model_path),
            test_csv=str(processed_dir / "test.csv"),
            train_csv=str(processed_dir / "train.csv"),
            class_names_path=str(project_path(output_cfg.get("class_names_path", "models/class_names.json"))),
            output_dir=str(project_path(output_cfg.get("eval_dir", "experiments/evaluation"))),
            batch_size=int(config.get("training", {}).get("batch_size", 32)),
            include_baselines=True,
        )


if __name__ == "__main__":
    main()
