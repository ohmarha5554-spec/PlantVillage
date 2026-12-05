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
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.metrics import f1_score

from src.data import (
    calculate_class_weights,
    get_data_generators,
    save_processed_splits,
    scan_and_catalog_dataset,
    split_dataset,
    verify_no_leakage,
)
from src.models import (
    build_custom_cnn,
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


def append_experiment_log(row: Dict[str, Any], log_path: Path = Path("experiments/experiment_log.csv")) -> None:
    """Appends a single experiment summary record to the unified experiment CSV table."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0

    sanitized = {col: row.get(col, "") for col in EXPERIMENT_LOG_COLUMNS}
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(sanitized)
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


def build_model_from_config(config: Dict[str, Any], img_size: tuple, num_classes: int):
    """Constructs Model A, B, or C according to the experiment configuration."""
    model_cfg = config.get("model", {})
    arch = model_cfg.get("architecture", "custom_cnn").lower()
    dropout = float(model_cfg.get("dropout_rate", 0.5))
    dense_units = int(model_cfg.get("dense_units", 512))
    input_shape = (int(img_size[0]), int(img_size[1]), 3)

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
        return build_transfer_model(
            base_name=arch,
            input_shape=input_shape,
            num_classes=num_classes,
            freeze_base=freeze,
            unfreeze_last_n_layers=unfreeze_n,
            dropout_rate=dropout,
            dense_units=dense_units,
        )
    raise ValueError(f"Unknown architecture: {arch}")


def train_single_run(
    config: Dict[str, Any],
    seed: int = 42,
    author: str = "Omar Hany Adel",
    run_id: Optional[str] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """Executes one complete training run with leakage check, logging, and curve saving."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import (
        CSVLogger,
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )

    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)

    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    output_cfg = config.get("output", {})

    raw_dir = data_cfg.get("raw_dir", "data/raw/plantvillage")
    processed_dir = data_cfg.get("processed_dir", "data/processed")
    print(f"\n--- Starting Training [Seed {seed}] ---")

    df = scan_and_catalog_dataset(raw_dir)
    if df.empty:
        raise RuntimeError(f"No image data found in {raw_dir}. Run data/download_data.py first.")

    splits_cfg = data_cfg.get("splits", {})
    train_df, val_df, test_df = split_dataset(
        df,
        train_ratio=float(splits_cfg.get("train", 0.70)),
        val_ratio=float(splits_cfg.get("val", 0.15)),
        test_ratio=float(splits_cfg.get("test", 0.15)),
        random_state=seed,
    )
    leakage_report = verify_no_leakage(train_df, val_df, test_df)
    print(f"Leakage check passed: {leakage_report}")
    save_processed_splits(train_df, val_df, test_df, processed_dir)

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

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(train_gen.class_indices.keys())
    class_names_path = Path(output_cfg.get("class_names_path", "models/class_names.json"))
    class_names_path.parent.mkdir(parents=True, exist_ok=True)
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    num_classes = len(class_names)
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
    chkpt_dir = Path(output_cfg.get("checkpoints_dir", "models/checkpoints"))
    chkpt_dir.mkdir(parents=True, exist_ok=True)
    chkpt_path = chkpt_dir / f"{exp_name}_seed{seed}_best.keras"

    csv_log_path = Path("experiments") / f"{exp_name}_seed{seed}_epochs.csv"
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

    final_model_path = Path(output_cfg.get("final_model_path", "models/plant_disease_model.keras"))
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(final_model_path))

    curves_dir = Path(output_cfg.get("curves_dir", "experiments/curves"))
    plot_and_save_curves(history.history, curves_dir, f"{exp_name}_seed{seed}")

    val_res = model.evaluate(val_gen, verbose=0)
    val_gen.reset()
    val_probs = model.predict(val_gen, verbose=0)
    val_pred = np.argmax(val_probs, axis=1)
    val_true = np.asarray(val_gen.classes)
    val_macro_f1 = float(f1_score(val_true, val_pred, average="macro", zero_division=0))

    best_epoch = int(np.argmin(history.history.get("val_loss", [0.0])))
    train_loss = float(history.history["loss"][best_epoch])
    train_acc = float(history.history["accuracy"][best_epoch])
    val_loss = float(val_res[0])
    val_acc = float(val_res[1])

    print(
        f"Validation Loss: {val_loss:.4f} | Validation Accuracy: {val_acc:.4f} | "
        f"Validation Macro-F1: {val_macro_f1:.4f} | Time: {training_time_sec}s"
    )

    log_file = Path(output_cfg.get("experiments_log_path", "experiments/experiment_log.csv"))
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
        "parameters": param_info["total_params"],
        "training_time_sec": training_time_sec,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_macro_f1,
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
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="PlantVillage Training Script")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to YAML config file")
    parser.add_argument("--multi-seed", action="store_true", help="Run across 3 seeds (mean +/- std)")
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
    parser.add_argument("--author", type=str, default="Omar Hany Adel", help="Author logged to experiment_log.csv")
    parser.add_argument("--run-id", type=str, default=None, help="Optional run ID for experiment_log.csv")
    parser.add_argument("--notes", type=str, default="", help="Optional notes for experiment_log.csv")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)
    config = _apply_cli_overrides(base_config, args)

    if args.multi_seed:
        seeds = config.get("seeds", [42, 123, 999])
        accuracies: List[float] = []
        losses: List[float] = []
        macro_f1s: List[float] = []
        for s in seeds:
            res = train_single_run(config, seed=s, author=args.author, notes=args.notes)
            accuracies.append(res["val_accuracy"])
            losses.append(res["val_loss"])
            macro_f1s.append(res["val_macro_f1"])

        print("\n================ MULTI-SEED SUMMARY ================")
        print(f"Seeds: {seeds}")
        print(f"Validation Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
        print(f"Validation Macro-F1: {np.mean(macro_f1s):.4f} ± {np.std(macro_f1s):.4f}")
        print(f"Validation Loss:     {np.mean(losses):.4f} ± {np.std(losses):.4f}")
        print("====================================================")
    else:
        run_seed = args.seed if args.seed is not None else int(config.get("random_seed", 42))
        train_single_run(
            config,
            seed=run_seed,
            author=args.author,
            run_id=args.run_id,
            notes=args.notes,
        )


if __name__ == "__main__":
    main()
