"""
src/train.py
Main training pipeline supporting:
- Config-driven execution
- Model compilation & callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger)
- Manual tf.GradientTape training step demonstration
- Multi-seed evaluation runs (mean ± std)
"""

import os
import sys
import argparse
import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger

from src.data import (
    scan_and_catalog_dataset,
    split_dataset,
    calculate_class_weights,
    get_data_generators,
    save_processed_splits
)
from src.models import (
    build_custom_cnn,
    build_transfer_model,
    compute_hand_parameter_counts
)


def manual_gradient_tape_step(
    model: tf.keras.Model,
    optimizer: tf.keras.optimizers.Optimizer,
    loss_fn: tf.keras.losses.Loss,
    x_batch: tf.Tensor,
    y_batch: tf.Tensor
) -> float:
    """
    Executes one manual training step using tf.GradientTape.
    Demonstrates low-level control of forward pass, gradient calculation, and weight updates.
    """
    with tf.GradientTape() as tape:
        predictions = model(x_batch, training=True)
        loss_value = loss_fn(y_batch, predictions)

    gradients = tape.gradient(loss_value, model.trainable_weights)
    optimizer.apply_gradients(zip(gradients, model.trainable_weights))
    return float(loss_value)


def plot_and_save_curves(history: Dict[str, list], output_dir: Path, exp_name: str):
    """Plots and saves loss and accuracy learning curves."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    axes[0].plot(history.get('loss', []), label='Train Loss', color='#1f77b4', lw=2)
    if 'val_loss' in history:
        axes[0].plot(history.get('val_loss', []), label='Val Loss', color='#ff7f0e', lw=2)
    axes[0].set_title(f'{exp_name} - Loss Curve', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].legend()

    # Accuracy curve
    axes[1].plot(history.get('accuracy', []), label='Train Accuracy', color='#2ca02c', lw=2)
    if 'val_accuracy' in history:
        axes[1].plot(history.get('val_accuracy', []), label='Val Accuracy', color='#d62728', lw=2)
    axes[1].set_title(f'{exp_name} - Accuracy Curve', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    curve_path = output_dir / f"{exp_name}_learning_curves.png"
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"Saved learning curves to {curve_path}")


def get_optimizer(name: str, lr: float, momentum: float = 0.9) -> tf.keras.optimizers.Optimizer:
    name = name.lower()
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    elif name in ["sgd", "sgd_momentum"]:
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=momentum if name == "sgd_momentum" else 0.0)
    else:
        raise ValueError(f"Unknown optimizer: {name}")


def train_single_run(config: Dict[str, Any], seed: int = 42) -> Dict[str, Any]:
    """Trains a model according to the configuration dictionary."""
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)

    raw_dir = config.get("data", {}).get("raw_dir", "data/raw/plantvillage")
    print(f"\n--- Starting Training [Seed {seed}] ---")
    df = scan_and_catalog_dataset(raw_dir)
    if df.empty:
        raise RuntimeError(f"No image data found in {raw_dir}. Please run data/download_data.py first.")

    train_df, val_df, test_df = split_dataset(df, random_state=seed)
    save_processed_splits(train_df, val_df, test_df, config.get("data", {}).get("processed_dir", "data/processed"))

    # Class weights for imbalance
    class_weights = None
    if config.get("data", {}).get("use_class_weights", True):
        class_weights = calculate_class_weights(train_df)
        print(f"Computed class weights for {len(class_weights)} classes.")

    img_size = tuple(config.get("data", {}).get("image_size", [224, 224]))
    batch_size = config.get("training", {}).get("batch_size", 32)
    augment = config.get("data", {}).get("augmentation", {}).get("enable", True)

    train_gen, val_gen, test_gen = get_data_generators(
        train_df, val_df, test_df,
        target_size=img_size,
        batch_size=batch_size,
        augment=augment
    )

    # Save class names mapping
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(train_gen.class_indices.keys())
    with open(models_dir / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    # Build model architecture
    arch = config.get("model", {}).get("architecture", "custom_cnn").lower()
    num_classes = len(class_names)
    dropout = config.get("model", {}).get("dropout_rate", 0.5)
    dense_units = config.get("model", {}).get("dense_units", 512)

    if arch == "custom_cnn":
        model = build_custom_cnn(
            input_shape=(img_size[0], img_size[1], 3),
            num_classes=num_classes,
            dropout_rate=dropout,
            dense_units=dense_units,
            filters=tuple(config.get("model", {}).get("filters", [32, 64, 128, 256])),
            kernel_size=config.get("model", {}).get("kernel_size", 3)
        )
    elif arch in ["resnet50", "vgg16"]:
        freeze = config.get("model", {}).get("freeze_base", True)
        unfreeze_n = config.get("model", {}).get("unfreeze_last_n_layers", 0)
        model = build_transfer_model(
            base_name=arch,
            input_shape=(img_size[0], img_size[1], 3),
            num_classes=num_classes,
            freeze_base=freeze,
            unfreeze_last_n_layers=unfreeze_n,
            dropout_rate=dropout,
            dense_units=dense_units
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    # Inspect parameter counts
    param_info = compute_hand_parameter_counts(model)
    print(f"Model: {model.name} | Total Params: {param_info['total_params']:,} | Trainable: {param_info['trainable_params']:,}")

    # Manual GradientTape demonstration step
    print("\nDemonstrating 1 manual tf.GradientTape step...")
    sample_x, sample_y = next(train_gen)
    opt = get_optimizer(
        config.get("training", {}).get("optimizer", "adam"),
        config.get("training", {}).get("learning_rate", 0.001)
    )
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    step_loss = manual_gradient_tape_step(model, opt, loss_fn, tf.convert_to_tensor(sample_x), tf.convert_to_tensor(sample_y))
    print(f"Manual step completed. Batch loss: {step_loss:.4f}\n")

    # Compile model for standard training
    model.compile(
        optimizer=get_optimizer(
            config.get("training", {}).get("optimizer", "adam"),
            config.get("training", {}).get("learning_rate", 0.001),
            config.get("training", {}).get("momentum", 0.9)
        ),
        loss=config.get("training", {}).get("loss", "categorical_crossentropy"),
        metrics=["accuracy"]
    )

    # Callbacks
    exp_name = config.get("experiment_name", "experiment")
    chkpt_path = models_dir / f"{exp_name}_seed{seed}_best.keras"
    csv_log_path = Path("experiments") / f"{exp_name}_seed{seed}_log.csv"
    csv_log_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(str(chkpt_path), monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=config.get("training", {}).get("early_stopping", {}).get("patience", 6), restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=config.get("training", {}).get("reduce_lr", {}).get("patience", 3), min_lr=1e-6, verbose=1),
        CSVLogger(str(csv_log_path))
    ]

    epochs = config.get("training", {}).get("epochs", 20)
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )

    # Save final model
    final_model_path = Path(config.get("output", {}).get("final_model_path", "models/plant_disease_model.keras"))
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(final_model_path))

    # Save learning curves
    curves_dir = Path(config.get("output", {}).get("curves_dir", "experiments/curves"))
    plot_and_save_curves(history.history, curves_dir, f"{exp_name}_seed{seed}")

    val_res = model.evaluate(val_gen, verbose=0)
    print(f"Validation Loss: {val_res[0]:.4f} | Validation Accuracy: {val_res[1]:.4f}")

    return {
        "seed": seed,
        "val_loss": float(val_res[0]),
        "val_accuracy": float(val_res[1]),
        "history": history.history,
        "model": model
    }


def main():
    parser = argparse.ArgumentParser(description="PlantVillage Training Script")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Path to YAML config file")
    parser.add_argument("--multi-seed", action="store_true", help="Run across 3 seeds (mean ± std)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.multi_seed:
        seeds = config.get("seeds", [42, 123, 999])
        accuracies = []
        losses = []
        for s in seeds:
            res = train_single_run(config, seed=s)
            accuracies.append(res["val_accuracy"])
            losses.append(res["val_loss"])

        print("\n================ MULTI-SEED SUMMARY ================")
        print(f"Seeds: {seeds}")
        print(f"Validation Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
        print(f"Validation Loss: {np.mean(losses):.4f} ± {np.std(losses):.4f}")
        print("====================================================")
    else:
        train_single_run(config, seed=config.get("random_seed", 42))


if __name__ == "__main__":
    main()
