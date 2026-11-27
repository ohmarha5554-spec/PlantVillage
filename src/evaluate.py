"""
src/evaluate.py
Evaluation module for PlantVillage disease classification:
- Test-set evaluation (Macro-F1, Per-class Precision/Recall/F1, Accuracy)
- Confusion Matrix generation & visualization
- ROC-AUC (one-vs-rest) curves
- Error analysis on >= 20 misclassified images
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def evaluate_test_set(
    model_path: str,
    test_csv: str = "data/processed/test.csv",
    class_names_path: str = "models/class_names.json",
    output_dir: str = "experiments/evaluation",
    batch_size: int = 32,
    target_size: tuple = (224, 224)
) -> Dict[str, Any]:
    """Evaluates the final model once on the unseen test set."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_csv)
    with open(class_names_path, "r") as f:
        class_names = json.load(f)

    num_classes = len(class_names)
    print(f"Loading test set ({len(test_df)} samples, {num_classes} classes)...")

    # Load trained model
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_gen = test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='filepath',
        y_col='label',
        classes=class_names,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    # Predictions
    print("Computing predictions on test set...")
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    # Primary and secondary metrics
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

    print("\n================ TEST SET METRICS ================")
    print(f"Macro-F1 Score (Primary): {macro_f1:.4f}")
    print(f"Macro-Recall:            {macro_recall:.4f}")
    print(f"Macro-Precision:         {macro_precision:.4f}")
    print(f"Overall Accuracy:        {acc:.4f}")
    print("===================================================\n")

    # Classification report
    clf_report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    report_df = pd.DataFrame(clf_report).transpose()
    report_df.to_csv(out_dir / "classification_report.csv")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(18, 14))
    sns.heatmap(cm, annot=False, cmap="Blues", fmt="d",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix - Test Set", fontsize=16, fontweight='bold')
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")

    # ROC Curves (One-vs-Rest)
    plot_roc_curves(y_true, y_pred_probs, class_names, out_dir / "roc_curves.png")

    # Error Analysis: minimum 20 misclassified images
    perform_error_analysis(test_df, y_true, y_pred, y_pred_probs, class_names, out_dir)

    return {
        "macro_f1": float(macro_f1),
        "accuracy": float(acc),
        "macro_recall": float(macro_recall),
        "macro_precision": float(macro_precision)
    }


def plot_roc_curves(y_true: np.ndarray, y_pred_probs: np.ndarray, class_names: List[str], output_path: Path):
    """Plots and saves One-vs-Rest ROC curves."""
    num_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(num_classes):
        if np.sum(y_true_bin[:, i]) > 0:
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(10, 8))
    # Plot top 5 and micro/macro average if applicable
    for i in list(roc_auc.keys())[:10]:
        plt.plot(fpr[i], tpr[i], lw=1.5, label=f'{class_names[i][:20]} (AUC = {roc_auc[i]:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) - One-vs-Rest', fontweight='bold')
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved ROC curves to {output_path}")


def perform_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: List[str],
    out_dir: Path,
    num_samples: int = 20
):
    """
    Identifies misclassified images, records detailed predictions,
    and creates a visual diagnostic grid for error analysis.
    """
    errors_idx = np.where(y_true != y_pred)[0]
    print(f"Total misclassifications on test set: {len(errors_idx)} / {len(y_true)}")

    error_records = []
    for idx in errors_idx:
        true_cls = class_names[y_true[idx]]
        pred_cls = class_names[y_pred[idx]]
        conf = float(y_pred_probs[idx][y_pred[idx]])
        error_records.append({
            "filepath": test_df.iloc[idx]["filepath"],
            "true_class": true_cls,
            "predicted_class": pred_cls,
            "predicted_confidence": conf
        })

    error_df = pd.DataFrame(error_records)
    error_csv = out_dir / "misclassified_images.csv"
    error_df.to_csv(error_csv, index=False)
    print(f"Saved misclassified samples list to {error_csv}")

    # Plot visual error analysis grid of up to 20 samples
    samples_to_plot = min(num_samples, len(errors_idx))
    if samples_to_plot > 0:
        cols = 5
        rows = (samples_to_plot + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
        axes = np.array(axes).flatten()

        for i in range(samples_to_plot):
            idx = errors_idx[i]
            img_path = test_df.iloc[idx]["filepath"]
            true_cls = class_names[y_true[idx]]
            pred_cls = class_names[y_pred[idx]]
            conf = y_pred_probs[idx][y_pred[idx]]

            try:
                img = Image.open(img_path)
                axes[i].imshow(img)
            except Exception:
                axes[i].text(0.5, 0.5, "Image load error", ha="center")

            axes[i].set_title(f"True: {true_cls[:15]}...\nPred: {pred_cls[:15]}...\nConf: {conf:.2%}", fontsize=8, color="red")
            axes[i].axis("off")

        for j in range(samples_to_plot, len(axes)):
            axes[j].axis("off")

        plt.suptitle("Error Analysis: Misclassified Samples", fontsize=14, fontweight="bold")
        plt.tight_layout()
        grid_path = out_dir / "error_analysis_samples.png"
        plt.savefig(grid_path, dpi=300)
        plt.close()
        print(f"Saved visual error analysis grid ({samples_to_plot} samples) to {grid_path}")


def main():
    parser = argparse.ArgumentParser(description="PlantVillage Evaluation Script")
    parser.add_argument("--model", type=str, default="models/plant_disease_model.keras", help="Path to trained model")
    parser.add_argument("--test-csv", type=str, default="data/processed/test.csv", help="Path to test CSV")
    parser.add_argument("--class-names", type=str, default="models/class_names.json", help="Path to class names JSON")
    parser.add_argument("--output-dir", type=str, default="experiments/evaluation", help="Directory for eval reports")
    args = parser.parse_args()

    evaluate_test_set(
        model_path=args.model,
        test_csv=args.test_csv,
        class_names_path=args.class_names,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
