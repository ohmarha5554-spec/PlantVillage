"""
src/evaluate.py
Owner: Mohamed Yasser Mohamed (24100631) — Role 6: Evaluation & Deployment Engineer
Work Package: Held-out test-set evaluation (final model & baselines), confusion matrix,
One-vs-Rest + Macro/Micro ROC-AUC curves, and >= 20 failure-case error analysis.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import DataFrameImageSequence, resolve_path_column
from src.utils.config import locate_image, portable_path
import src.models  # noqa: F401 - ensures ImageNetPreprocessLayer registration


def _crop_name(label: str) -> str:
    """Extracts the crop prefix from a PlantVillage class label."""
    return label.split("___")[0].lower()


def classify_failure_category(true_cls: str, pred_cls: str) -> str:
    """Groups an error into an actionable agronomic/visual failure category."""
    true_healthy = "healthy" in true_cls.lower()
    pred_healthy = "healthy" in pred_cls.lower()

    if not true_healthy and pred_healthy:
        return "Healthy vs Diseased (False Negative)"
    if true_healthy and not pred_healthy:
        return "Healthy vs Diseased (False Positive)"
    if _crop_name(true_cls) == _crop_name(pred_cls):
        return "Same-Crop Disease Confusion"
    return "Cross-Crop Visual Confusion"


def _propose_confusion_fix(true_cls: str, pred_cls: str, category: str) -> str:
    """Returns a concrete, domain-specific remediation for the top confusion pair."""
    if category == "Same-Crop Disease Confusion":
        return (
            f"Collect higher-resolution lesion crops and apply fine-grained color/contrast "
            f"augmentation plus class-balanced focal weighting between '{true_cls}' and '{pred_cls}'."
        )
    if category == "Healthy vs Diseased (False Negative)":
        return (
            f"Increase sample weight / recall threshold for '{true_cls}' and add subtle early-lesion "
            f"zoom/brightness augmentations to reduce missed infections predicted as '{pred_cls}'."
        )
    if category == "Healthy vs Diseased (False Positive)":
        return (
            f"Add background-segmentation/leaf-masking augmentation so soil spots or lighting glare "
            f"on '{true_cls}' are not misread as '{pred_cls}'."
        )
    return (
        f"Enforce crop-conditioned multi-task supervision or leaf-shape augmentation to separate "
        f"'{true_cls}' from visually similar symptoms in '{pred_cls}'."
    )


def _build_failure_reason(
    true_cls: str,
    pred_cls: str,
    category: str,
    pred_conf: float,
    true_prob: float,
    is_misclassified: bool = True,
) -> str:
    """Returns a concrete per-sample explanation of why the prediction failed or had low confidence."""
    if not is_misclassified:
        return (
            f"Correctly predicted '{pred_cls}' with low confidence ({pred_conf:.1%}), "
            f"indicating borderline visual contrast or mild early-stage symptoms."
        )
    if category == "Healthy vs Diseased (False Negative)":
        return (
            f"Early/subtle lesions of '{true_cls}' ({true_prob:.1%}) were missed and "
            f"classified as '{pred_cls}' ({pred_conf:.1%})."
        )
    if category == "Healthy vs Diseased (False Positive)":
        return (
            f"Background glare, shadowing, or minor leaf blemish on '{true_cls}' ({true_prob:.1%}) "
            f"triggered false pathology '{pred_cls}' ({pred_conf:.1%})."
        )
    if category == "Same-Crop Disease Confusion":
        return (
            f"Overlapping intra-crop foliar lesions between '{true_cls}' ({true_prob:.1%}) "
            f"and '{pred_cls}' ({pred_conf:.1%}) at 224x224 resolution."
        )
    return (
        f"Cross-species visual similarity in necrosis/spot color led to confusing "
        f"'{true_cls}' ({true_prob:.1%}) with '{pred_cls}' ({pred_conf:.1%})."
    )


def plot_roc_curves(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: List[str],
    output_path: Path,
    scores_csv_path: Optional[Path] = None
) -> Dict[str, float]:
    """Plots One-vs-Rest ROC curves with micro/macro average AUC and saves per-class AUCs."""
    num_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
    if num_classes == 2 and y_true_bin.shape[1] == 1:
        y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])

    fpr: Dict[int, np.ndarray] = {}
    tpr: Dict[int, np.ndarray] = {}
    roc_auc: Dict[int, float] = {}
    auc_rows = []

    for i in range(num_classes):
        positives = int(np.sum(y_true_bin[:, i]))
        negatives = len(y_true) - positives
        if positives > 0 and negatives > 0:
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
            roc_auc[i] = float(auc(fpr[i], tpr[i]))
            auc_rows.append({"class_index": i, "class_name": class_names[i], "roc_auc": roc_auc[i]})

    if scores_csv_path is not None and auc_rows:
        pd.DataFrame(auc_rows).sort_values("roc_auc").to_csv(scores_csv_path, index=False)

    # Compute micro and macro average ROC
    all_fpr = np.unique(np.concatenate([fpr[i] for i in roc_auc])) if roc_auc else np.array([0.0, 1.0])
    mean_tpr = np.zeros_like(all_fpr)
    for i in roc_auc:
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    if roc_auc:
        mean_tpr /= len(roc_auc)
    macro_auc = float(auc(all_fpr, mean_tpr)) if roc_auc else 0.0

    micro_fpr, micro_tpr, _ = roc_curve(y_true_bin.ravel(), y_pred_probs.ravel())
    micro_auc = float(auc(micro_fpr, micro_tpr))

    plt.figure(figsize=(11, 8))
    plt.plot(
        all_fpr, mean_tpr,
        color="navy", linestyle=":", linewidth=3,
        label=f"Macro-average ROC (AUC = {macro_auc:.4f})",
    )
    plt.plot(
        micro_fpr, micro_tpr,
        color="deeppink", linestyle="-.", linewidth=2.5,
        label=f"Micro-average ROC (AUC = {micro_auc:.4f})",
    )

    # Show the 5 lowest-AUC classes so any challenging classes are visible
    lowest_classes = sorted(roc_auc.keys(), key=lambda k: roc_auc[k])[:5]
    for i in lowest_classes:
        plt.plot(fpr[i], tpr[i], lw=1.4, alpha=0.85, label=f"{class_names[i][:24]} (AUC={roc_auc[i]:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC Curves (Macro/Micro Avg & Lowest-AUC Classes)", fontweight="bold")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved ROC curves to {output_path} (Macro-AUC={macro_auc:.4f}, Micro-AUC={micro_auc:.4f})")

    return {"macro_auc": macro_auc, "micro_auc": micro_auc}


def perform_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_probs: np.ndarray,
    class_names: List[str],
    out_dir: Path,
    min_samples: int = 20
) -> Dict[str, Any]:
    """
    Inspects at least 20 misclassified (or lowest-confidence if < 20 errors) test samples,
    groups them into failure categories, identifies top confusion pairs, and proposes a concrete fix.
    """
    path_col = resolve_path_column(test_df)
    errors_idx = np.where(y_true != y_pred)[0]
    print(f"Total misclassifications on test set: {len(errors_idx)} / {len(y_true)}")

    # Build records for all misclassified samples (sorted by highest wrong confidence)
    error_records = []
    for idx in errors_idx:
        true_cls = class_names[int(y_true[idx])]
        pred_cls = class_names[int(y_pred[idx])]
        pred_conf = float(y_pred_probs[idx][y_pred[idx]])
        true_prob = float(y_pred_probs[idx][y_true[idx]])
        category = classify_failure_category(true_cls, pred_cls)
        error_records.append({
            "sample_index": int(idx),
            "filepath": portable_path(test_df.iloc[idx][path_col]),
            "true_class": true_cls,
            "predicted_class": pred_cls,
            "predicted_confidence": pred_conf,
            "true_class_prob": true_prob,
            "prob_margin": pred_conf - true_prob,
            "failure_category": category,
            "is_misclassified": True,
            "failure_reason": _build_failure_reason(
                true_cls, pred_cls, category, pred_conf, true_prob, is_misclassified=True
            ),
        })

    error_columns = [
        "sample_index",
        "filepath",
        "true_class",
        "predicted_class",
        "predicted_confidence",
        "true_class_prob",
        "prob_margin",
        "failure_category",
        "is_misclassified",
        "failure_reason",
    ]
    error_df = pd.DataFrame(error_records, columns=error_columns)
    if not error_df.empty:
        error_df = error_df.sort_values("prob_margin", ascending=False).reset_index(drop=True)

    error_csv = out_dir / "misclassified_images.csv"
    error_df.to_csv(error_csv, index=False)
    print(f"Saved misclassified samples list to {error_csv}")

    # Guarantee >= min_samples inspected in the visual grid (supplement with lowest-confidence correct)
    inspected_indices = list(error_df["sample_index"]) if not error_df.empty else []
    if len(inspected_indices) < min(min_samples, len(test_df)):
        correct_idx = np.where(y_true == y_pred)[0]
        correct_confs = y_pred_probs[correct_idx, y_pred[correct_idx]]
        lowest_correct = correct_idx[np.argsort(correct_confs)]
        needed = min(min_samples, len(test_df)) - len(inspected_indices)
        inspected_indices.extend(lowest_correct[:needed].tolist())

    inspected_records = []
    for idx in inspected_indices[: min(min_samples, len(inspected_indices))]:
        true_cls = class_names[int(y_true[idx])]
        pred_cls = class_names[int(y_pred[idx])]
        pred_conf = float(y_pred_probs[idx][y_pred[idx]])
        true_prob = float(y_pred_probs[idx][y_true[idx]])
        is_err = bool(y_true[idx] != y_pred[idx])
        category = classify_failure_category(true_cls, pred_cls) if is_err else "Low-Confidence Correct"
        inspected_records.append({
            "sample_index": int(idx),
            "filepath": portable_path(test_df.iloc[idx][path_col]),
            "true_class": true_cls,
            "predicted_class": pred_cls,
            "predicted_confidence": pred_conf,
            "true_class_prob": true_prob,
            "prob_margin": pred_conf - true_prob,
            "failure_category": category,
            "is_misclassified": is_err,
            "failure_reason": _build_failure_reason(
                true_cls, pred_cls, category, pred_conf, true_prob, is_misclassified=is_err
            ),
        })
    pd.DataFrame(inspected_records, columns=error_columns).to_csv(
        out_dir / "failure_analysis_top20.csv", index=False
    )

    # Summarize failure categories and confusion pairs
    category_counts = dict(Counter(error_df["failure_category"])) if not error_df.empty else {}
    top_pair_info: Dict[str, Any] = {}
    error_pairs_columns = ["true_class", "predicted_class", "failure_category", "count"]
    if not error_df.empty:
        pair_df = (
            error_df.groupby(["true_class", "predicted_class", "failure_category"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .reset_index(drop=True)
        )
        pair_df.to_csv(out_dir / "confusion_pairs.csv", index=False)
        top_row = pair_df.iloc[0]
        top_pair_info = {
            "true_class": str(top_row["true_class"]),
            "predicted_class": str(top_row["predicted_class"]),
            "failure_category": str(top_row["failure_category"]),
            "count": int(top_row["count"]),
            "proposed_fix": _propose_confusion_fix(
                str(top_row["true_class"]),
                str(top_row["predicted_class"]),
                str(top_row["failure_category"]),
            ),
        }
        print(
            f"Most common confusion: {top_pair_info['true_class']} -> "
            f"{top_pair_info['predicted_class']} ({top_pair_info['count']} samples)"
        )
        print(f"Proposed fix: {top_pair_info['proposed_fix']}")
    else:
        pd.DataFrame(columns=error_pairs_columns).to_csv(out_dir / "confusion_pairs.csv", index=False)

    summary = {
        "total_test_samples": int(len(y_true)),
        "total_misclassified": int(len(errors_idx)),
        "samples_inspected_in_grid": int(min(min_samples, len(inspected_indices))),
        "failure_categories": category_counts,
        "most_common_confusion": top_pair_info,
    }
    with open(out_dir / "error_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Visual grid of up to min_samples worst-predicted samples
    samples_to_plot = min(min_samples, len(inspected_indices))
    if samples_to_plot > 0:
        cols = 5
        rows = (samples_to_plot + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 3.8))
        axes = np.array(axes).flatten()

        for i in range(samples_to_plot):
            idx = int(inspected_indices[i])
            img_path = test_df.iloc[idx][path_col]
            true_cls = class_names[int(y_true[idx])]
            pred_cls = class_names[int(y_pred[idx])]
            pred_conf = float(y_pred_probs[idx][y_pred[idx]])
            true_prob = float(y_pred_probs[idx][y_true[idx]])
            is_err = y_true[idx] != y_pred[idx]

            try:
                with Image.open(img_path) as img:
                    axes[i].imshow(img.convert("RGB"))
            except Exception:
                axes[i].text(0.5, 0.5, "Image load error", ha="center")

            title_color = "red" if is_err else "darkorange"
            axes[i].set_title(
                f"T: {true_cls[:18]} ({true_prob:.1%})\n"
                f"P: {pred_cls[:18]} ({pred_conf:.1%})",
                fontsize=8,
                color=title_color,
            )
            axes[i].axis("off")

        for j in range(samples_to_plot, len(axes)):
            axes[j].axis("off")

        plt.suptitle(f"Error Analysis: {samples_to_plot} Worst-Predicted Test Samples", fontsize=14, fontweight="bold")
        plt.tight_layout()
        grid_path = out_dir / "error_analysis_samples.png"
        plt.savefig(grid_path, dpi=300)
        plt.close()
        print(f"Saved visual error analysis grid ({samples_to_plot} samples) to {grid_path}")

    return summary


def _slugify(name: str) -> str:
    """Normalizes a model display label into a safe filesystem folder name."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "model"


def evaluate_model_predictions(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    eval_df: pd.DataFrame,
    class_names: List[str],
    out_dir: Path,
    model_label: str = "Model",
    avg_infer_ms: float = 0.0,
    model_size_mb: float = 0.0,
) -> Dict[str, Any]:
    """
    Computes metrics, per-class report, confusion matrix, OvR ROC curves, and >=20-sample
    failure-case analysis for any model's probability predictions.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(class_names)
    y_pred = np.argmax(y_pred_probs, axis=1)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    print(f"\n================ TEST SET METRICS [{model_label}] ================")
    print(f"Macro-F1 Score (Primary): {macro_f1:.4f}")
    print(f"Macro-Recall:             {macro_recall:.4f}")
    print(f"Macro-Precision:          {macro_precision:.4f}")
    print(f"Overall Accuracy:         {acc:.4f}")
    print(f"Avg Inference / Sample:   {avg_infer_ms:.2f} ms")
    print(f"Model Size on Disk:       {model_size_mb:.2f} MB")
    print("=================================================================\n")

    clf_report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(clf_report).transpose().to_csv(out_dir / "classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    fig_size = (18, 14) if num_classes > 12 else (9, 7)
    plt.figure(figsize=fig_size)
    sns.heatmap(
        cm,
        annot=num_classes <= 12,
        cmap="Blues",
        fmt="d",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix ({model_label}) - Held-Out Test Set", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    cm_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")

    roc_summary = plot_roc_curves(
        y_true,
        y_pred_probs,
        class_names,
        out_dir / "roc_curves.png",
        scores_csv_path=out_dir / "roc_auc_scores.csv",
    )

    error_summary = perform_error_analysis(eval_df, y_true, y_pred, y_pred_probs, class_names, out_dir)

    metrics_payload = {
        "model": model_label,
        "test_samples": int(len(y_true)),
        "macro_f1": macro_f1,
        "accuracy": acc,
        "macro_recall": macro_recall,
        "macro_precision": macro_precision,
        "macro_auc": roc_summary["macro_auc"],
        "micro_auc": roc_summary["micro_auc"],
        "avg_inference_ms": round(avg_infer_ms, 3),
        "model_size_mb": round(model_size_mb, 3),
        "error_analysis": error_summary,
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def _predict_keras_checkpoint(
    model_file: Path,
    test_df: pd.DataFrame,
    class_names: List[str],
    batch_size: int = 32,
    target_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Loads a saved .keras model and computes test probabilities, latency, and file size."""
    import tensorflow as tf

    print(f"Loading model from {model_file}...")
    model = tf.keras.models.load_model(str(model_file))

    inferred_size = target_size
    if inferred_size is None and len(model.input_shape) >= 3 and model.input_shape[1] and model.input_shape[2]:
        inferred_size = (int(model.input_shape[1]), int(model.input_shape[2]))
    inferred_size = inferred_size or (224, 224)

    test_seq = DataFrameImageSequence(
        dataframe=test_df,
        classes=class_names,
        target_size=inferred_size,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
    )

    print("Computing predictions on held-out test set...")
    start_time = time.perf_counter()
    y_pred_probs = model.predict(test_seq, verbose=1)
    total_infer_ms = (time.perf_counter() - start_time) * 1000.0
    avg_infer_ms = total_infer_ms / max(len(test_df), 1)
    model_size_mb = model_file.stat().st_size / (1024 * 1024)
    return np.asarray(test_seq.classes), y_pred_probs, avg_infer_ms, model_size_mb


def discover_saved_models(models_dir: Path = Path("models")) -> Dict[str, str]:
    """Discovers saved .keras checkpoints under models/ (excluding intermediate seed checkpoints)."""
    if not models_dir.is_dir():
        return {}
    discovered: Dict[str, str] = {}
    for candidate in sorted(models_dir.glob("*.keras")):
        if candidate.is_file() and not re.search(r"_seed\d+$", candidate.stem):
            discovered[candidate.stem] = str(candidate)
    return discovered


def _evaluate_checkpoint_entry(
    model_file: Path,
    model_label: str,
    test_df: pd.DataFrame,
    class_names: List[str],
    out_dir: Path,
    batch_size: int,
    target_size: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    """Runs prediction + full evaluation artifact generation for a single .keras checkpoint."""
    y_true, y_pred_probs, avg_infer_ms, model_size_mb = _predict_keras_checkpoint(
        model_file=model_file,
        test_df=test_df,
        class_names=class_names,
        batch_size=batch_size,
        target_size=target_size,
    )
    return evaluate_model_predictions(
        y_true=y_true,
        y_pred_probs=y_pred_probs,
        eval_df=test_df,
        class_names=class_names,
        out_dir=out_dir,
        model_label=model_label,
        avg_infer_ms=avg_infer_ms,
        model_size_mb=model_size_mb,
    )


def evaluate_test_set(
    model_path: Optional[str] = "models/plant_disease_model.keras",
    test_csv: str = "data/processed/test.csv",
    class_names_path: str = "models/class_names.json",
    output_dir: str = "experiments/evaluation",
    batch_size: int = 32,
    target_size: Optional[Tuple[int, int]] = None,
    include_baselines: bool = False,
    train_csv: str = "data/processed/train.csv",
    extra_models: Optional[Dict[str, str]] = None,
    baselines_only: bool = False,
    include_all_models: bool = False,
    models_dir: str = "models",
) -> Dict[str, Any]:
    """
    Evaluates the final model (plus optional baselines and comparison models) once on
    the unseen test set, producing confusion matrix, ROC, and error analysis per model.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_csv).reset_index(drop=True)
    resolve_path_column(test_df)
    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    num_classes = len(class_names)
    print(f"Loading test set ({len(test_df)} samples, {num_classes} classes)...")

    comparison_rows: List[Dict[str, Any]] = []
    primary_payload: Dict[str, Any] = {}
    evaluated_paths: set[Path] = set()

    normalized_model_path = None if model_path in (None, "", "none", "None") else str(model_path)
    if not baselines_only and normalized_model_path:
        model_file = Path(normalized_model_path)
        if model_file.is_file():
            evaluated_paths.add(model_file.resolve())
            primary_payload = _evaluate_checkpoint_entry(
                model_file=model_file,
                model_label=model_file.stem,
                test_df=test_df,
                class_names=class_names,
                out_dir=out_dir,
                batch_size=batch_size,
                target_size=target_size,
            )
            comparison_rows.append({k: v for k, v in primary_payload.items() if k != "error_analysis"})
        elif not extra_models and not include_all_models:
            raise FileNotFoundError(
                f"Trained model not found at {model_file}. Train a model first or pass --baselines-only."
            )
        else:
            print(f"Primary model not found at {model_file}; continuing with comparison/discovered models.")

    merged_extra: Dict[str, str] = dict(extra_models or {})
    if include_all_models:
        for label, discovered_path in discover_saved_models(Path(models_dir)).items():
            resolved = Path(discovered_path).resolve()
            if resolved not in evaluated_paths and label not in merged_extra:
                merged_extra[label] = discovered_path

    for label, extra_path in merged_extra.items():
        extra_file = Path(extra_path)
        if not extra_file.is_file():
            print(f"Skipping missing comparison model '{label}': {extra_file}")
            continue
        if extra_file.resolve() in evaluated_paths:
            continue
        evaluated_paths.add(extra_file.resolve())
        res = _evaluate_checkpoint_entry(
            model_file=extra_file,
            model_label=label,
            test_df=test_df,
            class_names=class_names,
            out_dir=out_dir / _slugify(label),
            batch_size=batch_size,
            target_size=target_size,
        )
        comparison_rows.append({k: v for k, v in res.items() if k != "error_analysis"})

    if (include_baselines or baselines_only) and Path(train_csv).is_file():
        from src.utils.baselines import fit_and_predict_baselines

        train_df = pd.read_csv(train_csv)
        y_true_base, baseline_probs, _ = fit_and_predict_baselines(
            train_df=train_df,
            eval_df=test_df,
            class_names=class_names,
        )
        for base_label, base_probs in baseline_probs.items():
            base_res = evaluate_model_predictions(
                y_true=y_true_base,
                y_pred_probs=base_probs,
                eval_df=test_df,
                class_names=class_names,
                out_dir=out_dir / _slugify(base_label),
                model_label=base_label,
            )
            comparison_rows.append({k: v for k, v in base_res.items() if k != "error_analysis"})

    if comparison_rows:
        comp_df = pd.DataFrame(comparison_rows)
        comp_df.to_csv(out_dir / "test_model_comparison.csv", index=False)
        print(f"Saved multi-model test comparison to {out_dir / 'test_model_comparison.csv'}")

    return primary_payload or (comparison_rows[0] if comparison_rows else {})


def _parse_compare_models(items: Optional[List[str]]) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for item in items or []:
        if "=" in item:
            label, path = item.split("=", 1)
            parsed[label.strip()] = path.strip()
        else:
            p = Path(item)
            parsed[p.stem] = item
    return parsed


PLANTDOC_TO_PLANTVILLAGE: Dict[str, str] = {
    "apple scab leaf": "Apple___Apple_scab",
    "apple leaf": "Apple___healthy",
    "apple rust leaf": "Apple___Cedar_apple_rust",
    "bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "bell pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "bell_pepper leaf": "Pepper,_bell___healthy",
    "bell pepper leaf": "Pepper,_bell___healthy",
    "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
    "peach leaf": "Peach___healthy",
    "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight",
    "potato leaf": "Potato___healthy",
    "raspberry leaf": "Raspberry___healthy",
    "soyabean leaf": "Soybean___healthy",
    "soybean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato leaf": "Tomato___healthy",
    "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}


def map_external_label_to_plantvillage(raw_label: str, class_names: List[str]) -> Optional[str]:
    """Maps a second-dataset folder name (e.g. PlantDoc) to a canonical PlantVillage label."""
    if raw_label in class_names:
        return raw_label

    normalized_lookup = {re.sub(r"[\s_]+", " ", c.replace("___", " ")).strip().lower(): c for c in class_names}
    key = raw_label.strip().lower()
    if key in PLANTDOC_TO_PLANTVILLAGE:
        candidate = PLANTDOC_TO_PLANTVILLAGE[key]
        if candidate in class_names:
            return candidate

    spaced = re.sub(r"[\s_]+", " ", raw_label.replace("___", " ")).strip().lower()
    if spaced in PLANTDOC_TO_PLANTVILLAGE and PLANTDOC_TO_PLANTVILLAGE[spaced] in class_names:
        return PLANTDOC_TO_PLANTVILLAGE[spaced]
    return normalized_lookup.get(spaced)


def scan_external_dataset(
    external_dir: str | Path,
    class_names: List[str],
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    """Scans an external generalization dataset (e.g. PlantDoc) and aligns labels to PlantVillage."""
    root = Path(external_dir)
    for sub_candidate in ("test", "TEST", "val", "PlantDoc-Dataset/test"):
        sub = root / sub_candidate
        if sub.is_dir():
            root = sub
            break

    if not root.is_dir():
        raise FileNotFoundError(f"External evaluation directory not found: {external_dir}")

    rows: List[Dict[str, Any]] = []
    skipped_dirs: List[str] = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        mapped = map_external_label_to_plantvillage(cls_dir.name, class_names)
        if mapped is None:
            skipped_dirs.append(cls_dir.name)
            continue
        for img_path in sorted(cls_dir.glob("*.*")):
            if img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                rows.append({
                    "filepath": str(img_path.resolve()),
                    "label": mapped,
                    "external_raw_label": cls_dir.name,
                })

    if skipped_dirs:
        print(f"Skipped {len(skipped_dirs)} unmapped external class folders: {skipped_dirs}")
    df = pd.DataFrame(rows)
    if max_samples is not None and max_samples > 0 and len(df) > max_samples:
        df = df.iloc[: int(max_samples)].reset_index(drop=True)
    return df


def _plot_domain_shift_summary(domain_df: pd.DataFrame, out_path: Path) -> Optional[Path]:
    """Saves a bar chart comparing in-domain vs. external field generalization metrics."""
    if len(domain_df) < 2:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    domains = domain_df["domain"].astype(str).tolist()
    x = np.arange(len(domains))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    metrics = [
        ("accuracy", "Accuracy", "#1f77b4"),
        ("macro_f1", "Macro-F1 (Mapped)", "#d62728"),
        ("macro_recall", "Macro-Recall (Mapped)", "#2ca02c"),
    ]
    for i, (col, label, color) in enumerate(metrics):
        vals = domain_df[col].astype(float).to_numpy()
        bars = ax.bar(x + (i - 1) * width, vals, width=width, label=label, color=color, alpha=0.9)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=9)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Domain Generalization: PlantVillage vs. PlantDoc Field Photos", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def evaluate_external_dataset(
    model_path: str | Path = "models/plant_disease_model.keras",
    external_dir: str | Path = "data/external/plantdoc",
    class_names_path: str | Path = "models/class_names.json",
    output_dir: str | Path = "experiments/external_evaluation",
    reference_test_metrics_path: Optional[str | Path] = "experiments/evaluation/test_metrics.json",
    batch_size: int = 32,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates a trained model on a second field dataset (e.g. PlantDoc) to quantify domain shift."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    ext_df = scan_external_dataset(external_dir, class_names=class_names, max_samples=max_samples)
    if ext_df.empty:
        raise ValueError(f"No mapped images found under external dataset directory: {external_dir}")

    model_file = Path(model_path)
    y_true, y_pred_probs, avg_infer_ms, model_size_mb = _predict_keras_checkpoint(
        model_file=model_file,
        test_df=ext_df,
        class_names=class_names,
        batch_size=batch_size,
    )
    payload = evaluate_model_predictions(
        y_true=y_true,
        y_pred_probs=y_pred_probs,
        eval_df=ext_df,
        class_names=class_names,
        out_dir=out_dir,
        model_label=f"{model_file.stem} (External Domain)",
        avg_infer_ms=avg_infer_ms,
        model_size_mb=model_size_mb,
    )
    y_pred = np.argmax(y_pred_probs, axis=1)
    present_labels = sorted(set(y_true.tolist()))
    mapped_macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    mapped_macro_recall = float(recall_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))

    payload["external_dataset"] = str(external_dir)
    payload["external_samples"] = int(len(ext_df))
    payload["external_mapped_classes"] = int(ext_df["label"].nunique())
    payload["mapped_macro_f1"] = mapped_macro_f1
    payload["mapped_macro_recall"] = mapped_macro_recall
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    domain_rows: List[Dict[str, Any]] = []
    if reference_test_metrics_path and Path(reference_test_metrics_path).is_file():
        in_dom = json.loads(Path(reference_test_metrics_path).read_text(encoding="utf-8"))
        in_samples = in_dom.get("test_samples") or in_dom.get("error_analysis", {}).get("total_test_samples")
        in_acc = float(in_dom.get("accuracy", 0.0))
        in_f1 = float(in_dom.get("macro_f1", 0.0))
        in_rec = float(in_dom.get("macro_recall", 0.0))
        domain_rows.append({
            "domain": "PlantVillage Held-Out Test (In-Domain)",
            "samples": int(in_samples) if in_samples else "",
            "mapped_classes": len(class_names),
            "accuracy": round(in_acc, 4),
            "macro_f1": round(in_f1, 4),
            "macro_recall": round(in_rec, 4),
            "accuracy_drop_pct": 0.0,
            "macro_f1_drop": 0.0,
        })
        acc_drop = round((in_acc - float(payload["accuracy"])) * 100.0, 2)
        f1_drop = round(in_f1 - mapped_macro_f1, 4)
    else:
        acc_drop = 0.0
        f1_drop = 0.0

    domain_rows.append({
        "domain": "PlantDoc Field Dataset (External Domain)",
        "samples": int(len(ext_df)),
        "mapped_classes": int(ext_df["label"].nunique()),
        "accuracy": round(float(payload["accuracy"]), 4),
        "macro_f1": round(mapped_macro_f1, 4),
        "macro_recall": round(mapped_macro_recall, 4),
        "accuracy_drop_pct": acc_drop,
        "macro_f1_drop": f1_drop,
    })

    domain_df = pd.DataFrame(domain_rows)
    domain_df.to_csv(out_dir / "domain_shift_summary.csv", index=False)
    _plot_domain_shift_summary(domain_df, out_dir / "domain_shift_comparison.png")
    _plot_domain_shift_summary(domain_df, PROJECT_ROOT / "experiments" / "curves" / "plantdoc_domain_shift.png")
    print(f"Saved cross-domain generalization summary to {out_dir / 'domain_shift_summary.csv'}")
    return payload


def export_demo_samples(
    test_csv: str | Path = "data/processed/test.csv",
    eval_dir: str | Path = "experiments/evaluation",
    samples_dir: str | Path = "app/samples",
    num_samples: int = 6,
    num_failures: int = 6,
) -> Dict[str, int]:
    """
    Copies real unseen held-out test leaves and documented failure examples into app/samples/
    so the Streamlit demo works offline and on cloud deploys without the full 1.5 GB dataset.
    """
    dest = Path(samples_dir)
    dest.mkdir(parents=True, exist_ok=True)
    failures_dest = dest / "failures"
    failures_dest.mkdir(parents=True, exist_ok=True)

    copied_samples = 0
    copied_failures = 0

    test_path = Path(test_csv)
    if test_path.is_file():
        test_df = pd.read_csv(test_path).sample(frac=1.0, random_state=42)
        path_col = resolve_path_column(test_df)
        seen_crops: set[str] = set()  # one leaf per crop, so the demo is not all apples
        for _, row in test_df.iterrows():
            if copied_samples >= num_samples:
                break
            lbl = str(row["label"])
            if _crop_name(lbl) in seen_crops:
                continue
            src_img = Path(str(row[path_col]))
            if src_img.is_file():
                seen_crops.add(_crop_name(lbl))
                safe_lbl = re.sub(r"[^A-Za-z0-9_,-]+", "_", lbl)
                target = dest / f"{safe_lbl}__{copied_samples}{src_img.suffix.lower()}"
                shutil.copy2(src_img, target)
                copied_samples += 1

    mis_csv = Path(eval_dir) / "misclassified_images.csv"
    if mis_csv.is_file():
        mis_df = pd.read_csv(mis_csv)
        if not mis_df.empty and "filepath" in mis_df.columns:
            demo_paths: List[str] = []
            for idx, row in mis_df.iterrows():
                src_img = locate_image(str(row["filepath"]))
                if idx < num_failures and src_img.is_file():
                    safe_true = re.sub(r"[^A-Za-z0-9_,-]+", "_", str(row.get("true_class", "unknown")))
                    target = failures_dest / f"fail_{idx}_{safe_true}{src_img.suffix.lower()}"
                    shutil.copy2(src_img, target)
                    copied_failures += 1
                    try:
                        demo_paths.append(str(target.relative_to(PROJECT_ROOT)).replace("\\", "/"))
                    except ValueError:
                        demo_paths.append(str(target).replace("\\", "/"))
                else:
                    demo_paths.append("")
            mis_df["demo_filepath"] = demo_paths
            mis_df.to_csv(mis_csv, index=False)

    print(f"Exported {copied_samples} unseen test leaves and {copied_failures} failure cases to {dest}")
    return {"samples": copied_samples, "failures": copied_failures}


def main() -> None:
    """CLI entry point for held-out test evaluation and per-model error analysis."""
    parser = argparse.ArgumentParser(description="PlantVillage Test-Set Evaluation Script")
    parser.add_argument("--model", type=str, default="models/plant_disease_model.keras", help="Path to trained model (or 'none')")
    parser.add_argument("--test-csv", type=str, default="data/processed/test.csv", help="Path to test CSV")
    parser.add_argument("--train-csv", type=str, default="data/processed/train.csv", help="Path to train CSV (for baselines)")
    parser.add_argument("--class-names", type=str, default="models/class_names.json", help="Path to class names JSON")
    parser.add_argument("--output-dir", type=str, default="experiments/evaluation", help="Directory for eval reports")
    parser.add_argument("--batch-size", type=int, default=32, help="Evaluation batch size")
    parser.add_argument("--include-baselines", action="store_true", help="Also evaluate baselines on test set")
    parser.add_argument("--baselines-only", action="store_true", help="Evaluate only the non-neural baselines on test set")
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Auto-discover and evaluate every saved .keras model under models/ alongside baselines/primary model",
    )
    parser.add_argument(
        "--compare-models",
        nargs="*",
        default=None,
        help="Optional additional checkpoints as label=path (e.g. model_a=models/model_a.keras)",
    )
    parser.add_argument(
        "--external-dataset",
        type=str,
        default=None,
        help="Optional second dataset folder (e.g. data/external/plantdoc) to evaluate out-of-domain generalization",
    )
    parser.add_argument(
        "--export-demo-samples",
        action="store_true",
        help="Copy real unseen test samples and failure cases into app/samples/ for offline/cloud demo",
    )
    args = parser.parse_args()

    if args.external_dataset:
        evaluate_external_dataset(
            model_path=args.model,
            external_dir=args.external_dataset,
            class_names_path=args.class_names,
            output_dir=str(Path("experiments/external_evaluation") if args.output_dir == "experiments/evaluation" else args.output_dir),
            batch_size=args.batch_size,
        )
        return

    if args.export_demo_samples and not Path(args.model).is_file() and not args.all_models and not args.baselines_only:
        export_demo_samples(test_csv=args.test_csv, eval_dir=args.output_dir)
        return

    evaluate_test_set(
        model_path=args.model,
        test_csv=args.test_csv,
        class_names_path=args.class_names,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        include_baselines=args.include_baselines,
        train_csv=args.train_csv,
        extra_models=_parse_compare_models(args.compare_models),
        baselines_only=args.baselines_only,
        include_all_models=args.all_models,
    )
    if args.export_demo_samples:
        export_demo_samples(test_csv=args.test_csv, eval_dir=args.output_dir)


if __name__ == "__main__":
    main()
