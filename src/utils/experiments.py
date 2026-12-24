r"""
src/utils/experiments.py
Primary Owner: Shahd Emad Eldeen Mossad (24100568) — Role 5: Experimentation Engineer
Coordinator: Omar Hany Adel (24100597) — Role 1: Tech Lead

All runs use the DEVELOPMENT set (train/val splits) only and are logged in experiments/experiment_log.csv

Omar Hany Adel (Role 1: Tech Lead — 3-seed Model C final development stability)
python -m src.utils.experiments --author "Omar Hany Adel" --study multiseed

Adham Mohamed Waheed (Role 2: Data Engineer — Augmentation & Class-Weight ablations)
python -m src.utils.experiments --author "Adham Mohamed Waheed" --study augmentation
python -m src.utils.experiments --author "Adham Mohamed Waheed" --study class_weights

Khaled Mohamed Ahmed (Role 3: Baseline & Analysis Engineer — Baselines & Model A CNN)
python -m src.utils.experiments --author "Khaled Mohamed Ahmed" --study baselines
python -m src.utils.experiments --author "Khaled Mohamed Ahmed" --study model_a

Nouran Reda Moustafa (Role 4: Model Architect — Width, Dropout & Transfer ablations)
python -m src.utils.experiments --author "Nouran Reda Moustafa" --study architecture
python -m src.utils.experiments --author "Nouran Reda Moustafa" --study dropout
python -m src.utils.experiments --author "Nouran Reda Moustafa" --study transfer

Shahd Emad Eldeen Mossad (Role 5: Experimentation Engineer — 1-Factor Tuning Studies)
python -m src.utils.experiments --author "Shahd Emad Eldeen Mossad" --study lr
python -m src.utils.experiments --author "Shahd Emad Eldeen Mossad" --study bs
python -m src.utils.experiments --author "Shahd Emad Eldeen Mossad" --study optimizer

Mohamed Yasser Mohamed (Role 6: Evaluation & Deployment Engineer — Dev Error Check & Ablations)
python -m src.utils.experiments --author "Mohamed Yasser Mohamed" --study ablations
python -m src.utils.experiments --author "Mohamed Yasser Mohamed" --study dev_eval

Studies: lr, bs, optimizer, architecture, augmentation, class_weights, dropout,
         transfer, baselines, model_a, multiseed, dev_eval, tuning, ablations, all
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import (
    CURVES_DIR,
    DEFAULT_CONFIG_PATH,
    EXPERIMENT_LOG_PATH,
    PROJECT_ROOT,
    STUDY_DESCRIPTIONS,
    deep_merge_configs,
    load_yaml,
    project_path,
    resolve_default_author,
    resolve_raw_dir,
)
from src.train import (
    append_experiment_log,
    ensure_raw_data,
    run_multi_seed_training,
    train_single_run,
)

ALL_STUDIES: Tuple[str, ...] = (
    "lr",
    "bs",
    "optimizer",
    "architecture",
    "augmentation",
    "class_weights",
    "dropout",
    "transfer",
    "baselines",
    "model_a",
    "multiseed",
    "dev_eval",
    "tuning",
    "ablations",
    "all",
)


class RunSpec(NamedTuple):
    """One logged run: its run_id, its YAML file in configs/, and what it shows."""

    run_id: str
    config: str
    note: str


class StudySpec(NamedTuple):
    """A tuning or ablation study: its runs and, optionally, the comparison plot it saves."""

    runs: Tuple[RunSpec, ...]
    plot_title: Optional[str] = None
    plot_prefix: Optional[str] = None


CONFIG_STUDIES: Dict[str, StudySpec] = {
    "lr": StudySpec(
        (
            RunSpec("LR_1", "tuning_lr_0.001", "lr=0.001"),
            RunSpec("LR_2", "tuning_lr_0.0003", "lr=0.0003"),
            RunSpec("LR_3", "tuning_lr_0.0001", "lr=0.0001"),
        ),
        "Learning Rate Comparison",
        "learning_rate",
    ),
    "bs": StudySpec(
        (
            RunSpec("BS_1", "tuning_batch_32", "bs=32"),
            RunSpec("BS_2", "tuning_batch_64", "bs=64"),
            RunSpec("BS_3", "tuning_batch_128", "bs=128"),
        ),
        "Batch Size Comparison",
        "batch_size",
    ),
    "optimizer": StudySpec(
        (
            RunSpec("OPT_1", "tuning_optimizer_sgd", "sgd"),
            RunSpec("OPT_2", "tuning_optimizer_sgd_momentum", "sgd_momentum"),
            RunSpec("OPT_3", "tuning_optimizer_adam", "adam"),
        ),
        "Optimizer Comparison",
        "optimizer",
    ),
    "architecture": StudySpec(
        (
            RunSpec("B_units_256", "ablation_units_256", "dense_units=256"),
            RunSpec("B_units_512", "model_b_transfer", "dense_units=512 (reference)"),
            RunSpec("B_units_1024", "ablation_units_1024", "dense_units=1024"),
        ),
        "Dense Units Architecture Comparison",
        "architecture_units",
    ),
    "augmentation": StudySpec(
        (
            RunSpec("ABL_REF_MODEL_A", "model_a_custom_cnn", "Augmentation ON (Model A)"),
            RunSpec("ABL_AUG_OFF", "ablation_no_augmentation", "Augmentation OFF"),
        ),
        "Augmentation Ablation",
        "ablation_augmentation",
    ),
    "class_weights": StudySpec(
        (
            RunSpec("ABL_REF_MODEL_A", "model_a_custom_cnn", "Class Weights ON (Model A)"),
            RunSpec("ABL_CW_OFF", "ablation_no_class_weights", "Class Weights OFF"),
        ),
        "Class Weights Ablation",
        "ablation_class_weights",
    ),
    "dropout": StudySpec(
        (
            RunSpec("ABL_DROP_ON", "model_b_transfer", "Dropout 0.5 (Model B)"),
            RunSpec("ABL_DROP_OFF", "ablation_no_dropout", "Dropout 0.0"),
        ),
        "Dropout Regularization Ablation",
        "ablation_dropout",
    ),
    "transfer": StudySpec(
        (
            RunSpec("ABL_MODEL_B_FROZEN", "model_b_transfer", "Frozen ResNet-50 (Model B)"),
            RunSpec("ABL_MODEL_C_FINETUNE", "model_c_finetune", "Fine-tuned ResNet-50 (Model C)"),
        ),
        "Frozen vs Fine-Tuned Transfer Ablation",
        "ablation_transfer",
    ),
    "model_a": StudySpec((
        RunSpec("MODEL_A_CNN", "model_a_custom_cnn", "Model A Custom 4-block CNN (scratch)"),
    )),
}

TUNING_SUITE: Tuple[str, ...] = ("lr", "bs", "optimizer", "architecture")
ABLATION_SUITE: Tuple[str, ...] = ("augmentation", "class_weights", "dropout", "transfer")


def plot_comparison_curves(
    histories: Dict[str, Dict[str, list]],
    title: str,
    file_prefix: str,
    curves_dir: Path = CURVES_DIR,
) -> None:
    """Plots multi-run train/val accuracy and loss comparison figures."""
    curves_dir.mkdir(parents=True, exist_ok=True)

    for metric, metric_title, suffix in (
        ("accuracy", "Accuracy", "accuracy"),
        ("loss", "Loss", "loss"),
    ):
        plt.figure(figsize=(10, 5))
        for run_label, hist in histories.items():
            if metric in hist:
                plt.plot(hist[metric], label=f"{run_label} Train", lw=1.8)
            val_key = f"val_{metric}"
            if val_key in hist:
                plt.plot(hist[val_key], linestyle="--", label=f"{run_label} Val", lw=1.8)

        plt.title(f"{title} - {metric_title}", fontsize=13, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel(metric_title)
        plt.legend(fontsize=8)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        out_path = curves_dir / f"{file_prefix}_{suffix}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"Saved comparison plot: {out_path}")


def _trim_result(res: Dict[str, Any]) -> Dict[str, Any]:
    """Drops bulky Keras history/model objects before converting run results to DataFrame."""
    return {k: v for k, v in res.items() if k not in ("history", "model")}


def _load_run_config(
    default_cfg: Dict[str, Any],
    config_name: str,
    epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Merges configs/<config_name>.yaml onto default_cfg, with an optional epoch override."""
    cfg = deep_merge_configs(default_cfg, load_yaml(PROJECT_ROOT / "configs" / f"{config_name}.yaml"))
    if epochs_override is not None:
        cfg.setdefault("training", {})["epochs"] = epochs_override
    return cfg


def _plot_class_weight_recall(merged: pd.DataFrame, out_path: Path, top_n: int = 12) -> Path:
    """Plots per-class validation recall with vs. without class weights for the rarest classes."""
    subset = merged.head(min(top_n, len(merged))).copy()
    labels = [name.replace("___", "\n")[:34] for name in subset["class_name"].astype(str)]
    x = range(len(subset))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(10, 0.95 * len(subset)), 5.4))
    ax.bar([i - width / 2 for i in x], subset["recall_with_cw"], width=width, label="With Class Weights", color="#2e7d32")
    ax.bar([i + width / 2 for i in x], subset["recall_no_cw"], width=width, label="Without Class Weights", color="#c62828", alpha=0.85)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Validation Recall")
    ax.set_title("Effect of Balanced Class Weights on Rarest Classes (Per-Class Recall)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved per-class recall comparison chart to {out_path}")
    return out_path


def _save_class_weight_recall_table(
    per_class_paths: Dict[str, str],
    with_cw_id: str,
    without_cw_id: str,
) -> Optional[Path]:
    """Exports per-class validation recall comparison (with vs. without class weights)."""
    if with_cw_id not in per_class_paths or without_cw_id not in per_class_paths:
        return None
    with_cw = pd.read_csv(per_class_paths[with_cw_id])
    without_cw = pd.read_csv(per_class_paths[without_cw_id])
    merged = with_cw[["class_name", "support", "recall"]].merge(
        without_cw[["class_name", "recall"]],
        on="class_name",
        suffixes=("_with_cw", "_no_cw"),
    )
    merged["recall_delta"] = (merged["recall_with_cw"] - merged["recall_no_cw"]).round(4)
    merged = merged.sort_values(["support", "recall_delta"], ascending=[True, False])
    recall_cmp_path = PROJECT_ROOT / "experiments" / "class_weights_per_class_recall_comparison.csv"
    recall_cmp_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(recall_cmp_path, index=False)
    print(f"Saved per-class recall comparison to {recall_cmp_path}")
    _plot_class_weight_recall(merged, CURVES_DIR / "class_weights_per_class_recall.png")
    return recall_cmp_path


REFERENCE_CONFIG = "model_a_custom_cnn"


def _load_logged_reference_run(
    run: RunSpec,
    cfg: Dict[str, Any],
    source_run_id: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Returns the result of an earlier logged run of the same config and seed instead of retraining it.

    Used for the Model A reference of the class-weight and augmentation ablations: notebook 06 step 4
    already trains configs/model_a_custom_cnn.yaml with seed 42, and train_single_run wrote its
    per-epoch history and per-class validation table to experiments/. Training the identical run
    again would only cost GPU time. A copy of the logged row is added under the ablation's run_id,
    keeping the original author, with a note saying which run it reuses.
    """
    log_path = project_path(cfg.get("output", {}).get("experiments_log_path", "experiments/experiment_log.csv"))
    exp_name = cfg.get("experiment_name", "experiment")
    epochs_csv = log_path.parent / f"{exp_name}_seed{seed}_epochs.csv"
    per_class_csv = log_path.parent / f"{exp_name}_seed{seed}_per_class_val.csv"

    log_df = pd.read_csv(log_path) if log_path.is_file() else pd.DataFrame()
    rows = log_df[log_df["run_id"].astype(str) == source_run_id] if "run_id" in log_df.columns else log_df
    problems = []
    if rows.empty:
        problems.append(f"run_id '{source_run_id}' is not in {log_path}")
    for needed in (epochs_csv, per_class_csv):
        if not needed.is_file():
            problems.append(f"{needed} is missing")
    if not problems:
        row = rows.iloc[-1]
        if int(row["random_seed"]) != seed:
            problems.append(f"'{source_run_id}' used seed {row['random_seed']}, the ablation uses {seed}")
        for flag in ("augmentation", "class_weights"):
            if str(row[flag]).strip().lower() != "true":
                problems.append(f"'{source_run_id}' was logged with {flag}={row[flag]}, the reference needs True")
        epoch_rows = len(pd.read_csv(epochs_csv))
        if epoch_rows != int(row["epochs"]):
            problems.append(
                f"{epochs_csv} has {epoch_rows} epochs but '{source_run_id}' logged {row['epochs']}: "
                "the files belong to another run"
            )
    if problems:
        raise RuntimeError(
            "Cannot reuse the reference run: " + "; ".join(problems)
            + ". Train it first (notebook 06 step 4) or drop --reuse-reference."
        )

    history_df = pd.read_csv(epochs_csv)
    history = {
        col: history_df[col].astype(float).tolist()
        for col in ("loss", "accuracy", "val_loss", "val_accuracy")
        if col in history_df.columns
    }
    logged = {key: ("" if pd.isna(value) else value) for key, value in row.to_dict().items()}
    logged["run_id"] = run.run_id
    logged["date"] = date.today().isoformat()
    logged["notes"] = f"{run.note}; reuses run {source_run_id} (same config and seed 42, not retrained)"
    append_experiment_log(logged, log_path=log_path)
    print(f"Reusing logged run '{source_run_id}' as '{run.run_id}' (no retraining).")

    return {
        "run_id": run.run_id,
        "seed": seed,
        "model_path": "",
        "parameters": int(row["parameters"]),
        "training_time_sec": float(row["training_time_sec"]),
        "train_loss": float(row["train_loss"]),
        "train_accuracy": float(row["train_acc"]),
        "val_loss": float(row["val_loss"]),
        "val_accuracy": float(row["val_acc"]),
        "val_macro_f1": float(row["val_macro_f1"]),
        "per_class_val_csv": str(per_class_csv),
        "history": history,
        "reused_from": source_run_id,
    }


def _run_specs(
    default_cfg: Dict[str, Any],
    runs: Sequence[Tuple[RunSpec, str]],
    epochs_override: Optional[int] = None,
    isolate_checkpoints: bool = True,
    reuse_reference: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, list]]]:
    """
    Trains each (run, author) pair on the dev split; returns result rows and histories by note.
    With reuse_reference=<run_id>, the Model A reference run is read from that logged run instead.
    """
    results: List[Dict[str, Any]] = []
    histories: Dict[str, Dict[str, list]] = {}
    studies_dir = project_path("models/studies")
    for run, author in runs:
        cfg = _load_run_config(default_cfg, run.config, epochs_override)
        if reuse_reference and run.config == REFERENCE_CONFIG:
            res = _load_logged_reference_run(run, cfg, reuse_reference)
            histories[run.note] = res["history"]
            results.append(_trim_result(res))
            continue
        override_path = (studies_dir / f"{run.run_id.lower()}_{run.config}.keras") if isolate_checkpoints else None
        res = train_single_run(
            cfg,
            seed=42,
            author=author,
            run_id=run.run_id,
            notes=run.note,
            final_model_override=override_path,
        )
        histories[run.note] = res["history"]
        results.append(_trim_result(res))

    per_class_paths = {row["run_id"]: str(row["per_class_val_csv"]) for row in results}
    _save_class_weight_recall_table(per_class_paths, "ABL_REF_MODEL_A", "ABL_CW_OFF")
    return pd.DataFrame(results), histories


def run_config_study(
    study: str,
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
    isolate_checkpoints: bool = True,
    reuse_reference: Optional[str] = None,
) -> pd.DataFrame:
    """Runs every configuration of one study in CONFIG_STUDIES and saves its comparison plot."""
    spec = CONFIG_STUDIES[study]
    effective_author = resolve_default_author(study, author)
    df, histories = _run_specs(
        default_cfg,
        [(run, effective_author) for run in spec.runs],
        epochs_override,
        isolate_checkpoints=isolate_checkpoints,
        reuse_reference=reuse_reference,
    )
    if spec.plot_title and spec.plot_prefix:
        plot_comparison_curves(histories, spec.plot_title, spec.plot_prefix)
    return df


def run_model_a_study(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Trains Custom 4-block CNN (Model A) from scratch and compares it against both baselines."""
    from src.utils.baselines import run_baselines

    df = run_config_study(
        "model_a",
        default_cfg,
        author=author,
        epochs_override=epochs_override,
        isolate_checkpoints=False,
    )

    if not df.empty and "model_path" in df.columns:
        model_path = Path(str(df.iloc[0]["model_path"]))
        processed_dir = project_path(default_cfg.get("data", {}).get("processed_dir", "data/processed"))
        train_csv = processed_dir / "train.csv"
        val_csv = processed_dir / "val.csv"
        if model_path.is_file() and train_csv.is_file() and val_csv.is_file():
            run_baselines(
                train_csv=train_csv,
                eval_csv=val_csv,
                output_csv=PROJECT_ROOT / "experiments" / "baseline_comparison.csv",
                pixel_size=32,
                random_state=int(default_cfg.get("random_seed", 42)),
                model_path=model_path,
                split_label="Validation",
                plot_path=CURVES_DIR / "model_a_vs_baselines_comparison.png",
            )
    return df


def run_baselines_study(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    log_path: Path = EXPERIMENT_LOG_PATH,
    baseline_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Runs Majority-class and Logistic Regression (32x32) baselines on the dev validation split."""
    from src.utils.baselines import run_baselines
    from src.data import save_processed_splits, scan_and_catalog_dataset, split_dataset, verify_no_leakage

    effective_author = resolve_default_author("baselines", author)
    data_cfg = default_cfg.get("data", {})
    raw_dir = resolve_raw_dir(data_cfg.get("raw_dir"))
    processed_dir = project_path(data_cfg.get("processed_dir", "data/processed"))
    train_csv = processed_dir / "train.csv"
    val_csv = processed_dir / "val.csv"

    if not train_csv.is_file() or not val_csv.is_file():
        splits = data_cfg.get("splits", {"train": 0.70, "val": 0.15, "test": 0.15})
        df = scan_and_catalog_dataset(raw_dir)
        train_df, val_df, test_df = split_dataset(
            df,
            train_ratio=splits.get("train", 0.70),
            val_ratio=splits.get("val", 0.15),
            test_ratio=splits.get("test", 0.15),
            random_state=int(default_cfg.get("random_seed", 42)),
        )
        verify_no_leakage(train_df, val_df, test_df)
        save_processed_splits(train_df, val_df, test_df, processed_dir)

    baseline_out = (
        Path(baseline_csv)
        if baseline_csv is not None
        else PROJECT_ROOT / "experiments" / "baseline_comparison.csv"
    )
    baseline_plot = (
        None
        if baseline_csv is not None
        else CURVES_DIR / "baseline_comparison.png"
    )
    baseline_df = run_baselines(
        train_csv=train_csv,
        eval_csv=val_csv,
        output_csv=baseline_out,
        pixel_size=32,
        random_state=int(default_cfg.get("random_seed", 42)),
        split_label="Validation",
        plot_path=baseline_plot,
    )

    num_classes = int(data_cfg.get("num_classes", 38))
    for _, row in baseline_df.iterrows():
        model_label = str(row["model"])
        is_logreg = "Logistic" in model_label
        append_experiment_log(
            {
                "run_id": "BASELINE_LOGREG" if is_logreg else "BASELINE_MAJORITY",
                "date": date.today().isoformat(),
                "author": effective_author,
                "model": model_label,
                "learning_rate": 0.0,
                "batch_size": 0,
                "optimizer": "lbfgs" if is_logreg else "none",
                "dense_units": 0,
                "dropout_rate": 0.0,
                "augmentation": False,
                "class_weights": False,
                "epochs": 1,
                "random_seed": int(default_cfg.get("random_seed", 42)),
                "training_time_sec": 0.0,
                "parameters": (32 * 32 * 3 + 1) * num_classes if is_logreg else 0,
                "train_loss": "",
                "train_acc": "",
                "val_loss": "",
                "val_acc": round(float(row["accuracy"]), 4),
                "val_macro_f1": round(float(row["macro_f1"]), 4),
                "notes": "Development validation split baseline comparison",
            },
            log_path=log_path,
        )
    return baseline_df


def run_multiseed_study(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs 3-seed stability training (42, 123, 999) for fine-tuned Model C on the dev set."""
    effective_author = resolve_default_author("multiseed", author)
    cfg = _load_run_config(default_cfg, "model_c_finetune", epochs_override)
    return run_multi_seed_training(
        cfg,
        author=effective_author,
        notes="3-seed Model C development stability study",
    )


def run_dev_eval_study(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluates baselines and discovered checkpoints strictly on the development val split."""
    from src.evaluate import evaluate_test_set

    _ = resolve_default_author("dev_eval", author)
    data_cfg = default_cfg.get("data", {})
    output_cfg = default_cfg.get("output", {})
    processed_dir = project_path(data_cfg.get("processed_dir", "data/processed"))
    dev_eval_dir = PROJECT_ROOT / "experiments" / "dev_evaluation"

    if not (processed_dir / "train.csv").is_file() or not (processed_dir / "val.csv").is_file():
        run_baselines_study(default_cfg, author=author)

    return evaluate_test_set(
        model_path=None,
        test_csv=str(processed_dir / "val.csv"),
        train_csv=str(processed_dir / "train.csv"),
        class_names_path=str(project_path(output_cfg.get("class_names_path", "models/class_names.json"))),
        output_dir=str(dev_eval_dir),
        batch_size=int(default_cfg.get("training", {}).get("batch_size", 32)),
        target_size=tuple(data_cfg.get("image_size", [224, 224])),
        include_baselines=True,
        include_all_models=True,
        models_dir=str(project_path(output_cfg.get("final_model_path", "models/plant_disease_model.keras")).parent),
    )


def run_tuning_suite(
    default_cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    author: Optional[str] = None,
) -> pd.DataFrame:
    """Runs all one-factor-at-a-time tuning studies (LR, batch size, optimizer, architecture)."""
    frames = [
        run_config_study(study, default_cfg, author=author, epochs_override=epochs_override)
        for study in TUNING_SUITE
    ]
    return pd.concat(frames, ignore_index=True)


def run_ablation_suite(
    default_cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    author: Optional[str] = None,
    reuse_reference: Optional[str] = None,
) -> pd.DataFrame:
    """Runs all four controlled ablations, training each distinct config once, and saves a summary."""
    runs: Dict[str, Tuple[RunSpec, str]] = {}
    for study in ABLATION_SUITE:
        for run in CONFIG_STUDIES[study].runs:
            runs.setdefault(run.config, (run, resolve_default_author(study, author)))
    summary_df, _ = _run_specs(
        default_cfg, list(runs.values()), epochs_override, reuse_reference=reuse_reference
    )

    out_csv = PROJECT_ROOT / "experiments" / "ablation_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
    print(f"Saved ablation summary to {out_csv}")
    return summary_df


def run_study(
    study: str,
    author: Optional[str] = None,
    base_config_path: Path = DEFAULT_CONFIG_PATH,
    epochs_override: Optional[int] = None,
    data_dir: Optional[str] = None,
    data_zip: Optional[str] = None,
    reuse_reference: Optional[str] = None,
) -> Any:
    """Dispatches a named development study under the requesting team member's name."""
    default_cfg = load_yaml(project_path(base_config_path))
    data_section = default_cfg.setdefault("data", {})
    if data_dir:
        if str(data_dir).lower().endswith(".zip"):
            data_section["zip_path"] = str(data_dir)
        else:
            data_section["raw_dir"] = str(data_dir)
    if data_zip:
        data_section["zip_path"] = str(data_zip)
    ensure_raw_data(default_cfg)
    if study not in ALL_STUDIES:
        raise ValueError(f"Unknown study '{study}'. Choose from: {', '.join(ALL_STUDIES)}")
    print(f"Running study '{study}' ({STUDY_DESCRIPTIONS.get(study, study)})")

    options = {"author": author, "epochs_override": epochs_override}
    if study == "all":
        return {
            "baselines": run_baselines_study(default_cfg, author=author),
            "tuning": run_tuning_suite(default_cfg, **options),
            "ablations": run_ablation_suite(default_cfg, **options),
        }
    if study == "baselines":
        return run_baselines_study(default_cfg, author=author)
    if study == "dev_eval":
        return run_dev_eval_study(default_cfg, author=author)

    composite_studies = {
        "model_a": run_model_a_study,
        "multiseed": run_multiseed_study,
        "tuning": run_tuning_suite,
        "ablations": run_ablation_suite,
    }
    if reuse_reference and study not in ("augmentation", "class_weights", "ablations"):
        raise ValueError("--reuse-reference applies only to the augmentation, class_weights and ablations studies.")
    if study == "ablations":
        return run_ablation_suite(default_cfg, reuse_reference=reuse_reference, **options)
    if study in composite_studies:
        return composite_studies[study](default_cfg, **options)
    return run_config_study(study, default_cfg, reuse_reference=reuse_reference, **options)


def _build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI parser supporting --author and --study per team member."""
    parser = argparse.ArgumentParser(
        description="Run PlantVillage development-set experiments per team member (--author / --study)."
    )
    parser.add_argument(
        "--author",
        type=str,
        default=None,
        help="Team member name logged in experiments/experiment_log.csv (defaults to study owner).",
    )
    parser.add_argument(
        "--study",
        choices=list(ALL_STUDIES),
        default="all",
        help="Development study or suite to run.",
    )
    parser.add_argument(
        "--base-config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Base YAML config path.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override (e.g., 2 for quick validation runs).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Override raw dataset directory (or pass a .zip archive path).",
    )
    parser.add_argument(
        "--data-zip",
        type=str,
        default=None,
        help="Path to local PlantVillage/Mendeley .zip archive (e.g. Plant_leaf_diseases_dataset_with_augmentation.zip).",
    )
    parser.add_argument(
        "--reuse-reference",
        type=str,
        default=None,
        metavar="RUN_ID",
        help=(
            "augmentation / class_weights / ablations only: take the Model A reference (configs/model_a_custom_cnn.yaml, "
            "seed 42) from this already-logged run, e.g. A_custom_cnn_final, instead of training it again. "
            "Pass the same --epochs that run used."
        ),
    )
    return parser


def main() -> None:
    """CLI entry point for running development studies by author and study name."""
    parser = _build_arg_parser()
    args = parser.parse_args()
    run_study(
        study=args.study,
        author=args.author,
        base_config_path=args.base_config,
        epochs_override=args.epochs,
        data_dir=args.data_dir,
        data_zip=args.data_zip,
        reuse_reference=args.reuse_reference,
    )


if __name__ == "__main__":
    main()
