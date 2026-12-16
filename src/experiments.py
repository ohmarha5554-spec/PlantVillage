r"""
src/experiments.py
Primary Owner: Shahd Emad Eldeen Mossad (24100568) — Role 5: Experimentation Engineer
Coordinator: Omar Hany Adel (24100597) — Role 1: Tech Lead

All runs use the DEVELOPMENT set (train/val splits) only and are logged in experiments/experiment_log.csv

Omar Hany Adel (Role 1: Tech Lead — 3-seed Model C final development stability)

Adham Mohamed Waheed (Role 2: Data Engineer — Augmentation & Class-Weight ablations)
python src\experiments.py --author "Adham Mohamed Waheed" --study augmentation
python src\experiments.py --author "Adham Mohamed Waheed" --study class_weights
python src\experiments.py --author "Adham Mohamed Waheed" --study multiseed

Khaled Mohamed Ahmed (Role 3: Baseline & Analysis Engineer — Baselines & Model A CNN)
python src\experiments.py --author "Khaled Mohamed Ahmed" --study baselines
python src\experiments.py --author "Khaled Mohamed Ahmed" --study model_a

Nouran Reda Moustafa (Role 4: Model Architect — Width, Dropout & Transfer ablations)
python src\experiments.py --author "Nouran Reda Moustafa" --study architecture
python src\experiments.py --author "Nouran Reda Moustafa" --study dropout
python src\experiments.py --author "Nouran Reda Moustafa" --study transfer

Shahd Emad Eldeen Mossad (Role 5: Experimentation Engineer — 1-Factor Tuning Studies)
python src\experiments.py --author "Shahd Emad Eldeen Mossad" --study lr
python src\experiments.py --author "Shahd Emad Eldeen Mossad" --study bs
python src\experiments.py --author "Shahd Emad Eldeen Mossad" --study optimizer

Mohamed Yasser Mohamed (Role 6: Evaluation & Deployment Engineer — Dev Error Check & Ablations)
python src\experiments.py --author "Mohamed Yasser Mohamed" --study ablations
python src\experiments.py --author "Mohamed Yasser Mohamed" --study dev_eval

Studies: lr, bs, optimizer, architecture, augmentation, class_weights, dropout,
         transfer, baselines, model_a, multiseed, dev_eval, tuning, ablations, all
"""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CURVES_DIR,
    DEFAULT_CONFIG_PATH,    EXPERIMENT_LOG_PATH,
    STUDY_DESCRIPTIONS,
    deep_merge_configs,
    load_yaml,
    resolve_default_author,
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


def _prepare_cfg_from_path(
    default_cfg: Dict[str, Any],
    cfg_path: str,
    epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Loads a YAML override file onto default_cfg with an optional epoch override."""
    path = Path(cfg_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    cfg = deep_merge_configs(default_cfg, load_yaml(path)) if path.is_file() else copy.deepcopy(default_cfg)
    if epochs_override is not None:
        cfg.setdefault("training", {})["epochs"] = epochs_override
    return cfg


def _run_param_sweep(
    base_cfg: Dict[str, Any],
    author: str,
    study_title: str,
    file_prefix: str,
    run_prefix: str,
    variants: Sequence[Tuple[str, Dict[str, Dict[str, Any]], str]],
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Executes a 1-factor hyperparameter sweep, logs each trial, and saves comparison curves."""
    ref = copy.deepcopy(base_cfg)
    if epochs_override is not None:
        ref.setdefault("training", {})["epochs"] = epochs_override

    results: List[Dict[str, Any]] = []
    histories: Dict[str, Dict[str, list]] = {}
    for idx, (label, patch, note) in enumerate(variants, start=1):
        cfg = deep_merge_configs(ref, patch)
        cfg["experiment_name"] = f"tune_{file_prefix}_{label.replace('=', '_')}"
        res = train_single_run(cfg, seed=42, author=author, run_id=f"{run_prefix}_{idx}", notes=note)
        histories[label] = res["history"]
        results.append(_trim_result(res))

    plot_comparison_curves(histories, study_title, file_prefix)
    return pd.DataFrame(results)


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
    return recall_cmp_path


def _run_config_specs(
    default_cfg: Dict[str, Any],
    specs: Iterable[Tuple[str, str, str, str]],
    author_override: Optional[str] = None,
    epochs_override: Optional[int] = None,
    plot_prefix: Optional[Tuple[str, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Runs a list of (run_id, config_path, default_author, note) specs on the dev split."""
    results: List[Dict[str, Any]] = []
    per_class_paths: Dict[str, str] = {}
    histories: Dict[str, Dict[str, list]] = {}

    for run_id, cfg_path, default_author, note in specs:
        cfg = _prepare_cfg_from_path(default_cfg, cfg_path, epochs_override=epochs_override)
        author = author_override.strip() if author_override and author_override.strip() else default_author
        res = train_single_run(cfg, seed=42, author=author, run_id=run_id, notes=note)
        if res.get("per_class_val_csv"):
            per_class_paths[run_id] = str(res["per_class_val_csv"])
        histories[run_id] = res["history"]
        results.append(_trim_result(res))

    if plot_prefix is not None and histories:
        title, prefix = plot_prefix
        plot_comparison_curves(histories, title, prefix)

    return pd.DataFrame(results), per_class_paths


def run_lr_study(
    base_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Runs the 3-value learning rate sweep (0.001, 0.0003, 0.0001) with Adam and batch size 64."""
    effective_author = resolve_default_author("lr", author)
    variants = [
        (
            f"lr={lr}",
            {"training": {"learning_rate": lr, "batch_size": 64, "optimizer": "adam"}},
            f"LR sweep lr={lr}",
        )
        for lr in (0.001, 0.0003, 0.0001)
    ]
    return _run_param_sweep(
        base_cfg=base_cfg,
        author=effective_author,
        study_title="Learning Rate Comparison",
        file_prefix="learning_rate",
        run_prefix="LR",
        variants=variants,
        epochs_override=epochs_override,
    )


def run_bs_study(
    base_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Runs the 3-value batch size sweep (32, 64, 128) with lr=0.001 and Adam."""
    effective_author = resolve_default_author("bs", author)
    variants = [
        (
            f"bs={bs}",
            {"training": {"learning_rate": 0.001, "batch_size": bs, "optimizer": "adam"}},
            f"Batch size sweep bs={bs}",
        )
        for bs in (32, 64, 128)
    ]
    return _run_param_sweep(
        base_cfg=base_cfg,
        author=effective_author,
        study_title="Batch Size Comparison",
        file_prefix="batch_size",
        run_prefix="BS",
        variants=variants,
        epochs_override=epochs_override,
    )


def run_optimizer_study(
    base_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Compares SGD, SGD+Momentum, and Adam at lr=0.001 and batch size 32."""
    effective_author = resolve_default_author("optimizer", author)
    variants = [
        (
            opt,
            {"training": {"learning_rate": 0.001, "batch_size": 32, "optimizer": opt}},
            f"Optimizer sweep opt={opt}",
        )
        for opt in ("sgd", "sgd_momentum", "adam")
    ]
    return _run_param_sweep(
        base_cfg=base_cfg,
        author=effective_author,
        study_title="Optimizer Comparison",
        file_prefix="optimizer",
        run_prefix="OPT",
        variants=variants,
        epochs_override=epochs_override,
    )


def run_architecture_study(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Sweeps dense classifier width (256, 512, 1024 units) on frozen ResNet-50."""
    effective_author = resolve_default_author("architecture", author)
    specs = [
        ("B_units_256", "configs/ablation_units_256.yaml", effective_author, "Architecture width ablation dense_units=256"),
        ("B_units_512", "configs/model_b_transfer.yaml", effective_author, "Architecture width reference dense_units=512"),
        ("B_units_1024", "configs/ablation_units_1024.yaml", effective_author, "Architecture width ablation dense_units=1024"),
    ]
    df, _ = _run_config_specs(
        default_cfg,
        specs,
        author_override=effective_author,
        epochs_override=epochs_override,
        plot_prefix=("Dense Units Architecture Comparison", "architecture_units"),
    )
    return df


def run_augmentation_ablation(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Runs Ablation 1: with vs. without training data augmentation on the dev set."""
    effective_author = resolve_default_author("augmentation", author)
    specs = [
        ("ABL_REF_MODEL_A", "configs/model_a_custom_cnn.yaml", effective_author, "Ablation reference: Model A with augmentation"),
        ("ABL_AUG_OFF", "configs/ablation_no_augmentation.yaml", effective_author, "Ablation: no data augmentation"),
    ]
    df, _ = _run_config_specs(default_cfg, specs, author_override=effective_author, epochs_override=epochs_override)
    return df


def run_class_weights_ablation(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Runs Ablation 2: with vs. without class weights and exports per-class recall deltas."""
    effective_author = resolve_default_author("class_weights", author)
    specs = [
        ("ABL_REF_MODEL_A", "configs/model_a_custom_cnn.yaml", effective_author, "Ablation reference: Model A with class weights"),
        ("ABL_CW_OFF", "configs/ablation_no_class_weights.yaml", effective_author, "Ablation: no class weights"),
    ]
    df, per_class_paths = _run_config_specs(
        default_cfg,
        specs,
        author_override=effective_author,
        epochs_override=epochs_override,
    )
    _save_class_weight_recall_table(per_class_paths, "ABL_REF_MODEL_A", "ABL_CW_OFF")
    return df


def run_dropout_ablation(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Runs Ablation 3: Dropout=0.5 vs. Dropout=0.0 on frozen ResNet-50."""
    effective_author = resolve_default_author("dropout", author)
    specs = [
        ("ABL_DROP_ON", "configs/model_b_transfer.yaml", effective_author, "Ablation reference: Model B with dropout=0.5"),
        ("ABL_DROP_OFF", "configs/ablation_no_dropout.yaml", effective_author, "Ablation: no dropout (p=0.0)"),
    ]
    df, _ = _run_config_specs(default_cfg, specs, author_override=effective_author, epochs_override=epochs_override)
    return df


def run_transfer_ablation(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Runs Ablation 4: Frozen ResNet-50 (Model B) vs. Fine-tuned top-25 ResNet-50 (Model C)."""
    effective_author = resolve_default_author("transfer", author)
    specs = [
        ("ABL_MODEL_B_FROZEN", "configs/model_b_transfer.yaml", effective_author, "Ablation: frozen ResNet50 base"),
        ("ABL_MODEL_C_FINETUNE", "configs/model_c_finetune.yaml", effective_author, "Ablation: fine-tuned top-25 ResNet50"),
    ]
    df, _ = _run_config_specs(default_cfg, specs, author_override=effective_author, epochs_override=epochs_override)
    return df


def run_model_a_study(
    default_cfg: Dict[str, Any],
    author: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> pd.DataFrame:
    """Trains Custom 4-block CNN (Model A) from scratch and compares it against both baselines."""
    from src.baselines import run_baselines

    effective_author = resolve_default_author("model_a", author)
    specs = [
        ("MODEL_A_CNN", "configs/model_a_custom_cnn.yaml", effective_author, "Model A Custom 4-block CNN (scratch)"),
    ]
    df, _ = _run_config_specs(default_cfg, specs, author_override=effective_author, epochs_override=epochs_override)

    if not df.empty and "model_path" in df.columns:
        model_path = Path(str(df.iloc[0]["model_path"]))
        processed_dir = Path(default_cfg.get("data", {}).get("processed_dir", "data/processed"))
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
    from src.baselines import run_baselines
    from src.data import save_processed_splits, scan_and_catalog_dataset, split_dataset, verify_no_leakage

    effective_author = resolve_default_author("baselines", author)
    data_cfg = default_cfg.get("data", {})
    raw_dir = Path(data_cfg.get("raw_dir", "data/raw/plantvillage"))
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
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
    cfg = _prepare_cfg_from_path(default_cfg, "configs/model_c_finetune.yaml", epochs_override=epochs_override)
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
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    dev_eval_dir = PROJECT_ROOT / "experiments" / "dev_evaluation"

    if not (processed_dir / "train.csv").is_file() or not (processed_dir / "val.csv").is_file():
        run_baselines_study(default_cfg, author=author)

    return evaluate_test_set(
        model_path=None,
        test_csv=str(processed_dir / "val.csv"),
        train_csv=str(processed_dir / "train.csv"),
        class_names_path=str(output_cfg.get("class_names_path", "models/class_names.json")),
        output_dir=str(dev_eval_dir),
        batch_size=int(default_cfg.get("training", {}).get("batch_size", 32)),
        target_size=tuple(data_cfg.get("image_size", [224, 224])),
        include_baselines=True,
        include_all_models=True,
        models_dir=str(Path(output_cfg.get("final_model_path", "models/plant_disease_model.keras")).parent),
    )


def run_tuning_suite(
    base_cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    author: Optional[str] = None,
) -> pd.DataFrame:
    """Runs all one-factor-at-a-time tuning studies (LR, batch size, optimizer, architecture)."""
    frames = [
        run_lr_study(base_cfg, author=author, epochs_override=epochs_override),
        run_bs_study(base_cfg, author=author, epochs_override=epochs_override),
        run_optimizer_study(base_cfg, author=author, epochs_override=epochs_override),
        run_architecture_study(base_cfg, author=author or "Nouran Reda Moustafa", epochs_override=epochs_override),
    ]
    return pd.concat(frames, ignore_index=True)


def run_ablation_suite(
    default_cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    author: Optional[str] = None,
) -> pd.DataFrame:
    """Runs all four controlled ablations and saves summary & class-weight recall tables."""
    ablation_specs = [
        ("ABL_REF_MODEL_A", "configs/model_a_custom_cnn.yaml", "Khaled Mohamed Ahmed", "Ablation reference: Model A with aug + class weights"),
        ("ABL_AUG_OFF", "configs/ablation_no_augmentation.yaml", "Adham Mohamed Waheed", "Ablation: no augmentation"),
        ("ABL_CW_OFF", "configs/ablation_no_class_weights.yaml", "Adham Mohamed Waheed", "Ablation: no class weights"),
        ("ABL_DROP_OFF", "configs/ablation_no_dropout.yaml", "Nouran Reda Moustafa", "Ablation: no dropout (p=0.0)"),
        ("ABL_MODEL_B_FROZEN", "configs/model_b_transfer.yaml", "Nouran Reda Moustafa", "Ablation: frozen ResNet50 base"),
        ("ABL_MODEL_C_FINETUNE", "configs/model_c_finetune.yaml", "Nouran Reda Moustafa", "Ablation: fine-tuned ResNet50"),
    ]
    summary_df, per_class_paths = _run_config_specs(
        default_cfg,
        ablation_specs,
        author_override=author,
        epochs_override=epochs_override,
    )
    _save_class_weight_recall_table(per_class_paths, "ABL_REF_MODEL_A", "ABL_CW_OFF")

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
    smoke_test: bool = False,
    data_dir: Optional[str] = None,
    data_zip: Optional[str] = None,
) -> Any:
    """Dispatches a named development study under the requesting team member's name."""
    default_cfg = load_yaml(Path(base_config_path))
    data_section = default_cfg.setdefault("data", {})
    if data_dir:
        if str(data_dir).lower().endswith(".zip"):
            data_section["zip_path"] = str(data_dir)
        else:
            data_section["raw_dir"] = str(data_dir)
    if data_zip:
        data_section["zip_path"] = str(data_zip)
    ensure_raw_data(default_cfg, smoke_test=smoke_test)
    model_a_path = PROJECT_ROOT / "configs" / "model_a_custom_cnn.yaml"
    tuning_base = (
        deep_merge_configs(default_cfg, load_yaml(model_a_path))
        if model_a_path.is_file()
        else copy.deepcopy(default_cfg)
    )
    effective_author = resolve_default_author(study, author)

    dispatch = {
        "lr": lambda: run_lr_study(tuning_base, author=effective_author, epochs_override=epochs_override),
        "bs": lambda: run_bs_study(tuning_base, author=effective_author, epochs_override=epochs_override),
        "optimizer": lambda: run_optimizer_study(tuning_base, author=effective_author, epochs_override=epochs_override),
        "architecture": lambda: run_architecture_study(default_cfg, author=effective_author, epochs_override=epochs_override),
        "augmentation": lambda: run_augmentation_ablation(default_cfg, author=effective_author, epochs_override=epochs_override),
        "class_weights": lambda: run_class_weights_ablation(default_cfg, author=effective_author, epochs_override=epochs_override),
        "dropout": lambda: run_dropout_ablation(default_cfg, author=effective_author, epochs_override=epochs_override),
        "transfer": lambda: run_transfer_ablation(default_cfg, author=effective_author, epochs_override=epochs_override),
        "baselines": lambda: run_baselines_study(default_cfg, author=effective_author),
        "model_a": lambda: run_model_a_study(default_cfg, author=effective_author, epochs_override=epochs_override),
        "multiseed": lambda: run_multiseed_study(default_cfg, author=effective_author, epochs_override=epochs_override),
        "dev_eval": lambda: run_dev_eval_study(default_cfg, author=effective_author),
        "tuning": lambda: run_tuning_suite(tuning_base, epochs_override=epochs_override, author=author),
        "ablations": lambda: run_ablation_suite(default_cfg, epochs_override=epochs_override, author=author),
    }

    if study == "all":
        return {
            "baselines": run_baselines_study(default_cfg, author=author),
            "tuning": run_tuning_suite(tuning_base, epochs_override=epochs_override, author=author),
            "ablations": run_ablation_suite(default_cfg, epochs_override=epochs_override, author=author),
        }

    if study not in dispatch:
        raise ValueError(f"Unknown study '{study}'. Choose from: {', '.join(ALL_STUDIES)}")

    print(f"Running study '{study}' ({STUDY_DESCRIPTIONS.get(study, study)}) | Author: {effective_author}")
    return dispatch[study]()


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
        default=Path("configs/default_config.yaml"),
        help="Base YAML config path.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override (e.g., 2 for quick validation runs).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Generate synthetic smoke-test images if raw_dir is empty.",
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
        smoke_test=args.smoke_test,
        data_dir=args.data_dir,
        data_zip=args.data_zip,
    )


if __name__ == "__main__":
    main()
