"""
src/run_experiments.py
Primary Owner: Shahd Emad Eldeen Mossad (24100568) — Role 5: Experimentation Engineer
Work Package: Hyperparameter tuning runner (LR, batch size, optimizer), comparison curves,
and experiment tracking.
Contributors: Adham Mohamed Waheed (24100500) — augmentation & class-weight ablations;
              Nouran Reda Moustafa (24100658) — architecture width, dropout & fine-tuning ablations.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import train_single_run


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _merge_config(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merges override dictionary onto base config."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_config(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def plot_comparison_curves(
    histories: Dict[str, Dict[str, list]],
    title: str,
    file_prefix: str,
    curves_dir: Path = Path("experiments/curves")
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


def run_tuning_suite(
    base_cfg: Dict[str, Any],
    epochs_override: int | None = None,
    author: str = "Shahd Emad Eldeen Mossad"
) -> pd.DataFrame:
    """Runs one-factor-at-a-time hyperparameter tuning (LR, batch size, optimizer, dense units)."""
    ref = copy.deepcopy(base_cfg)
    if epochs_override is not None:
        ref.setdefault("training", {})["epochs"] = epochs_override

    results: List[Dict[str, Any]] = []

    # 1. Learning rate sweep (fixed batch_size=64, optimizer=adam)
    lr_histories: Dict[str, Dict[str, list]] = {}
    for idx, lr in enumerate((0.001, 0.0003, 0.0001), start=1):
        cfg = copy.deepcopy(ref)
        cfg["experiment_name"] = f"tune_lr_{lr}"
        cfg["training"]["learning_rate"] = lr
        cfg["training"]["batch_size"] = 64
        cfg["training"]["optimizer"] = "adam"
        res = train_single_run(cfg, seed=42, author=author, run_id=f"LR_{idx}", notes=f"LR sweep lr={lr}")
        lr_histories[f"lr={lr}"] = res["history"]
        results.append({k: v for k, v in res.items() if k not in ("history", "model")})
    plot_comparison_curves(lr_histories, "Learning Rate Comparison", "learning_rate")

    # 2. Batch size sweep (fixed lr=0.001, optimizer=adam)
    bs_histories: Dict[str, Dict[str, list]] = {}
    for idx, bs in enumerate((32, 64, 128), start=1):
        cfg = copy.deepcopy(ref)
        cfg["experiment_name"] = f"tune_bs_{bs}"
        cfg["training"]["learning_rate"] = 0.001
        cfg["training"]["batch_size"] = bs
        cfg["training"]["optimizer"] = "adam"
        res = train_single_run(cfg, seed=42, author=author, run_id=f"BS_{idx}", notes=f"Batch size sweep bs={bs}")
        bs_histories[f"bs={bs}"] = res["history"]
        results.append({k: v for k, v in res.items() if k not in ("history", "model")})
    plot_comparison_curves(bs_histories, "Batch Size Comparison", "batch_size")

    # 3. Optimizer comparison (fixed lr=0.001, batch_size=32)
    opt_histories: Dict[str, Dict[str, list]] = {}
    for idx, opt in enumerate(("sgd", "sgd_momentum", "adam"), start=1):
        cfg = copy.deepcopy(ref)
        cfg["experiment_name"] = f"tune_opt_{opt}"
        cfg["training"]["learning_rate"] = 0.001
        cfg["training"]["batch_size"] = 32
        cfg["training"]["optimizer"] = opt
        res = train_single_run(cfg, seed=42, author=author, run_id=f"OPT_{idx}", notes=f"Optimizer sweep opt={opt}")
        opt_histories[opt] = res["history"]
        results.append({k: v for k, v in res.items() if k not in ("history", "model")})
    plot_comparison_curves(opt_histories, "Optimizer Comparison", "optimizer")

    # 4. Architecture factor sweep: dense_units in {256, 512, 1024}
    units_histories: Dict[str, Dict[str, list]] = {}
    for idx, units in enumerate((256, 512, 1024), start=1):
        cfg = copy.deepcopy(ref)
        cfg["experiment_name"] = f"tune_units_{units}"
        cfg["model"]["dense_units"] = units
        res = train_single_run(
            cfg, seed=42, author="Nouran Reda Moustafa",
            run_id=f"ARCH_UNITS_{idx}", notes=f"Architecture sweep dense_units={units}",
        )
        units_histories[f"units={units}"] = res["history"]
        results.append({k: v for k, v in res.items() if k not in ("history", "model")})
    plot_comparison_curves(units_histories, "Dense Units Architecture Comparison", "architecture_units")

    return pd.DataFrame(results)


def run_ablation_suite(
    default_cfg: Dict[str, Any],
    epochs_override: int | None = None
) -> pd.DataFrame:
    """
    Runs the four required controlled ablations:
    1. With vs without data augmentation
    2. With vs without class weights
    3. With vs without Dropout (0.5 vs 0.0)
    4. Frozen transfer base (Model B) vs Fine-tuned base (Model C)
    """
    configs_dir = Path("configs")
    ablation_specs = [
        ("ABL_REF_MODEL_A", "configs/model_a_custom_cnn.yaml", "Khaled Mohamed Ahmed", "Ablation reference: Model A with aug + class weights"),
        ("ABL_AUG_OFF", "configs/ablation_no_augmentation.yaml", "Adham Mohamed Waheed", "Ablation: no augmentation"),
        ("ABL_CW_OFF", "configs/ablation_no_class_weights.yaml", "Adham Mohamed Waheed", "Ablation: no class weights"),
        ("ABL_DROP_OFF", "configs/ablation_no_dropout.yaml", "Nouran Reda Moustafa", "Ablation: no dropout (p=0.0)"),
        ("ABL_MODEL_B_FROZEN", "configs/model_b_transfer.yaml", "Nouran Reda Moustafa", "Ablation: frozen ResNet50 base"),
        ("ABL_MODEL_C_FINETUNE", "configs/model_c_finetune.yaml", "Nouran Reda Moustafa", "Ablation: fine-tuned ResNet50"),
    ]

    results: List[Dict[str, Any]] = []
    per_class_paths: Dict[str, str] = {}
    for run_id, cfg_path, author, note in ablation_specs:
        path = Path(cfg_path)
        cfg = _merge_config(default_cfg, _load_yaml(path)) if path.is_file() else copy.deepcopy(default_cfg)
        if epochs_override is not None:
            cfg.setdefault("training", {})["epochs"] = epochs_override
        res = train_single_run(cfg, seed=42, author=author, run_id=run_id, notes=note)
        if res.get("per_class_val_csv"):
            per_class_paths[run_id] = str(res["per_class_val_csv"])
        results.append({k: v for k, v in res.items() if k not in ("history", "model")})

    if "ABL_REF_MODEL_A" in per_class_paths and "ABL_CW_OFF" in per_class_paths:
        with_cw = pd.read_csv(per_class_paths["ABL_REF_MODEL_A"])
        without_cw = pd.read_csv(per_class_paths["ABL_CW_OFF"])
        merged = with_cw[["class_name", "support", "recall"]].merge(
            without_cw[["class_name", "recall"]],
            on="class_name",
            suffixes=("_with_cw", "_no_cw"),
        )
        merged["recall_delta"] = (merged["recall_with_cw"] - merged["recall_no_cw"]).round(4)
        merged = merged.sort_values(["support", "recall_delta"], ascending=[True, False])
        recall_cmp_path = Path("experiments/class_weights_per_class_recall_comparison.csv")
        merged.to_csv(recall_cmp_path, index=False)
        print(f"Saved per-class recall comparison to {recall_cmp_path}")

    summary_df = pd.DataFrame(results)
    out_csv = Path("experiments/ablation_summary.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
    print(f"Saved ablation summary to {out_csv}")
    return summary_df


def main() -> None:
    """CLI entry point for running tuning and ablation suites."""
    parser = argparse.ArgumentParser(description="Run systematic tuning and ablation studies")
    parser.add_argument("--suite", choices=["tuning", "ablations", "all"], default="all")
    parser.add_argument("--base-config", type=Path, default=Path("configs/default_config.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override (e.g. 2 for smoke-test)")
    args = parser.parse_args()

    default_cfg = _load_yaml(args.base_config)
    model_a_path = Path("configs/model_a_custom_cnn.yaml")
    tuning_base = _merge_config(default_cfg, _load_yaml(model_a_path)) if model_a_path.is_file() else default_cfg

    if args.suite in ("tuning", "all"):
        run_tuning_suite(tuning_base, epochs_override=args.epochs)
    if args.suite in ("ablations", "all"):
        run_ablation_suite(default_cfg, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
