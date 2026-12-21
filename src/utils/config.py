"""
src/utils/config.py
Owner: Omar Hany Adel (24100597) — Role 1: Tech Lead
Work Package: Centralized project paths, YAML configuration loading/merging,
team ownership metadata, and development-study defaults shared by src.train
and src.utils.experiments.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.yaml"
EXPERIMENT_LOG_PATH = PROJECT_ROOT / "experiments" / "experiment_log.csv"
CURVES_DIR = PROJECT_ROOT / "experiments" / "curves"


def project_path(path: "str | Path") -> Path:
    """
    Resolves a path from a config file or CLI flag against the repository root, so the
    entry points write to the same folders whatever directory they are started from.
    Absolute paths are returned unchanged.
    """
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


TEAM_MEMBERS: List[Dict[str, Any]] = [
    {
        "name": "Omar Hany Adel",
        "student_id": "24100597",
        "role": "Tech Lead",
        "studies": ["multiseed"],
    },
    {
        "name": "Adham Mohamed Waheed",
        "student_id": "24100500",
        "role": "Data Engineer",
        "studies": ["augmentation", "class_weights"],
    },
    {
        "name": "Khaled Mohamed Ahmed",
        "student_id": "24100541",
        "role": "Baseline & Analysis Engineer",
        "studies": ["baselines", "model_a"],
    },
    {
        "name": "Nouran Reda Moustafa",
        "student_id": "24100658",
        "role": "Model Architect",
        "studies": ["architecture", "dropout", "transfer"],
    },
    {
        "name": "Shahd Emad Eldeen Mossad",
        "student_id": "24100568",
        "role": "Experimentation Engineer",
        "studies": ["lr", "bs", "optimizer", "tuning"],
    },
    {
        "name": "Mohamed Yasser Mohamed",
        "student_id": "24100631",
        "role": "Evaluation & Deployment Engineer",
        "studies": ["ablations", "dev_eval"],
    },
]

STUDY_OWNERS: Dict[str, str] = {
    study: member["name"]
    for member in TEAM_MEMBERS
    for study in member["studies"]
}
STUDY_OWNERS["all"] = "Omar Hany Adel"

STUDY_DESCRIPTIONS: Dict[str, str] = {
    "lr": "Learning-rate 1-factor tuning sweep (0.001, 0.0003, 0.0001)",
    "bs": "Batch-size 1-factor tuning sweep (32, 64, 128)",
    "optimizer": "Optimizer 1-factor comparison (SGD, SGD+Momentum, Adam)",
    "architecture": "Classifier dense-width sweep (256, 512, 1024 units)",
    "augmentation": "Ablation 1: Data augmentation ON vs OFF",
    "class_weights": "Ablation 2: Balanced class weights ON vs OFF + per-class recall table",
    "dropout": "Ablation 3: Dropout 0.5 vs 0.0 regularization study",
    "transfer": "Ablation 4: Frozen ResNet-50 (Model B) vs Fine-tuned top-25 ResNet-50 (Model C)",
    "baselines": "Majority-class & Logistic Regression (32x32) baselines on dev validation split",
    "model_a": "Custom 4-block CNN (Model A) trained from scratch on dev split",
    "multiseed": "Final Model C (fine-tuned ResNet-50) 3-seed development stability run (42, 123, 999)",
    "dev_eval": "Validation-split confusion matrix, OvR ROC-AUC & >=20 error-analysis dry run",
    "tuning": "All 1-factor tuning studies (lr, bs, optimizer, architecture)",
    "ablations": "All 4 controlled ablations (augmentation, class_weights, dropout, transfer)",
    "all": "Complete development experiment suite (baselines, tuning, ablations)",
}


def load_yaml(path: Path) -> Dict[str, Any]:
    """Loads a YAML file into a dictionary, returning an empty dict if empty."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def deep_merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merges override configuration values onto a base configuration dictionary."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_configs(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_experiment_config(
    config_path: Path,
    default_config_path: Path = DEFAULT_CONFIG_PATH,
) -> Dict[str, Any]:
    """Loads an experiment YAML file and deep-merges it onto default_config.yaml."""
    override_cfg = load_yaml(Path(config_path))
    resolved_cfg = Path(config_path).resolve()
    resolved_default = Path(default_config_path).resolve()
    if resolved_default.is_file() and resolved_cfg != resolved_default:
        default_cfg = load_yaml(resolved_default)
        return deep_merge_configs(default_cfg, override_cfg)
    return override_cfg


def resolve_default_author(study: str, author: Optional[str] = None) -> str:
    """Returns the explicit author if given, or the assigned PlantVillage team owner for a study."""
    if author and author.strip():
        return author.strip()
    return STUDY_OWNERS.get(study, "Omar Hany Adel")
