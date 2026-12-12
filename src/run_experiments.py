"""
src/run_experiments.py
Primary Owner: Shahd Emad Eldeen Mossad (24100568) — Role 5: Experimentation Engineer
Work Package: Backward-compatible `--suite` entry point delegating all study execution
to src.experiments (which also exposes per-member `--author` and `--study` flags).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CONFIG_PATH
from src.experiments import (
    plot_comparison_curves,
    run_ablation_suite,
    run_study,
    run_tuning_suite,
)


def main() -> None:
    """CLI entry point for running tuning and ablation suites."""
    parser = argparse.ArgumentParser(description="Run systematic tuning and ablation suites")
    parser.add_argument("--suite", choices=["tuning", "ablations", "all"], default="all")
    parser.add_argument("--author", type=str, default=None, help="Optional author override for experiment_log.csv")
    parser.add_argument("--base-config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override (e.g. 2 for smoke-test)")
    parser.add_argument("--smoke-test", action="store_true", help="Generate smoke-test images if raw_dir is empty")
    args = parser.parse_args()

    run_study(
        study=args.suite,
        author=args.author,
        base_config_path=args.base_config,
        epochs_override=args.epochs,
        smoke_test=args.smoke_test,
    )


__all__ = [
    "plot_comparison_curves",
    "run_ablation_suite",
    "run_tuning_suite",
    "main",
]


if __name__ == "__main__":
    main()
