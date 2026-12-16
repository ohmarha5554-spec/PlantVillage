# Experiment Logs and Visualization Curves
**Primary Owner:** Shahd Emad Eldeen Mossad (`24100568`) — *Role 5: Experimentation Engineer*  
**Contributors:** Omar Hany Adel (`24100597` — Final results table & 3-seed runs), Nouran Reda Moustafa (`24100658` — Model B/C ablations), Adham Mohamed Waheed (`24100500` — Augmentation & class-weight ablations), Khaled Mohamed Ahmed (`24100541` — Baselines & Model A), Mohamed Yasser Mohamed (`24100631` — Test evaluation artifacts in `evaluation/`)

This directory stores experimental tracking artifacts for all baseline, tuning, ablation, and final neural network runs.

## Contents
- `experiment_log.csv`: Unified experiment log recording `run_id`, `date`, `author`, `model`, hyperparameters, `random_seed`, `training_time_sec`, `parameters`, and training/validation metrics. Automatically appended by `src/train.py`, `src/experiments.py`, and `src/run_experiments.py`.
- `baseline_comparison.csv` & `baseline_test_comparison.csv`: Validation and held-out test metrics comparing Majority and Logistic Regression baselines (`src/baselines.py` / `notebooks/05_baselines_and_model_a.ipynb`).
- `tuning_shahd_log.csv` & `tuning_shahd_results.xlsx`: Raw exported tuning tables from `notebooks/04_hyperparameter_tuning.ipynb`.
- `mendeley_class_mapping.json`: Class index mapping from the Mendeley PlantVillage export used in `04_hyperparameter_tuning.ipynb`.
- `curves/`: Training and validation loss/accuracy learning curve plots (including `learning_rate_*.png`, `batch_size_*.png`, `optimizer_*.png`, and `baseline*.png`).
- `evaluation/`: Test-set confusion matrix, One-vs-Rest ROC curves, per-class report, and `>= 20` misclassified sample error analysis.
