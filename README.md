# 🌿 PlantVillage Disease Classification from Leaf Images
**AIE231 Neural Networks Course Project**

An end-to-end, leak-free deep learning pipeline to detect and classify plant diseases across **38 categories** (spanning 14 crop species) from RGB leaf photographs using Convolutional Neural Networks and Transfer Learning in TensorFlow/Keras.

---

## 📋 Table of Contents
- [1. Problem Formulation & Dataset](#1-problem-formulation--dataset)
- [2. Repository Structure](#2-repository-structure-with-per-file-ownership)
- [3. Experimental Results](#3-experimental-results)
- [4. Setup Instructions](#4-setup-instructions)
- [5. Step-by-Step Run Instructions & Reproducibility](#5-step-by-step-run-instructions--reproducibility)
- [6. Work Plan & Team Ownership](#6-work-plan--team-ownership)
- [7. Citation & Dataset License](#7-citation--dataset-license)

---

## 1. Problem Formulation & Dataset
Smallholder farmers and agricultural extension officers need an affordable, fast screening tool to diagnose leaf infections before outbreaks spread across a field. Given a raw RGB leaf photograph resized to `(224, 224, 3)` and normalized to `[0, 1]`, our model outputs a 38-way Softmax probability distribution trained with `categorical_crossentropy` loss across 14 crop species and 38 healthy/diseased classes. Missing an active infection (false negative) allows pathogens such as Late Blight to destroy an entire harvest, whereas misclassifying a healthy leaf as diseased (false positive) causes unnecessary fungicide cost and environmental runoff; because false negatives carry the higher agronomic cost and class frequencies in PlantVillage vary by 36.23× (`152` vs. `5,507` images across `54,305` verified images; `15,084` healthy vs. `39,221` diseased), we select **Macro-F1** and **Per-Class Recall** as our primary metrics rather than raw accuracy alone.

### Dataset Links
- **Authors' repository (used by `data/download_data.py`, RGB images, 38 classes, with leaf ids):** [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset)
- **Kaggle mirror (38 classes):** [abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
- **TensorFlow Datasets (TFDS):** [plant_village catalog](https://www.tensorflow.org/datasets/catalog/plant_village)
- **Mendeley Data (Raw Mirror):** [Plant Leaf Diseases Dataset](https://data.mendeley.com/datasets/tywbtsjrjv/1)
- **Original Paper:** [Hughes & Salathé (2015), arXiv:1511.08060](https://arxiv.org/abs/1511.08060)

---

## 2. Repository Structure (with Per-File Ownership)
```text
PlantVillage/
├── README.md                                # [Omar Hany Adel | 24100597] Problem, dataset links, results table, reproducibility & run guide
├── requirements.txt                         # [Omar Hany Adel | 24100597] Exact pinned package versions (Python 3.11)
├── requirements-demo.txt                    # [Mohamed Yasser Mohamed | 24100631] Lightweight Streamlit Cloud deploy requirements
├── pytest.ini                               # [Omar Hany Adel | 24100597] Pytest root configuration (testpaths = tests)
├── .streamlit/config.toml                   # [Mohamed Yasser Mohamed | 24100631] Streamlit Community Cloud config & theme
├── .github/workflows/ci.yml                 # [Omar Hany Adel | 24100597] CI running the unittest + pytest checks on Ubuntu
├── configs/                                 # One YAML file per experiment / ablation configuration
│   ├── default_config.yaml                  # [Omar Hany Adel | 24100597] Base configuration & multi-seed settings (42, 123, 999)
│   ├── model_a_custom_cnn.yaml              # [Khaled Mohamed Ahmed | 24100541] Model A (Custom CNN) config
│   ├── model_b_transfer.yaml                # [Nouran Reda Moustafa | 24100658] Model B (Frozen ResNet-50) config
│   ├── model_b_vgg16_transfer.yaml          # [Nouran Reda Moustafa | 24100658] Model B (Frozen VGG16) config
│   ├── model_c_finetune.yaml                # [Nouran Reda Moustafa & Omar Hany Adel] Model C (Fine-tuned ResNet-50)
│   ├── ablation_no_augmentation.yaml        # [Adham Mohamed Waheed | 24100500] Augmentation ablation config
│   ├── ablation_no_class_weights.yaml       # [Adham Mohamed Waheed | 24100500] Class-imbalance ablation config
│   ├── ablation_units_{256,1024}.yaml       # [Nouran Reda Moustafa | 24100658] Dense-width ablation configs
│   ├── tuning_lr_{0.001,0.0003,0.0001}.yaml # [Shahd Emad Eldeen Mossad | 24100568] Learning-rate study, one file per run
│   ├── tuning_batch_{32,64,128}.yaml        # [Shahd Emad Eldeen Mossad | 24100568] Batch-size study, one file per run
│   ├── tuning_optimizer_{sgd,sgd_momentum,adam}.yaml # [Shahd Emad Eldeen Mossad | 24100568] Optimizer study
│   └── ablation_no_dropout.yaml             # [Nouran Reda Moustafa | 24100658] Dropout regularization ablation config
├── data/                                    # [Adham Mohamed Waheed | 24100500] Acquisition script & guide (no large raw data in git)
│   ├── README.md                            # [Adham Mohamed Waheed | 24100500] Dataset guide & license details
│   └── download_data.py                     # [Adham Mohamed Waheed | 24100500] GitHub/Kaggle/TFDS download & verification
├── notebooks/                               # EDA and results only; both import from src/
│   ├── 01_eda.ipynb                         # [Khaled Mohamed Ahmed (24100541) & Adham Mohamed Waheed (24100500)] EDA & leakage checks
│   └── 02_results.ipynb                     # [Omar Hany Adel (24100597) & All Team] Consolidated results, ablations & error analysis
├── src/                                     # Modular Python source code
│   ├── data.py                              # [Adham Mohamed Waheed | 24100500] Loading, cleaning, splitting, leakage checks, preprocessing
│   ├── models.py                            # [Nouran Reda Moustafa | 24100658] Baselines, Models A/B/C, param counts, GradientTape
│   ├── train.py                             # [Omar Hany Adel | 24100597] Training loop, callbacks, logging, 3-seed & --reproduce
│   ├── evaluate.py                          # [Mohamed Yasser Mohamed | 24100631] Metrics, confusion matrix, ROC, error analysis
│   ├── predict.py                           # [Mohamed Yasser Mohamed | 24100631] Inference on a raw image (.keras / .tflite)
│   └── utils/                               # Supporting modules used by the five files above
│       ├── config.py                        # [Omar Hany Adel | 24100597] Paths, YAML config loader & team study map
│       ├── baselines.py                     # [Khaled Mohamed Ahmed | 24100541] Fits & scores majority and logistic-regression baselines
│       ├── experiments.py                   # [Shahd Emad Eldeen Mossad | 24100568] Tuning & ablation studies (--author / --study)
│       ├── hand_counts.py                   # [Nouran Reda Moustafa | 24100658] ResNet-50 / VGG16 / Model C hand counts vs Keras
│       ├── optimize.py                      # [Mohamed Yasser & Omar Hany] Bonus TFLite FP32/FP16/INT8 size & latency benchmark
│       └── reproduce.py                     # [Omar Hany Adel | 24100597] One-command reproduction of the final test metrics
├── experiments/                             # [Shahd Emad Eldeen Mossad | 24100568] Experiment tracking logs, curves & evaluations
│   ├── notebooks/                           # Per-member experiment notebooks (executed runs kept as evidence)
│   │   ├── 03_model_architect_experiments.ipynb # [Nouran Reda Moustafa | 24100658] Model B/C dropout, freeze/unfreeze & width
│   │   ├── 04_hyperparameter_tuning.ipynb   # [Shahd Emad Eldeen Mossad | 24100568] LR, batch size & optimizer tuning (Colab T4)
│   │   ├── 05_baselines_and_model_a.ipynb   # [Khaled Mohamed Ahmed | 24100541] Both baselines & Model A comparison
│   │   └── 06_colab_full_pipeline.ipynb     # [Omar Hany Adel & All Team] Full training, ablations & test evaluation on Colab T4
│   ├── ABLATIONS_AND_CURVES.md              # [Nouran, Adham & Shahd] Question, result and conclusion of each ablation; curve interpretation
│   ├── experiment_log.csv                   # [Shahd Emad Eldeen Mossad & Omar Hany Adel] Unified run log with all required columns
│   ├── baseline_comparison.csv              # [Khaled Mohamed Ahmed | 24100541] Validation metrics for Majority & LogReg baselines
│   ├── baseline_test_comparison.csv         # [Khaled Mohamed Ahmed | 24100541] Held-out test metrics for Majority & LogReg baselines
│   ├── tuning_shahd_log.csv                 # [Shahd Emad Eldeen Mossad | 24100568] Exported Colab tuning CSV
│   ├── tuning_shahd_results.xlsx            # [Shahd Emad Eldeen Mossad | 24100568] Exported Colab tuning workbook
│   ├── mendeley_class_mapping.json          # [Shahd Emad Eldeen Mossad | 24100568] Mendeley class index mapping
│   ├── curves/                              # [Shahd Emad Eldeen Mossad | 24100568] Saved LR, batch size, optimizer & baseline plots
│   ├── vgg16_study/                         # [Shahd Emad Eldeen Mossad | 24100568] Colab T4 VGG16 ablations, 3-seed & curve PNGs
│   └── evaluation/                          # [Mohamed Yasser Mohamed | 24100631] Test comparison CSV & VGG16 held-out test artifacts
│       ├── test_model_comparison.csv        # Measured Majority, LogReg & VGG16 held-out test metrics
│       └── vgg16_frozen/                    # Held-out 8,146-image test CM, per-class report & 20 error cases
├── models/                                  # [Omar Hany Adel & Mohamed Yasser Mohamed] Final saved model & preprocessing objects
│   ├── class_names.json                     # Ordered 38-class label mapping
│   ├── preprocessing_config.json            # Shared image scaling, resize & ImageNet preprocessing config
│   └── README.md                            # Model artifacts documentation
├── app/                                     # [Mohamed Yasser Mohamed | 24100631] Live Streamlit diagnostic web demo
│   ├── app.py                               # [Mohamed Yasser Mohamed | 24100631] Streamlit UI built on src.predict
│   └── README.md                            # [Mohamed Yasser Mohamed | 24100631] Demo setup & features
├── report/                                  # [Omar Hany Adel (Coordinator) & All Team] Technical report PDF, slides & param counts
│   ├── README.md                            # [All Team] Report outline & contribution table
│   ├── AIE231_Project_Proposal.pdf          # [All Team] Week 9 proposal (problem, metric, plan, roles)
│   ├── SPEC_COMPLIANCE.md                   # [Omar Hany Adel | 24100597] Rubric item → evidence → status checklist
│   ├── REPORT_UPDATES.md                    # [All Team] Changes to apply to the report PDF before v1.0
│   ├── param_count.md                       # [Nouran Reda Moustafa | 24100658] Hand-computed parameter counts (Models A, B, C)
│   ├── AIE231_PlantVillage_Report.pdf       # [All Team] 9-page IEEE technical report PDF (plus References on p. 10)
│   └── AIE231_PlantVillage_Slides.pdf       # [All Team] 12-slide 16:9 Week 14 presentation deck PDF
└── tests/                                   # Unit tests covering repo integrity, data leakage, models, GradientTape & inference
    ├── test_repo_and_data.py                # [Omar Hany Adel & Adham Mohamed Waheed]
    └── test_models_and_pipeline.py          # [Khaled Mohamed, Nouran Reda & Mohamed Yasser]
```

---

## 3. Experimental Results

All logged runs are recorded in [`experiments/experiment_log.csv`](experiments/experiment_log.csv).

> **Status (2026-12-20):** the open items before `v1.0` are tracked in [`report/SPEC_COMPLIANCE.md`](report/SPEC_COMPLIANCE.md). Model A and the 3-seed Model C rows are filled by [`experiments/notebooks/06_colab_full_pipeline.ipynb`](experiments/notebooks/06_colab_full_pipeline.ipynb), which also re-evaluates the baselines and all three models **once, on the same held-out `test.csv`**. Until then, the VGG16 test row (8,146 images, separate Colab split) and the baseline test rows (8,151 images) come from different test splits and must not be compared directly.

### Final Model & Baseline Comparison Table
| Model / Baseline | Config / Script | Parameters | Validation Accuracy | Validation Loss | 3-Seed & Held-Out Test Metrics |
|---|---|---:|---:|---:|---|
| **Majority Baseline (Trivial)** | `src/utils/baselines.py` | 0 | **10.14%** (Val Macro-F1 **0.0048**) | — | Test: **10.13%** Acc, **0.0048** Macro-F1 (`experiments/baseline_test_comparison.csv`) |
| **Logistic Regression (32×32 RGB)** | `src/utils/baselines.py` | 116,774 | **71.37%** (Val Macro-F1 **0.6296**) | — | Test: **70.79%** Acc, **0.6198** Macro-F1 (`experiments/baseline_test_comparison.csv`) |
| **Model A: Custom 4-Block CNN** | `configs/model_a_custom_cnn.yaml` | 540,934 | *Run on Colab T4 via `experiments/notebooks/05_baselines_and_model_a.ipynb`* | — | `python -m src.train --config configs/model_a_custom_cnn.yaml --author "Khaled Mohamed Ahmed"` |
| **Model B: VGG16 Transfer (Frozen Base)** | `configs/model_b_vgg16_transfer.yaml` | 14,855,782 | **93.56% ± 0.48%** (Val F1 **0.9201 ± 0.0058**, 3 seeds `21,42,84`, 5 ep) | **0.1939–0.2095** | Test (`8,146` imgs): **94.39%** Acc, **0.9327** Macro-F1, **0.9992** OvR AUC (`experiments/evaluation/vgg16_frozen/`) |
| **Model B: ResNet-50 (Frozen Base)** | `configs/model_b_transfer.yaml` | 24,656,294 | **97.67%** (seed 42, 10 ep) | **0.0735** | Test CM/ROC generated via `src.evaluate` |
| **Model C: ResNet-50 (Fine-Tuned, Last 25 Layers)** | `configs/model_c_finetune.yaml` | 24,656,294 | **98.32%** (best **98.96%**, seed 42, 10 ep) | **0.0665** | 3-seed mean ± std & test metrics via `python -m src.train --reproduce` |

### Recorded Colab T4 Hyperparameter Tuning & VGG16 Controlled Ablations (`experiments/notebooks/04_hyperparameter_tuning.ipynb`, `experiments/vgg16_study/`)
*1. Custom CNN (128×128, `114,662` params), 25% stratified training subset, 5 epochs, seed `42`:*
- **Learning Rate (`{0.001, 0.0003, 0.0001}`, Adam, batch size 64)**: `lr=0.001` achieved the best Val Macro-F1 (`0.4288`, Val Acc `59.90%`) vs `0.0003` (`0.2549`, `41.31%`) and `0.0001` (`0.1589`, `33.97%`).
- **Batch Size (`{32, 64, 128}`, Adam, `lr=0.001`)**: `batch_size=32` achieved the highest Val Macro-F1 (`0.5076`, Val Acc `62.81%`) vs `64` (`0.4135`, `54.05%`) and `128` (`0.3088`, `47.85%`).
- **Optimizer (`{SGD, SGD_Momentum, Adam}`, `lr=0.001`, batch size 32)**: `Adam` (`0.4392` Macro-F1, `59.81%` Acc) decisively outperformed `SGD` (`0.1507`, `36.55%`) and `SGD_Momentum` (`0.0814`, `31.03%`).

*2. VGG16 Transfer Controlled Ablations & 3-Seed + Test Study (`experiments/vgg16_study/ablation_studies.csv`, 20% train / 30% val, 2 epochs, ref `lr=1e-4, bs=32, Dense 256, Drop 0.5`):*
- **Balanced Class Weights (`ABL_weights_on` vs. `ABL_weights_off`)**: Removing class weights increased raw Val Acc (`52.80% → 57.51%`) while **dropping Val Macro-F1 (`0.4168 → 0.3640`)**, directly validating Macro-F1 and class weighting for imbalanced screening.
- **Augmentation, Dropout & Block5 Unfreezing (`lr=1e-4`, 2 ep)**: Removing dropout pushed Train Acc to `56.97%` (`69.26%` Val Acc, `0.6252` Macro-F1), while unfreezing `block5` jumped to `79.00%` Val Acc (`0.7356` Macro-F1).
- **3-Seed Stability & Held-Out Test (`lr=0.001, bs=32, 5 ep`, seeds `21, 42, 84`)**: Achieved `93.56% ± 0.48%` Val Acc (`0.9201 ± 0.0058` Val Macro-F1), **94.39%** Test Acc, **0.9327** Test Macro-F1, and **0.9992** OvR Macro-AUC on `8,146` unseen test images (lowest test F1: `Tomato___Early_blight` `0.6891` with `54.67%` recall; top 20 error breakdown: `12` Same-Crop Confusion, `5` False Negatives led by `Peach___Bacterial_spot → Peach___healthy`, `2` Cross-Crop, `1` False Positive).

### Recorded Colab T4 Architecture & Regularization Ablations (`experiments/notebooks/03_model_architect_experiments.ipynb`)
*Setup: ResNet-50, 224×224 RGB, 10 epochs, Adam, balanced class weights, seed `42`.*

| Run ID | Model Configuration | Parameters | Train Acc | Val Loss | Val Acc | Best Val Acc |
|---|---|---:|---:|---:|---:|---:|
| `B_dropout_0.5` | Model B (Frozen ResNet-50, Dropout 0.5, Dense 512) | 24,656,294 | 96.19% | 0.0845 | 97.42% | 97.46% |
| `B_dropout_0.0` | Model B (Frozen ResNet-50, Dropout 0.0, Dense 512) | 24,656,294 | 99.22% | 0.1127 | 97.45% | 97.61% |
| `B_frozen` | Model B Reference (Frozen ResNet-50, Dense 512) | 24,656,294 | 95.85% | 0.0735 | 97.67% | 97.67% |
| `B_units_256` | Model B Width Ablation (`dense_units=256`) | 24,122,022 | 95.22% | 0.0648 | 97.97% | 97.97% |
| `B_units_1024` | Model B Width Ablation (`dense_units=1024`) | 25,724,838 | 96.00% | 0.1051 | 96.93% | 97.70% |
| `C_finetuned` | **Model C (Last 25 layers unfrozen, BN frozen, lr=5e-5)** | 24,656,294 | **99.58%** | **0.0665** | **98.32%** | **98.96%** |

Controlled augmentation and class-weight ablations are defined in [`configs/ablation_no_augmentation.yaml`](configs/ablation_no_augmentation.yaml) and [`configs/ablation_no_class_weights.yaml`](configs/ablation_no_class_weights.yaml) and executed via `python -m src.utils.experiments --study ablations`.

---

## 4. Setup Instructions

### Prerequisites
- Python `3.11` (matching pinned dependencies in [`requirements.txt`](requirements.txt))
- Pip package manager

### 1. Clone & Navigate to Repository
```bash
git clone https://github.com/ohmarha5554-spec/PlantVillage.git
cd PlantVillage
```

### 2. Create and Activate Virtual Environment
**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Exact Pinned Dependencies
```bash
pip install -r requirements.txt
```

---

## 5. Step-by-Step Run Instructions & Reproducibility

### Reproducibility Guarantees
- **Pinned package versions:** All dependencies in [`requirements.txt`](requirements.txt) are strictly pinned with `==`.
- **Fixed random seeds:** `src/train.py` locks `PYTHONHASHSEED`, Python `random`, `numpy`, and `tensorflow` random seeds (`42` by default; `[42, 123, 999]` for 3-seed runs), alongside hash-grouped leak-free splits (`split_dataset`, `verify_no_leakage`).
- **One command to reproduce the final model's held-out test metrics (used at the start of the pitch, no retraining):**
```bash
python -m src.utils.reproduce
```
It downloads PlantVillage (authors' GitHub repository) and the released final model (`output.final_model_url` in `configs/default_config.yaml`), rebuilds the same leak-free 70/15/15 split with seed 42, evaluates the final model and both baselines once on `test.csv`, and prints `MATCH`/`DIFF` against the committed `experiments/evaluation/test_metrics.json`.
- **Full retraining of the final configuration over 3 seeds, then test evaluation:**
```bash
python -m src.train --reproduce
```
*(After downloading the dataset once via `python data/download_data.py`. To evaluate an already-saved final model alongside baselines, run `python -m src.evaluate --model models/plant_disease_model.keras --include-baselines`.)*

### Step 1: Download the Dataset
Download the real PlantVillage images into `data/raw/plantvillage` (needs only `git`, no account):
```bash
python data/download_data.py
```
The pipeline has no synthetic-data mode: training stops with an error when the images are missing.
Alternatively, extract a local PlantVillage/Mendeley `.zip` archive (automatically removing `Background_without_leaves` and normalizing folder names) or download via Kaggle / TFDS:
```bash
python data/download_data.py --source zip --zip-path path/to/Plant_leaf_diseases_dataset_with_augmentation.zip
# or via Kaggle / TFDS:
python data/download_data.py --source kaggle
python data/download_data.py --source tfds
```
You can also pass `--data-zip path/to/Plant_leaf_diseases_dataset_with_augmentation.zip` directly to `src\utils\experiments.py` or `src.train`.

### Step 2: Exploratory Data Analysis
Open and execute [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) to inspect class imbalance, duplicates, image statistics, leakage verification, and generate `data/processed/{train,val,test}.csv`:
```bash
jupyter notebook notebooks/01_eda.ipynb
```

### Step 3: Train Models & Run Baselines
Train Model A (Custom CNN from scratch):
```bash
python -m src.train --config configs/model_a_custom_cnn.yaml --author "Khaled Mohamed Ahmed"
```
Compare Majority-class & Logistic Regression baselines with a saved checkpoint on the shared validation split:
```bash
python -m src.utils.baselines --model models/plant_disease_model.keras
```
Train Model B (Frozen ResNet-50) or Model C (Fine-tuned ResNet-50 across 3 seeds `42, 123, 999`):
```bash
python -m src.train --config configs/model_b_transfer.yaml --author "Nouran Reda Moustafa"
python -m src.train --config configs/model_c_finetune.yaml --multi-seed --author "Omar Hany Adel"
```
Run per-member studies on the **DEVELOPMENT set (train/val splits only)** logged automatically to `experiments/experiment_log.csv` (also generating per-class validation recall CSVs and `experiments/class_weights_per_class_recall_comparison.csv`):
```bash
# All runs use the DEVELOPMENT set only and are logged in experiments/experiment_log.csv

# Omar Hany Adel (Role 1: Tech Lead)
python -m src.utils.experiments --author "Omar Hany Adel" --study multiseed

# Adham Mohamed Waheed (Role 2: Data Engineer)
python -m src.utils.experiments --author "Adham Mohamed Waheed" --study augmentation
python -m src.utils.experiments --author "Adham Mohamed Waheed" --study class_weights

# Khaled Mohamed Ahmed (Role 3: Baseline & Analysis Engineer)
python -m src.utils.experiments --author "Khaled Mohamed Ahmed" --study baselines
python -m src.utils.experiments --author "Khaled Mohamed Ahmed" --study model_a

# Nouran Reda Moustafa (Role 4: Model Architect)
python -m src.utils.experiments --author "Nouran Reda Moustafa" --study architecture
python -m src.utils.experiments --author "Nouran Reda Moustafa" --study dropout
python -m src.utils.experiments --author "Nouran Reda Moustafa" --study transfer

# Shahd Emad Eldeen Mossad (Role 5: Experimentation Engineer)
python -m src.utils.experiments --author "Shahd Emad Eldeen Mossad" --study lr
python -m src.utils.experiments --author "Shahd Emad Eldeen Mossad" --study bs
python -m src.utils.experiments --author "Shahd Emad Eldeen Mossad" --study optimizer

# Mohamed Yasser Mohamed (Role 6: Evaluation & Deployment Engineer)
python -m src.utils.experiments --author "Mohamed Yasser Mohamed" --study ablations
python -m src.utils.experiments --author "Mohamed Yasser Mohamed" --study dev_eval

# Or run every study:
python -m src.utils.experiments --study all
```

### Step 3b: Hand Parameter Counts
Per-layer hand counts for Model A are in [`report/param_count.md`](report/param_count.md) §1; the ResNet-50 and VGG16 backbones and Model C's trainable split are counted block by block in §4 and checked against Keras with:
```bash
python -m src.utils.hand_counts
```

### Step 4: Held-Out Test Evaluation & Per-Model Error Analysis
Evaluate the final model (and optionally baselines plus all saved Model A/B/C checkpoints) once on the unseen test set to generate `confusion_matrix.png`, `roc_curves.png`, `classification_report.csv`, `misclassified_images.csv`, `confusion_pairs.csv`, and `error_analysis_samples.png` (`>= 20` samples) for each model:
```bash
python -m src.evaluate --model models/plant_disease_model.keras --include-baselines
# Or auto-discover all .keras models under models/:
python -m src.evaluate --all-models --include-baselines
```

### Step 5: Single-Image Inference CLI
Run inference on a raw leaf image and report confidence, latency (ms), and model size (MB):
```bash
python -m src.predict --image path/to/leaf.jpg
```

### Step 6: Launch Interactive Web Demo
```bash
streamlit run app/app.py
```

### Step 7: Run Unit Tests
```bash
python -m unittest discover -s tests -v
pytest -v
```

### Step 8: One-Click Full GPU Pipeline (Google Colab T4)
If running on Windows without local CUDA/TensorFlow support, open [`experiments/notebooks/06_colab_full_pipeline.ipynb`](experiments/notebooks/06_colab_full_pipeline.ipynb) in Google Colab (GPU T4) to run, from a fresh clone: TFDS download and verification, Model A, Model B (frozen ResNet-50), the class-weight ablation with per-class recall, 3-seed Model C (`42, 123, 999`), the hand parameter-count and GradientTape check, one `--all-models --include-baselines` test-set evaluation on the shared split, and inference timing. Epoch caps at the top of the notebook keep each run under 30 minutes on a T4.

### Step 9: Bonus Engineering Tracks (Model Optimization, Cross-Domain PlantDoc & Cloud Deploy)
- **Model-Size & Latency Optimization (`src/utils/optimize.py`):** Export FP32, Float16, and Dynamic-Range / Calibrated INT8 `.tflite` models and measure disk footprint reduction, ms/image latency, and Macro-F1 retention:
  ```bash
  python -m src.utils.optimize --model models/plant_disease_model.keras --test-csv data/processed/test.csv --train-csv data/processed/train.csv
  ```
- **Second-Dataset Generalization (`PlantDoc`):** Acquire public field-leaf images and evaluate cross-domain shift against PlantVillage:
  ```bash
  python data/download_data.py --source plantdoc
  python -m src.evaluate --model models/plant_disease_model.keras --external-dataset data/external/plantdoc
  ```
- **Public Demo & CI :** Ready for one-click **Streamlit Community Cloud** deploy (`app/app.py` + `.streamlit/config.toml` + `requirements-demo.txt`) and verified on push/PR via GitHub Actions (`.github/workflows/ci.yml` running `unittest` + `pytest`).

---

## 6. Work Plan & Team Ownership

### Suggested 6-Week Delivery Plan (Weeks 9–14)
1. **Proposal (Week 9):** Problem, dataset, metric, roles *(Checkpoint 1: Topic settled)*
2. **Data & Baselines (Week 10):** EDA, clean splits, leakage checks, two baselines *(Checkpoint 2: Baselines ready)*
3. **Modelling (Weeks 11–12):** Model A (Custom CNN), Model B (Frozen ResNet-50), Model C (Fine-Tuned ResNet-50), parameter counts, `tf.GradientTape` *(Checkpoint 3: Models training)*
4. **Experiments (Week 13):** Hyperparameter tuning, 4+ ablations, multi-seed runs, error analysis *(Checkpoint 4: Results frozen)*
5. **Delivery (Week 14):** Final repo integration, Streamlit demo, IEEE report & slides, individual defense *(Final discussion)*

### Team Ownership Table

| Role | Member | University ID | Work Package Owner | Deliverables (Code & Files) | Neural-Network Contribution |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **1. Tech Lead** | Omar Hany Adel | 24100597 | Problem formulation, repository structure, integration, code review, final model selection | Project skeleton, `README.md`, `requirements.txt`, `pytest.ini`, `configs/`, `src/utils/config.py`, `src/train.py`, `notebooks/02_results.ipynb`, `experiments/notebooks/06_colab_full_pipeline.ipynb`, `.github/workflows/ci.yml` | Trains final Model C across 3 seeds (`42, 123, 999`) & owns the final results table |
| **2. Data Engineer** | Adham Mohamed Waheed | 24100500 | Data loading, cleaning, deduplication, splitting, scaling, encoding, imbalance handling, augmentation | `data/`, `src/data.py` (with `verify_no_leakage`), `configs/ablation_no_*.yaml`, `tests/test_repo_and_data.py` | Runs imbalance (class weights) and augmentation ablations |
| **3. Baseline & Analysis Engineer** | Khaled Mohamed Ahmed | 24100541 | Exploratory data analysis and both baselines (Majority-class & Logistic Regression) | `notebooks/01_eda.ipynb`, `experiments/notebooks/05_baselines_and_model_a.ipynb`, `src/utils/baselines.py`, `configs/model_a_custom_cnn.yaml` | Trains Model A (Custom CNN) and compares it with both baselines |
| **4. Model Architect** | Nouran Reda Moustafa | 24100658 | Architecture design, hand parameter counts, regularization | `src/models.py`, `report/param_count.md`, `experiments/notebooks/03_model_architect_experiments.ipynb`, `configs/model_b_*.yaml`, `configs/ablation_no_dropout.yaml`, `configs/ablation_units_*.yaml` | Runs architecture width & regularization ablations (Models B & C), writes `tf.GradientTape` step |
| **5. Experimentation Engineer** | Shahd Emad Eldeen Mossad | 24100568 | Hyperparameter tuning and experiment tracking | `src/utils/experiments.py`, `experiments/`, `experiments/curves/`, `experiments/notebooks/04_hyperparameter_tuning.ipynb` | Runs learning-rate, batch-size, and optimizer studies |
| **6. Evaluation & Deployment Engineer** | Mohamed Yasser Mohamed | 24100631 | Test-set evaluation, error analysis, inference pipeline, demo app | `src/evaluate.py`, `src/predict.py`, `app/app.py`, `models/README.md`, `tests/test_models_and_pipeline.py` | Produces confusion matrix, OvR ROC-AUC curves, and `>= 20` failure-case error analysis for every model |

---

## 7. Citation & Dataset License
- **Dataset:** Hughes, D., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* [arXiv:1511.08060](https://arxiv.org/abs/1511.08060).
- **Dataset Mirrors:** [GitHub](https://github.com/spMohanty/PlantVillage-Dataset) · [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) · [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/plant_village) · [Mendeley](https://data.mendeley.com/datasets/tywbtsjrjv/1).
- **License:** CC BY-SA 3.0, as declared in the authors' [dataset card](https://huggingface.co/datasets/mohanty/PlantVillage). Attribution above; images redistributed in `app/samples/` keep this licence.
- **Pretrained Weights:** ResNet-50 and VGG16 ImageNet weights provided via `tf.keras.applications`.
