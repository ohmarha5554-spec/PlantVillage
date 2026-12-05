# 🌿 PlantVillage Disease Classification from Leaf Images
**AIE231 Neural Networks Course Project**

An end-to-end, leak-free deep learning pipeline to detect and classify plant diseases across **38 categories** (spanning 14 crop species) from RGB leaf photographs using Convolutional Neural Networks and Transfer Learning in TensorFlow/Keras.

---

## 📋 Table of Contents
- [1. Problem Formulation](#1-problem-formulation)
- [2. Repository Structure](#2-repository-structure)
- [3. Experimental Results](#3-experimental-results)
- [4. Setup Instructions](#4-setup-instructions)
- [5. Step-by-Step Run Instructions](#5-step-by-step-run-instructions)
- [6. Team Ownership & Workflow](#6-team-ownership--workflow)
- [7. Citation & Dataset License](#7-citation--dataset-license)

---

## 1. Problem Formulation
Smallholder farmers and agricultural extension officers need an affordable, fast screening tool to diagnose leaf infections before outbreaks spread across a field. Given a raw RGB leaf photograph resized to `(224, 224, 3)` and normalized to `[0, 1]`, our model outputs a 38-way Softmax probability distribution trained with `categorical_crossentropy` loss across 14 crop species and 38 healthy/diseased classes. Missing an active infection (false negative) allows pathogens such as Late Blight to destroy an entire harvest, whereas misclassifying a healthy leaf as diseased (false positive) causes unnecessary fungicide cost and environmental runoff; because false negatives carry the higher agronomic cost and class frequencies in PlantVillage vary by over 10×, we select **Macro-F1** and **Per-Class Recall** as our primary metrics rather than raw accuracy alone.

---

## 2. Repository Structure (with Per-File Ownership)
```text
PlantVillage/
├── README.md                                # [Omar Hany Adel | 24100597] Problem formulation, setup, results & integration
├── requirements.txt                         # [Omar Hany Adel | 24100597] Pinned package versions
├── .github/workflows/ci.yml                 # [Omar Hany Adel | 24100597] Continuous integration unit-test workflow
├── configs/                                 # One YAML file per experiment / ablation configuration
│   ├── default_config.yaml                  # [Omar Hany Adel | 24100597] Base configuration & multi-seed settings
│   ├── model_a_custom_cnn.yaml              # [Khaled Mohamed Ahmed | 24100541] Model A (Custom CNN) config
│   ├── model_b_transfer.yaml                # [Nouran Reda Moustafa | 24100658] Model B (Frozen ResNet-50) config
│   ├── model_b_vgg16_transfer.yaml          # [Nouran Reda Moustafa | 24100658] Model B (Frozen VGG16) config
│   ├── model_c_finetune.yaml                # [Nouran Reda Moustafa & Omar Hany Adel] Model C (Fine-tuned ResNet-50)
│   ├── ablation_no_augmentation.yaml        # [Adham Mohamed Waheed | 24100500] Augmentation ablation config
│   ├── ablation_no_class_weights.yaml       # [Adham Mohamed Waheed | 24100500] Class-imbalance ablation config
│   └── ablation_no_dropout.yaml             # [Nouran Reda Moustafa | 24100658] Dropout regularization ablation config
├── data/                                    # [Adham Mohamed Waheed | 24100500] Acquisition script & guide (no raw data in git)
│   ├── README.md                            # [Adham Mohamed Waheed | 24100500] Dataset guide & CC0 license details
│   └── download_data.py                     # [Adham Mohamed Waheed | 24100500] Kaggle download, smoke-test & verification
├── notebooks/                               # Notebooks import modular functions directly from src/
│   ├── 01_eda.ipynb                         # [Khaled Mohamed Ahmed (24100541) & Adham Mohamed Waheed (24100500)] EDA & leakage checks
│   ├── 02_results.ipynb                     # [Omar Hany Adel (24100597) & All Team] Consolidated results, ablations & error analysis
│   ├── 03_model_architect_experiments.ipynb # [Nouran Reda Moustafa | 24100658] Model B/C dropout, freeze/unfreeze & width ablations
│   └── 04_hyperparameter_tuning.ipynb       # [Shahd Emad Eldeen Mossad | 24100568] LR, batch size & optimizer tuning (Colab T4)
├── src/                                     # Modular Python source code
│   ├── __init__.py                          # [Omar Hany Adel | 24100597] Package metadata
│   ├── data.py                              # [Adham Mohamed Waheed | 24100500] Loading, dedup, splitting, leakage checks, augmentation
│   ├── baselines.py                         # [Khaled Mohamed Ahmed | 24100541] Majority-class & Logistic Regression baselines
│   ├── models.py                            # [Nouran Reda Moustafa | 24100658] Models A/B/C, param counts, GradientTape (+ Khaled baselines)
│   ├── train.py                             # [Omar Hany Adel | 24100597] Training entry point, callbacks, logging, 3-seed final runs
│   ├── run_experiments.py                   # [Shahd Emad Eldeen Mossad | 24100568] 1-factor tuning & 4-ablation suite runner
│   ├── evaluate.py                          # [Mohamed Yasser Mohamed | 24100631] Test-set evaluation, CM, ROC-AUC, >=20 error analysis
│   └── predict.py                           # [Mohamed Yasser Mohamed | 24100631] Inference CLI/function with latency & model size
├── experiments/                             # [Shahd Emad Eldeen Mossad | 24100568] Experiment tracking logs, curves & evaluations
│   ├── experiment_log.csv                   # [Shahd Emad Eldeen Mossad & Omar Hany Adel] Unified run log with all required columns
│   ├── tuning_shahd_log.csv                 # [Shahd Emad Eldeen Mossad | 24100568] Exported Colab tuning CSV
│   ├── tuning_shahd_results.xlsx            # [Shahd Emad Eldeen Mossad | 24100568] Exported Colab tuning workbook
│   ├── mendeley_class_mapping.json          # [Shahd Emad Eldeen Mossad | 24100568] Mendeley class index mapping
│   ├── curves/                              # [Shahd Emad Eldeen Mossad | 24100568] Saved LR, batch size & optimizer curves
│   └── evaluation/                          # [Mohamed Yasser Mohamed | 24100631] Test CM, ROC curves & error analysis
├── models/                                  # [Omar Hany Adel & Mohamed Yasser Mohamed] Saved weights & class_names.json
├── app/                                     # [Mohamed Yasser Mohamed | 24100631] Live Streamlit diagnostic web demo
│   ├── app.py                               # [Mohamed Yasser Mohamed | 24100631] Streamlit UI built on src.predict
│   └── README.md                            # [Mohamed Yasser Mohamed | 24100631] Demo setup & features
├── report/                                  # [Omar Hany Adel (Coordinator) & All Team] Technical report, slides & param counts
│   ├── README.md                            # [All Team] Report outline & contribution table
│   └── param_count.md                       # [Nouran Reda Moustafa | 24100658] Hand-computed parameter counts (Models A, B, C)
└── tests/                                   # Unit tests covering repo integrity, data leakage, models, GradientTape & inference
    ├── test_repo_and_data.py                # [Omar Hany Adel & Adham Mohamed Waheed]
    └── test_models_and_pipeline.py          # [Khaled Mohamed, Nouran Reda & Mohamed Yasser]
```

---

## 3. Experimental Results

All logged runs are recorded in [`experiments/experiment_log.csv`](experiments/experiment_log.csv).

### Recorded Colab Experiments (Validation Set)
- **Hyperparameter Tuning (`notebooks/04_hyperparameter_tuning.ipynb`, Custom CNN 128×128, 25% train subset, 5 epochs, seed 42)**:
  - **Learning Rate (`{0.001, 0.0003, 0.0001}`, Adam, batch size 64)**: `lr=0.001` achieved the best Val Macro-F1 (`0.4288`, Val Acc `59.90%`) vs `0.0003` (`0.2549`) and `0.0001` (`0.1589`).
  - **Batch Size (`{32, 64, 128}`, Adam, `lr=0.001`)**: `batch_size=32` achieved the highest Val Macro-F1 (`0.5076`, Val Acc `62.81%`) vs `64` (`0.4135`) and `128` (`0.3088`).
  - **Optimizer (`{SGD, SGD_Momentum, Adam}`, `lr=0.001`, batch size 32)**: `Adam` (`0.4392` Macro-F1, `59.81%` Acc) decisively outperformed `SGD` (`0.1507`, `36.55%`) and `SGD_Momentum` (`0.0814`, `31.03%`).
- **Architecture & Regularization Ablations (`notebooks/03_model_architect_experiments.ipynb`, ResNet-50, 224×224, 10 epochs, class weights, seed 42)**:

| Run ID | Model Configuration | Parameters | Train Acc | Val Loss | Val Acc | Best Val Acc |
|---|---|---:|---:|---:|---:|---:|
| `B_dropout_0.5` | Model B (Frozen ResNet-50, Dropout 0.5, Dense 512) | 24,656,294 | 96.19% | 0.0845 | 97.42% | 97.46% |
| `B_dropout_0.0` | Model B (Frozen ResNet-50, Dropout 0.0, Dense 512) | 24,656,294 | 99.22% | 0.1127 | 97.45% | 97.61% |
| `B_frozen` | Model B Reference (Frozen ResNet-50, Dense 512) | 24,656,294 | 95.85% | 0.0735 | 97.67% | 97.67% |
| `B_units_256` | Model B Width Ablation (`dense_units=256`) | 24,122,022 | 95.22% | 0.0648 | 97.97% | 97.97% |
| `B_units_1024` | Model B Width Ablation (`dense_units=1024`) | 25,724,838 | 96.00% | 0.1051 | 96.93% | 97.70% |
| `C_finetuned` | **Model C (Last 25 layers unfrozen, BN frozen, lr=5e-5)** | 24,656,294 | **99.58%** | **0.0665** | **98.32%** | **98.96%** |

To produce the full 3-seed final model metrics and held-out test-set comparison (including Majority & Logistic Regression baselines), run the pipeline commands below on a GPU machine or Google Colab.

---

## 4. Setup Instructions

### Prerequisites
- Python 3.10 or 3.11 (compatible with TensorFlow `2.14–2.16`)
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

### 3. Install Pinned Dependencies
```bash
pip install -r requirements.txt
```

---

## 5. Step-by-Step Run Instructions

### Step 1: Download or Generate Dataset
Generate a quick local smoke-test dataset (all 38 classes) for immediate pipeline verification:
```bash
python data/download_data.py --source smoke-test
```
Or download the full PlantVillage dataset from Kaggle:
```bash
python data/download_data.py --source kaggle
```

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
python -m src.baselines --model models/plant_disease_model.keras
```
Train Model B (Frozen ResNet-50) or Model C (Fine-tuned ResNet-50 across 3 seeds `42, 123, 999`):
```bash
python -m src.train --config configs/model_b_transfer.yaml --author "Nouran Reda Moustafa"
python -m src.train --config configs/model_c_finetune.yaml --multi-seed --author "Omar Hany Adel"
```
Run the automated tuning and 4-ablation experiment suite:
```bash
python -m src.run_experiments --suite all
```

### Step 4: One-Command Held-Out Test Evaluation & Error Analysis
Evaluate the final model alongside both baselines once on the unseen test set (`confusion_matrix.png`, `roc_curves.png`, `classification_report.csv`, `misclassified_images.csv`, `error_analysis_samples.png`):
```bash
python -m src.evaluate --model models/plant_disease_model.keras --include-baselines
```

### Step 5: Single-Image Inference CLI
Run inference on a raw leaf image and report confidence, latency (ms), and model size (MB):
```bash
python -m src.predict --image data/raw/plantvillage/Tomato___Late_blight/smoke_000.png
```

### Step 6: Launch Interactive Web Demo
```bash
streamlit run app/app.py
```

### Step 7: Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## 6. Team Ownership & Workflow

| Role | Member | University ID | Work Package Owner | Deliverables (Code & Files) | Neural-Network Contribution |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **1. Tech Lead** | Omar Hany Adel | 24100597 | Problem formulation, repository structure, integration, code review, final model selection | Project skeleton, `README.md`, `configs/`, `src/train.py`, `notebooks/02_results.ipynb`, `.github/workflows/ci.yml` | Trains final Model C across 3 seeds (`42, 123, 999`) & owns the final results table |
| **2. Data Engineer** | Adham Mohamed Waheed | 24100500 | Data loading, cleaning, deduplication, splitting, scaling, encoding, imbalance handling, augmentation | `data/`, `src/data.py` (with `verify_no_leakage`), `configs/ablation_no_*.yaml`, `tests/test_repo_and_data.py` | Runs imbalance (class weights) and augmentation ablations |
| **3. Baseline & Analysis Engineer** | Khaled Mohamed Ahmed | 24100541 | Exploratory data analysis and both baselines (Majority-class & Logistic Regression) | `notebooks/01_eda.ipynb`, `src/baselines.py`, `configs/model_a_custom_cnn.yaml` | Trains Model A (Custom CNN) and compares it with both baselines |
| **4. Model Architect** | Nouran Reda Moustafa | 24100658 | Architecture design, hand parameter counts, regularization | `src/models.py`, `report/param_count.md`, `notebooks/03_model_architect_experiments.ipynb`, `configs/model_b_*.yaml`, `configs/ablation_no_dropout.yaml` | Runs architecture width & regularization ablations (Models B & C), writes `tf.GradientTape` step |
| **5. Experimentation Engineer** | Shahd Emad Eldeen Mossad | 24100568 | Hyperparameter tuning and experiment tracking | `src/run_experiments.py`, `experiments/`, `experiments/curves/`, `notebooks/04_hyperparameter_tuning.ipynb` | Runs learning-rate, batch-size, and optimizer studies |
| **6. Evaluation & Deployment Engineer** | Mohamed Yasser Mohamed | 24100631 | Test-set evaluation, error analysis, inference pipeline, demo app | `src/evaluate.py`, `src/predict.py`, `app/app.py`, `models/README.md`, `tests/test_models_and_pipeline.py` | Produces confusion matrix, OvR ROC-AUC curves, and `>= 20` failure-case error analysis |

---

## 7. Citation & Dataset License
- **Dataset**: Hughes, D., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
- **License**: Creative Commons Zero (CC0 1.0 Universal) — Public Domain Dedication.
- **Pretrained Weights**: ResNet-50 and VGG16 ImageNet weights provided via `tf.keras.applications`.
