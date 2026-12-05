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
├── README.md               # Problem formulation, results table, setup & run instructions
├── requirements.txt        # Pinned package versions
├── configs/                # Experiment configurations (YAML)
│   ├── default_config.yaml
│   ├── model_a_custom_cnn.yaml
│   ├── model_b_transfer.yaml
│   └── model_c_finetune.yaml
├── data/                   # Data acquisition script and documentation
│   ├── README.md           # Dataset guide & CC0 license details
│   └── download_data.py    # Download script & smoke-test generator
├── notebooks/              # Interactive Jupyter notebooks
│   ├── 01_eda.ipynb        # Exploratory Data Analysis & imbalance checks
│   └── 02_results.ipynb    # Model evaluation, comparison & curves
├── src/                    # Modular source code
│   ├── data.py             # Image loading, cleaning, hash deduplication, splitting, augmentation
│   ├── models.py           # Baselines, Custom CNN, Transfer Learning (ResNet-50 / VGG16)
│   ├── train.py            # Training loop, callbacks, manual GradientTape step, multi-seed
│   ├── evaluate.py         # Test-set evaluation, confusion matrix, ROC-AUC, error analysis
│   └── predict.py          # Inference pipeline on raw images (latency & model size)
├── experiments/            # Experiment logs and saved curves
│   ├── experiment_log.csv  # Consolidated hyperparameter & results log
│   ├── curves/             # Training & validation learning curve plots
│   └── evaluation/         # Test confusion matrix, ROC curves, misclassifications
├── models/                 # Saved model weights and metadata
│   ├── class_names.json    # Ordered list of 38 plant disease classes
│   └── README.md
├── app/                    # Interactive demo application
│   ├── app.py              # Streamlit real-time diagnostic web application
│   └── README.md
└── report/                 # Academic report and slides
    └── README.md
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

Train Fine-tuned ResNet-50 (Model C) across 3 seeds:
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

| Role | Member | University ID | Work Package Owner | Deliverables |
| :--- | :--- | :---: | :--- | :--- |
| **1. Tech Lead** | Omar Hany Adel | 24100597 | Problem formulation, repository architecture, integration, code review, final model selection | Project skeleton, config system, training entry point, multi-seed runner, final results table |
| **2. Data Engineer** | Adham Mohamed Waheed | 24100500 | Image loading, hash deduplication, stratified splitting, scaling, augmentation, class weighting | `data/` module, `src/data.py`, leakage checks |
| **3. Baseline & Analysis Engineer** | Khaled Mohamed Ahmed | 24100541 | Exploratory data analysis, trivial and learned linear baselines | `notebooks/01_eda.ipynb`, Model A comparison against baselines |
| **4. Model Architect** | Nouran Reda Moustafa | 24100658 | Architecture design, analytical parameter counts, regularization | `src/models.py`, Models B & C, manual `tf.GradientTape` step |
| **5. Experimentation Engineer** | Shahd Emad Eldeen Mossad | 24100568 | Hyperparameter tuning, experiment runner, tracking logs and curves | `experiments/` tracker, learning curve plots, LR / batch size / optimizer ablations |
| **6. Evaluation & Deployment Engineer** | Mohamed Yasser Mohamed | 24100631 | Test evaluation, confusion matrix, ROC curves, error analysis, demo app | `src/evaluate.py`, `src/predict.py`, `app/app.py` |

---

## 7. Citation & Dataset License
- **Dataset**: Hughes, D., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
- **License**: Creative Commons Zero (CC0 1.0 Universal) — Public Domain Dedication.
- **Pretrained Weights**: ResNet-50 and VGG16 ImageNet weights provided via `tf.keras.applications`.
