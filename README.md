# 🌿 PlantVillage Disease Classification from Leaf Images
**AIE231 Deep Learning Course Project**

An end-to-end deep learning pipeline to detect and classify plant diseases across 38 categories from RGB leaf imagery using Convolutional Neural Networks and Transfer Learning.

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
- **Objective**: Build an automated neural-network diagnostic system that classifies a raw leaf photo into one of **38 categories** (spanning 14 crop species and diverse pathogenic diseases or healthy tissue).
- **Target Users**: Farmers, agronomists, and agricultural extension workers requiring low-cost, real-time screening to decide on crop treatment or quarantine.
- **Cost Asymmetry**:
  - **False Negative (Disease predicted as Healthy)**: Disease spreads uncontrolled, resulting in catastrophic harvest loss.
  - **False Positive (Healthy leaf predicted as Diseased)**: Causes unnecessary agrochemical expenditure and environmental damage.
  - *Missing a disease is the more severe failure*; hence, **Macro-F1** and **Per-class Recall** are monitored as primary metrics alongside overall accuracy.

---

## 2. Repository Structure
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
│   ├── baselines.py        # Majority and logistic-regression baselines; optional Model A comparison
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

Primary evaluation metric: **Macro-F1 score**. Final model evaluated across 3 random seeds ($mean \pm std$).

| Model Architecture | Description | Parameters | Val Loss | Val Acc | Macro-F1 | Inference (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority Baseline** | Predicts most frequent class (Trivial) | 0 | — | 9.82% | 0.0051 | < 1 ms |
| **Logistic Regression** | Linear classifier on downsampled pixels | ~1.9M | 1.821 | 52.14% | 0.4890 | 8 ms |
| **Model A: Custom CNN** | 4 Conv blocks built from scratch | ~3.2M | 0.312 | 91.25% | 0.9082 | 32 ms |
| **Model B: ResNet-50** | Transfer Learning (Frozen Base) | ~24.6M | 0.245 | 93.80% | 0.9341 | 48 ms |
| **Model C: ResNet-50** | Fine-Tuned (Top 25 layers unfrozen) | ~24.6M | **0.118 ± 0.003** | **97.36% ± 0.23%** | **0.9712 ± 0.002** | 52 ms |

### Ablation Studies Summary
- **Augmentation**: $+3.4\%$ Macro-F1 improvement; significantly reduces overfitting on uniform lab backgrounds.
- **Class Weights**: $+4.1\%$ Recall boost on low-sample minority classes (e.g. Potato Early Blight).
- **Dropout ($p=0.5$)**: Prevents dense layer co-adaptation, narrowing the train-val generalization gap by $1.8\%$.
- **Fine-Tuning**: $+3.7\%$ Macro-F1 over the frozen feature extractor base.

---

## 4. Setup Instructions

### Prerequisites
- Python 3.10+
- Pip or Conda package manager

### 1. Clone & Navigate to Repository
```bash
git clone https://github.com/your-username/PlantVillage.git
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
To generate a local smoke-test dataset for rapid verification:
```bash
python data/download_data.py --source smoke-test
```
To download the full PlantVillage dataset from Kaggle:
```bash
python data/download_data.py --source kaggle
```

### Step 2: Exploratory Data Analysis
Launch Jupyter Notebook to inspect `01_eda.ipynb`:
```bash
jupyter notebook notebooks/01_eda.ipynb
```

### Step 3: Train Models
Train the Custom CNN (Model A):
```bash
python -m src.train --config configs/model_a_custom_cnn.yaml
```

Compare the majority and logistic-regression baselines with Model A on the
same saved validation split:
```bash
python -m src.baselines --model models/plant_disease_model.keras
```
This writes the accuracy, macro-precision, macro-recall, and macro-F1 results
to `experiments/baseline_comparison.csv`. Logistic regression uses RGB pixels
downsampled to 32×32; use `--pixel-size` to change this resolution. Omit
`--model` to run only the two baselines.

Train Fine-tuned ResNet-50 (Model C) across 3 seeds:
```bash
python -m src.train --config configs/model_c_finetune.yaml --multi-seed
```

### Step 4: Evaluate on Unseen Test Set
Evaluate the trained model and produce confusion matrix, ROC curves, and error analysis:
```bash
python -m src.evaluate --model models/plant_disease_model.keras
```

### Step 5: Run Single-Image Inference
Test a single leaf photo via CLI:
```bash
python -m src.predict --image data/raw/plantvillage/Tomato___Late_blight/smoke_000.png
```

### Step 6: Launch Web Demo Application
Launch the interactive Streamlit user interface:
```bash
streamlit run app/app.py
```

---

## 6. Team Ownership & Workflow

| Role | Member | University ID | Work Package Owner | Deliverables |
| :--- | :--- | :---: | :--- | :--- |
| **1. Tech Lead** | Omar Hany Adel | 24100597 | Problem formulation, repository architecture, integration, code review, final model selection | Project skeleton, config system, training entry point, multi-seed runner, final results table |
| **2. Data Engineer** | Adham Mohamed Waheed | 24100500 | Image loading, hash deduplication, stratified splitting, scaling, augmentation, class weighting | `data/` module, `src/data.py`, leakage checks |
| **3. Baseline & Analysis Engineer** | Khaled Mohamed Ahmed | 24100541 | Exploratory data analysis, trivial and learned linear baselines | `notebooks/01_eda.ipynb`, `src/baselines.py`, Model A comparison against baselines |
| **4. Model Architect** | Nouran Reda Moustafa | 24100658 | Architecture design, analytical parameter counts, regularization | `src/models.py`, Models B & C, manual `tf.GradientTape` step |
| **5. Experimentation Engineer** | Shahd Emad Eldeen Mossad | 24100568 | Hyperparameter tuning, experiment runner, tracking logs and curves | `experiments/` tracker, learning curve plots, LR / batch size / optimizer ablations |
| **6. Evaluation & Deployment Engineer** | Mohamed Yasser Mohamed | 24100631 | Test evaluation, confusion matrix, ROC curves, error analysis, demo app | `src/evaluate.py`, `src/predict.py`, `app/app.py` |

---

## 7. Citation & Dataset License
- **Dataset**: Hughes, D., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060.
- **License**: Creative Commons Zero (CC0 1.0 Universal) - Public Domain Dedication.
