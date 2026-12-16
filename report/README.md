# Project Reports and Presentation Materials
**Coordinator & Integration:** Omar Hany Adel (`24100597`) — *Role 1: Tech Lead*  
*(Each team member writes and presents the report section for their own work package.)*

This folder stores the final academic report (`PDF`, 8–10 pages IEEE format), presentation slides, and hand-computed parameter verification ([`param_count.md`](param_count.md)).

## Expected Deliverables in `report/`
- `param_count.md`: Hand-computed layer-by-layer parameter counts for Models A, B, and C verified against `model.summary()`.
- `AIE231_PlantVillage_Report.pdf`: Final 8–10 page IEEE technical report (Week 14 submission).
- `AIE231_PlantVillage_Slides.pdf` (or `.pptx`): Final team presentation slides for the Week 14 defense.
*(Note: The original Week 9 proposal PDF `AIE231___Project_Proposal (2) (1).pdf` is preserved at the repository root.)*

## Report Section Ownership & Contribution Table

| Role | Member (ID) | Work Package (Owner) | Files Owned | Neural-Network Contribution |
| :--- | :--- | :--- | :--- | :--- |
| **1. Tech Lead** | **Omar Hany Adel** (`24100597`) | Problem formulation, repository structure, integration, code review, final model selection | `README.md`, `requirements.txt`, `pytest.ini`, `configs/default_config.yaml`, `configs/model_c_finetune.yaml`, `src/config.py`, `src/train.py`, `notebooks/02_results.ipynb`, `notebooks/06_colab_full_pipeline.ipynb`, `.github/workflows/ci.yml` | Trains final Model C across 3 seeds (`42, 123, 999`) & owns the final results table |
| **2. Data Engineer** | **Adham Mohamed Waheed** (`24100500`) | Data loading, cleaning, deduplication, splitting, scaling, imbalance handling, augmentation | `data/download_data.py`, `data/README.md`, `src/data.py`, `configs/ablation_no_augmentation.yaml`, `configs/ablation_no_class_weights.yaml`, `tests/test_repo_and_data.py` | Runs imbalance (class weights) and augmentation ablations; implements `verify_no_leakage()` |
| **3. Baseline & Analysis Engineer** | **Khaled Mohamed Ahmed** (`24100541`) | EDA and both baselines (Majority-class & Logistic Regression) | `notebooks/01_eda.ipynb`, `notebooks/05_baselines_and_model_a.ipynb`, `src/baselines.py`, `configs/model_a_custom_cnn.yaml` | Trains Model A (Custom CNN) and compares it against both baselines |
| **4. Model Architect** | **Nouran Reda Moustafa** (`24100658`) | Architecture design, hand parameter counts, regularization | `src/models.py`, `report/param_count.md`, `notebooks/03_model_architect_experiments.ipynb`, `configs/model_b_transfer.yaml`, `configs/model_b_vgg16_transfer.yaml`, `configs/ablation_no_dropout.yaml`, `tests/test_models_and_pipeline.py` | Runs architecture width & regularization ablations (Models B & C), writes `tf.GradientTape` step |
| **5. Experimentation Engineer** | **Shahd Emad Eldeen Mossad** (`24100568`) | Hyperparameter tuning and experiment tracking | `src/experiments.py`, `src/run_experiments.py`, `experiments/experiment_log.csv`, `experiments/curves/`, `notebooks/04_hyperparameter_tuning.ipynb` | Runs learning-rate, batch-size, and optimizer studies (`LR_1..3`, `BS_1..3`, `OPT_1..3`) |
| **6. Evaluation & Deployment Engineer** | **Mohamed Yasser Mohamed** (`24100631`) | Test-set evaluation, error analysis, inference pipeline, live demo | `src/evaluate.py`, `src/predict.py`, `app/app.py`, `app/README.md`, `models/README.md` | Produces confusion matrix, OvR ROC-AUC curves, and `>= 20` failure-case error analysis |

## Report Outline (IEEE Format, 8–10 Pages)
1. **Abstract** *(Omar Hany Adel)*
2. **Introduction & Problem Statement** *(Omar Hany Adel)*
3. **Dataset & Exploratory Analysis** *(Khaled Mohamed Ahmed & Adham Mohamed Waheed)*
4. **Methodology (Preprocessing, Baselines, Architectures, Hand Parameter Counts)** *(Adham Mohamed Waheed, Khaled Mohamed Ahmed, Nouran Reda Moustafa)*
5. **Experiments (Setup, Hyperparameter Tuning, Ablation Studies)** *(Shahd Emad Eldeen Mossad, Nouran Reda Moustafa, Adham Mohamed Waheed)*
6. **Results & Error Analysis** *(Omar Hany Adel & Mohamed Yasser Mohamed)*
7. **Deployment (Inference Pipeline & Streamlit Demo)** *(Mohamed Yasser Mohamed)*
8. **Limitations, Ethical Considerations & Future Work** *(All Members)*
9. **Team Contributions Table** *(All Members)*
10. **References**
