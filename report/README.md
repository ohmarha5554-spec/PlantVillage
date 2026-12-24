# Project Reports and Presentation Materials
**Coordinator & Integration:** Omar Hany Adel (`24100597`) — *Role 1: Tech Lead*  
*(Each team member writes and presents the report section for their own work package.)*

This folder stores the final academic report (`PDF`, 8–10 pages IEEE format), presentation slides, and hand-computed parameter verification ([`param_count.md`](param_count.md)).

## Expected Deliverables in `report/`
- `param_count.md`: Hand-computed layer-by-layer parameter counts for Models A, B, and C verified against `model.summary()`.
- `AIE231_PlantVillage_Report.pdf`: Final 8–10 page IEEE technical report (Week 14 submission).
- `AIE231_PlantVillage_Slides.pdf` (or `.pptx`): Final team presentation slides for the Week 14 defense.
*(The Week 9 proposal is in `report/AIE231_Project_Proposal.pdf`.)*

## Report Section Ownership & Contribution Table

| Role | Member (ID) | Work Package (Owner) | Files Owned | Neural-Network Contribution |
| :--- | :--- | :--- | :--- | :--- |
| **1. Tech Lead** | **Omar Hany Adel** (`24100597`) | Problem formulation, repository structure, integration, code review, final model selection | `README.md`, `requirements.txt`, `pytest.ini`, `configs/default_config.yaml`, `configs/model_c_finetune.yaml`, `src/utils/config.py`, `src/train.py`, `notebooks/02_results.ipynb`, `experiments/notebooks/06_colab_full_pipeline.ipynb`, `.github/workflows/ci.yml` | Trains final Model C across 3 seeds (`42, 123, 999`) & owns the final results table |
| **2. Data Engineer** | **Adham Mohamed Waheed** (`24100500`) | Data loading, cleaning, deduplication, splitting, scaling, imbalance handling, augmentation | `data/download_data.py`, `data/README.md`, `src/data.py`, `configs/ablation_no_augmentation.yaml`, `configs/ablation_no_class_weights.yaml`, `tests/test_repo_and_data.py` | Runs imbalance (class weights) and augmentation ablations; implements `verify_no_leakage()` |
| **3. Baseline & Analysis Engineer** | **Khaled Mohamed Ahmed** (`24100541`) | EDA and both baselines (Majority-class & Logistic Regression) | `notebooks/01_eda.ipynb`, `experiments/notebooks/05_baselines_and_model_a.ipynb`, `src/utils/baselines.py`, `configs/model_a_custom_cnn.yaml` | Trains Model A (Custom CNN) and compares it against both baselines |
| **4. Model Architect** | **Nouran Reda Moustafa** (`24100658`) | Architecture design, hand parameter counts, regularization | `src/models.py`, `report/param_count.md`, `experiments/notebooks/03_model_architect_experiments.ipynb`, `configs/model_b_transfer.yaml`, `configs/model_b_vgg16_transfer.yaml`, `configs/ablation_no_dropout.yaml`, `tests/test_models_and_pipeline.py` | Runs architecture width & regularization ablations (Models B & C), writes `tf.GradientTape` step |
| **5. Experimentation Engineer** | **Shahd Emad Eldeen Mossad** (`24100568`) | Hyperparameter tuning and experiment tracking | `src/utils/experiments.py`, `experiments/experiment_log.csv`, `experiments/curves/`, `experiments/notebooks/04_hyperparameter_tuning.ipynb` | Runs learning-rate, batch-size, and optimizer studies (`LR_1..3`, `BS_1..3`, `OPT_1..3`) |
| **6. Evaluation & Deployment Engineer** | **Mohamed Yasser Mohamed** (`24100631`) | Test-set evaluation, error analysis, inference pipeline, live demo | `src/evaluate.py`, `src/predict.py`, `app/app.py`, `app/README.md`, `models/README.md` | Produces confusion matrix, OvR ROC-AUC curves, and `>= 20` failure-case error analysis |

## AI Usage Statement (rubric 7.4; also goes into the report PDF, end of Section 8 or 9)
**Use of AI tools.** AI coding assistants were used as help, not as authors. We used Claude Code to audit the repository against the course specification and rubric, to fix a Keras 3 import error in `src/train.py`, to refactor `src/data.py` so that training, the tf.data pipeline and inference share one preprocessing function, to add the `--resume` option for the 3-seed run (`src/train.py`), the `--reuse-reference` option of the ablation runner (`src/utils/experiments.py`) and the Google Drive checkpointing of notebook 06, to write `src/utils/feature_cache.py`, `src/utils/frozen_head.py`, `configs/frozen_head_study.yaml` and `tests/test_frozen_head.py` and launch their runs (`FH_*` in the log), and to draft `src/utils/reproduce.py`, `src/utils/hand_counts.py`, `tests/test_hand_counts.py`, `experiments/notebooks/06_colab_full_pipeline.ipynb`, `experiments/ABLATIONS_AND_CURVES.md` and `report/SPEC_COMPLIANCE.md`. Every file was reviewed, run and tested by its owner, who can explain each line. [Members: add any other tool and where you used it, for example for code completion or for wording the report.] All experiments, numbers and conclusions come from runs logged in `experiments/experiment_log.csv`.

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
