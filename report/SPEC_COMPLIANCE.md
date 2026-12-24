# AIE231 Rubric Compliance Checklist

**Maintainer:** Omar Hany Adel (Role 1, Tech Lead). Last audit: 2026-12-24, against the *AIE231 Student Rubric for the Final Discussion* (20 marks + 5 bonus).

Status: ✅ evidence is in the repository · ⏳ needs the running training of Models A and C · ✍️ needs a team action (report, commits, demo).

## 1. Problem formulation and EDA (2)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 1.1 Problem statement and task | 0.5 | README §1: user (farmers / extension officers), 38-way softmax, input `(224, 224, 3)`, categorical cross-entropy, cost of false negatives | ✅ |
| 1.2 Primary metric justified | 0.5 | Macro-F1, justified by the 36× imbalance and the cost of missing a disease (README §1, `01_eda.ipynb`); per-class recall is secondary | ✅ |
| 1.3 EDA checks | 0.5 | `notebooks/01_eda.ipynb`: class distribution, corrupt files (missing data), exact/perceptual duplicates, size outliers, RGB ranges & correlations, samples per class | ✅ |
| 1.4 Findings linked to decisions | 0.5 | `01_eda.ipynb` §9, finding → decision table | ✅ |

## 2. Data engineering and baselines (2)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 2.1 Correct split | 0.5 | `src/data.py::split_dataset`: stratified 70/15/15; near-duplicates grouped by an orientation-invariant dHash (`compute_image_hash`: resized, re-compressed, rotated and flipped copies of one leaf share a hash, tested in `tests/test_repo_and_data.py`) so one leaf never crosses splits; fixed seed | ✅ |
| 2.2 No leakage in preprocessing | 0.5 | Pixel scaling only (no fitted scaler); class weights from `train_df` only; augmentation only in the training generator; `verify_no_leakage()` | ✅ |
| 2.3 Cleaning and data-specific steps | 0.5 | Corrupt/duplicate handling with reasons; class weights; ≥ 2 augmentations; **per-class recall effect** → `experiments/class_weights_per_class_recall_comparison.csv` Full-data effect and its limits: `experiments/ABLATIONS_AND_CURVES.md`. | ✅ |
| 2.4 Two baselines | 0.5 | `src/utils/baselines.py` (majority, logistic regression); every model compared with them in `test_model_comparison.csv` | ✅ (one shared test set of 8,210 images) |

## 3. Model architecture and technical depth (4)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 3.1 Three neural models | 1 | Models A, B, C in `src/models.py`; drawings and per-layer output shapes in `report/param_count.md` | ⏳ Model B done; full training of A is running, C follows |
| 3.2 Hand parameter counts | 1 | `report/param_count.md`: Model A per layer (§1), heads (§2), **ResNet-50 and VGG16 per block and Model C's trainable split (§4)**; `python -m src.utils.hand_counts` and `tests/test_hand_counts.py` check them against Keras | ✅ |
| 3.3 Design choices justified | 1 | `report/param_count.md` §3 (activation, softmax + CE, kernel, padding, pooling, units, BN freezing) | ✅ |
| 3.4 Regularization | 0.5 | Dropout 0.5 + `EarlyStopping(monitor="val_loss", patience=6)`; justified in `experiments/ABLATIONS_AND_CURVES.md` Ablation 1 | ✅ |
| 3.5 GradientTape step | 0.5 | `src/models.py::manual_train_step`; every `src.train` run prints the losses | ✅ |

## 4. Experimentation and ablation studies (3)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 4.1 Experiment log | 0.5 | `experiments/experiment_log.csv`, all required columns; `src/train.py` appends every run | ✅ |
| 4.2 One-factor-at-a-time tuning | 1 | LR {1e-3, 3e-4, 1e-4}, batch {32, 64, 128}, optimizer {SGD, SGD+momentum, Adam}, Dense units {256, 512, 1024} | ✅ all four studies on the full data, one factor at a time (`experiments/frozen_head/study_results.csv`) |
| 4.3 Four ablations with conclusions | 1 | `experiments/ABLATIONS_AND_CURVES.md`: dropout, class weights, augmentation, frozen vs fine-tuned (+ width) | ✅ |
| 4.4 Curves + 3-seed result | 0.5 | Curve reading in `ABLATIONS_AND_CURVES.md`; VGG16 3 seeds; **final Model C 3 seeds** | ✅ for Model B (0.9807 ± 0.0009); ⏳ A and C |

## 5. Evaluation and error analysis (2)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 5.1 Full metric set on the test set | 1 | `src/evaluate.py`: accuracy, CM, per-class P/R/F1, macro-F1, OvR ROC-AUC for the final model **and** baselines on the same `test.csv` | ✅ Model B and both baselines; ⏳ A and C |
| 5.2 Failure analysis (20 samples) | 0.5 | `misclassified_images.csv` & `failure_analysis_top20.csv` (probabilities, margin, category, `failure_reason`), `error_analysis_samples.png` | ⚠️ files are ready for the final model (139 errors, 20 in detail), but the reasons are written by rules in `src/evaluate.py`: a member must look at the 20 images and correct them |
| 5.3 Main confusion and one fix | 0.5 | `test_metrics.json → most_common_confusion.proposed_fix` | ✅ |

## 6. Code quality and reproducibility (2)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 6.1 Modular repository | 0.5 | Exact §6.1 tree (`src/` five core files + `src/utils/`, `notebooks/` two files, one YAML per run; enforced by `test_layout_matches_course_specification`); notebooks import from `src/` (tested); docstrings (tested); **one preprocessing function** `src.data.preprocess_pil_image` used by training (`DataFrameImageSequence`), the tf.data pipeline (`create_dataset`), baselines, evaluation and `src.predict`; `src/train.py` resolves every config path against the repo root (`src.utils.config.project_path`) | ✅ |
| 6.2 README commands and reproduction | 0.5 | Pinned `requirements.txt`; fixed seeds; **`python -m src.utils.reproduce`** fetches data + released model and prints MATCH per metric without retraining. Fixed: `src/train.py` crashed under the pinned Keras 3 (`from tensorflow.keras.callbacks import` → `tf.keras.callbacks`) | ⚠️ the trained model is not in git and `output.final_model_url` is empty, so the command fails on a fresh copy |
| 6.3 Commit history | 0.5 | Six members with commits; PRs #10–#16 | ❌ no commit under the account of Adham Mohamed Waheed (PR #2 was opened by adhamwaheed1, but its commit is by ohmarha5554-spec); 19 commits have only dots as message; of 15 merged pull requests only PR #1 has a review |
| 6.4 Inference pipeline | 0.5 | `src/predict.py` (raw image → same preprocessing → class + confidence, latency, size); `models/class_names.json`, `preprocessing_config.json` | ✅ |

## 7. Technical report (2)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 7.1 Structure and length | 0.5 | 10-page IEEE PDF with the ten sections | ✅ check that references are outside the 8–10 pages |
| 7.2 Figures and tables | 0.5 | Numbered figures and tables | ✍️ check every one is discussed in the text |
| 7.3 Numbers match the repository | 0.5 | ❌ the PDF still has the old numbers and old file paths |
| 7.4 Contributions, sources, AI use | 0.5 | Contribution table (Table IX), references | ⚠️ the PDF has a short AI statement; replace it with the full one after each member checks it |

## 8. Presentation and live demo (1)

| Item | Marks | Evidence | Status |
|---|---:|---|---|
| 8.1 Pitch | 0.5 | Slides in `report/` | ✍️ every member speaks, ≤ 10 min with the live run, include failures and lessons |
| 8.2 Demo | 0.5 | `app/app.py` with "Inspect Real Failure Case" | ✍️ unseen input ready, failure case shown, **video on Canvas** |

## 9. Individual defense (2 per member)

Each member opens their own file without help and explains why each choice was made (9.1), and answers one question on another member's part (9.2). Use the topic list on page 7 of the rubric; the files in the README ownership tree show who owns what.

## Bonus (up to 5)

| Track | Evidence | Status |
|---|---|---|
| Unit tests with CI | `.github/workflows/ci.yml`, `py_compile`, `hand_counts`, unittest + pytest | ✅ |
| Model size and speed optimisation | `src/utils/optimize.py` (TFLite FP32 / FP16 / INT8, integrated in `06_colab_full_pipeline.ipynb` Step 9b) | ⏳ failed on 24 December (laptop out of disk space and memory); run again on the final model |
| Second dataset | `--external-dataset data/external/plantdoc` (integrated in `06_colab_full_pipeline.ipynb` Step 9c) | ⏳ download fixed for Windows but not completed (same reason); run once and report |
| Deployed public demo | `app/app.py` (3-tab UI + optional remote model bootstrap), `app/requirements.txt`, `.streamlit/config.toml` | ✅ https://plantvillage-demo.vercel.app |

## Work packages per member (spec §4 and proposal §6)

| Role | Member | Spec / proposal asks for | Where it is | Status |
|---|---|---|---|---|
| 1. Tech Lead | Omar Hany Adel | Project skeleton, config file, training entry point, merges; trains the final model with 3 seeds; owns the final results table | repo tree, `configs/`, `src/utils/config.py`, `src/train.py` (`--multi-seed`, `--reproduce`), `src/utils/reproduce.py`, README results table | ⏳ 3-seed run: notebook 06 step 6 |
| 2. Data Engineer | Adham Mohamed Waheed | `data/` module and preprocessing pipeline with leakage checks; runs the class-imbalance and augmentation ablations | `data/download_data.py`, `src/data.py` (`verify_no_leakage`, near-duplicate hash, one shared `preprocess_pil_image`), class weights | ⏳ both ablations under his name: notebook 06 steps 5b and 5c (the logged augmentation ablation so far was run by Shahd in the VGG16 study) |
| 3. Baseline & Analysis | Khaled Mohamed Ahmed | EDA notebook, baseline scripts; trains Model A and compares it with the baselines | `notebooks/01_eda.ipynb`, `src/utils/baselines.py`, `experiments/notebooks/05_baselines_and_model_a.ipynb` | ⏳ Model A on the full data: notebook 06 step 4; comparison in step 8 |
| 4. Model Architect | Nouran Reda Moustafa | Models B and C, hand parameter counts, regularization; runs the architecture and regularization ablations; writes the GradientTape step | `src/models.py`, `src/utils/hand_counts.py`, `report/param_count.md`, runs `B_dropout_*`, `B_units_*`, `C_finetuned` | ✅ |
| 5. Experimentation | Shahd Emad Eldeen Mossad | Experiment runner, logging, learning-curve plots; runs the learning-rate, batch-size and optimizer studies | `src/utils/experiments.py`, `experiments/experiment_log.csv`, `experiments/curves/`, runs `LR_*`, `BS_*`, `OPT_*`, `VGG16_*` | ✅ |
| 6. Evaluation & Deployment | Mohamed Yasser Mohamed | `evaluate.py`, `predict.py`, demo app; confusion matrix, ROC and failure-case analysis for every model | `src/evaluate.py` (`--all-models --include-baselines`), `src/predict.py`, `app/app.py`, `src/utils/optimize.py` | ⏳ per-model artefacts for A, B, C: notebook 06 step 8 |

## Proposal commitments (`report/AIE231_Project_Proposal.pdf`)

| Proposal says | Repository | Status |
|---|---|---|
| 38-way softmax, categorical cross-entropy with class weights, 224×224 RGB, [0, 1] or model-specific preprocessing | `src/models.py` (`ImageNetPreprocessLayer` for B/C), `src/data.py` | ✅ |
| Primary metric macro-F1 with per-class recall; accuracy, CM, per-class P/R/F1, OvR ROC-AUC as secondary | `src/evaluate.py` | ✅ |
| Licence verified and cited | README §7 (CC BY-SA 3.0, Hughes & Salathé 2015) | ✅ |
| Imbalance: class weights **and minority-class augmentation**, per-class recall before and after | class weights + per-class recall table; minority-class oversampling was not implemented | ✍️ state the change in the report (`REPORT_UPDATES.md` §8) |
| Rotated / flipped copies of one leaf detected by hashing and kept in one split | orientation-invariant dHash in `compute_image_hash` | ✅ |
| Lab backgrounds → augmentation (rotation, flip, zoom, brightness) + limitation | `_augment_pil_image`, `configs/default_config.yaml` | ✅ write the limitation in report §8 |
| Visually similar diseases → per-class error analysis and one fix | `src/evaluate.py` failure categories, `most_common_confusion.proposed_fix` | ✅ |
| Corrupted files checked; resize to a fixed size | `find_corrupted_images`, `scan_and_catalog_dataset(skip_corrupted=True)` | ✅ |
| 70 / 15 / 15 stratified split; fitted preprocessing on train only; test used once | `split_dataset`, `calculate_class_weights(train_df)`, notebook 06 step 8 runs once | ✅ |
| Baselines: majority class, logistic regression on downsampled pixels | `src/utils/baselines.py` (32×32) | ✅ |
| Model C: last block unfrozen, small learning rate | last 25 ResNet-50 layers (= conv5_block2, conv5_block3 and the expand conv of conv5_block1), BN frozen, `lr=5e-5` | ✅ explain in the defense why 25 layers is "the last block" |
| LR ×3, batch ×3, SGD / SGD+momentum / Adam, one architecture factor; 4 ablations; 3 seeds | see rubric section 4 above | ✅ / ⏳ 3 seeds |
| Hand counts, GradientTape step, ≥ 20 errors, `predict.py` + Streamlit, inference time and size | rubric sections 3, 5, 6 above | ✅ |

## Order of work

1. Run `experiments/notebooks/06_colab_full_pipeline.ipynb` once on a T4 (steps 1–10), with `USE_DRIVE = True` so a disconnect loses nothing (Model C resumes with `--resume`; the ablations reuse the step-4 Model A run with `--reuse-reference`).
2. Commit its outputs (`experiments/`, curves, evaluation) from the owners' accounts; release the final model; set `final_model_url`.
3. Apply `report/REPORT_UPDATES.md`; regenerate the report and slides.
4. Run `python -m src.utils.reproduce` in a fresh Colab (notebook 06 step 11) and check that it prints MATCH.
5. Tag `v1.0`.
