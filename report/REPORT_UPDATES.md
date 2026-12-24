# Changes to Apply to the Report PDF Before `v1.0`

The current `AIE231_PlantVillage_Report.pdf` was written before the final Colab run. Rubric 7.3 checks that the numbers in the report are found in the repository with the same value, and 7.4 requires an AI-use statement. Apply the changes below, regenerate the PDF and the slides, and commit them.

## 1. Add an AI-tools statement (rubric 7.4; the current PDF has none)

Put it at the end of Section 8 or Section 9. Each member must check that it is true for their own work package and edit it; do not keep a sentence that is not true.

> **Use of AI tools.** AI coding assistants were used as help, not as authors. We used Claude Code to audit the repository against the course specification and rubric, to fix a Keras 3 import error in `src/train.py`, to refactor `src/data.py` so that training, the tf.data pipeline and inference share one preprocessing function, to add the `--resume` option for the 3-seed run (`src/train.py`), the `--reuse-reference` option of the ablation runner (`src/utils/experiments.py`) and the Google Drive checkpointing of notebook 06, to write `src/utils/feature_cache.py`, `src/utils/frozen_head.py`, `configs/frozen_head_study.yaml` and `tests/test_frozen_head.py` and launch their runs (`FH_*` in the log), and to draft `src/utils/reproduce.py`, `src/utils/hand_counts.py`, `tests/test_hand_counts.py`, `experiments/notebooks/06_colab_full_pipeline.ipynb`, `experiments/ABLATIONS_AND_CURVES.md` and `report/SPEC_COMPLIANCE.md`. Every file was reviewed, run and tested by its owner, who can explain each line. [Members: add any other tool and where you used it, for example for code completion or for wording the report.] All experiments, numbers and conclusions come from runs logged in `experiments/experiment_log.csv`.

## 2. Replace numbers after the Colab run (rubric 7.3)

| Report place | Current content | Replace with (file in the repository) |
|---|---|---|
| Results table, Model A | "run on Colab" | `experiments/experiment_log.csv` row `A_custom_cnn_final`; test row in `experiments/evaluation/test_model_comparison.csv` |
| Results table, Model C | single seed 98.32 % | mean ± std from `experiments/model_c_resnet50_finetuned_multiseed_summary.json` |
| Test metrics of the final model | VGG16 94.39 % on 8,146 images | `experiments/evaluation/test_metrics.json` (final model) |
| Baselines on the test set | 8,151-image split | the same `test_model_comparison.csv` as the final model, so every row uses one test set |
| Error analysis (Section 6) | VGG16 confusions | `experiments/evaluation/confusion_pairs.csv` and `misclassified_images.csv` of the final model; keep 20 samples with their predicted probabilities |
| Per-class recall with / without class weights | missing | `experiments/class_weights_per_class_recall_comparison.csv` (add one figure or table) |
| Inference time and model size (Section 7) | | output of `python -m src.predict --image ...` on the final model |

Keep the earlier VGG16 study in the report as a side study, labelled as a different split.

## 3. Model selection paragraph (rubric 4, test-set rule)

> The final model was chosen on validation macro-F1 only: [Model C, 0.xxxx ± 0.xxxx over seeds 42, 123, 999] against Model A [0.xxxx] and Model B [0.xxxx]. The test set was used once, after this choice, by `python -m src.evaluate --all-models --include-baselines`.

## 4. Experiments section (rubric 4.3, 4.4)

Use `experiments/ABLATIONS_AND_CURVES.md`: one question, the fixed settings, the result table and the conclusion for each of the four ablations, and the overfitting / underfitting reading of the curves. State there that the VGG16 ablations ran for 2 epochs on a 20 % subset and why their dropout and augmentation results are not used for decisions.

## 5. Methodology section (rubric 3.2)

Replace "ImageNet backbone sum" and "reported by Keras" with the per-block tables in `report/param_count.md` §4 (ResNet-50, VGG16 and the Model C trainable split, all matching `model.summary()`).

## 6. Pitch and demo (rubric 6.2, 8.2)

- At the start of the pitch, run `python -m src.utils.reproduce` in a new Colab session (fresh clone). Time it once beforehand and write the time in the README.
- In the demo, run one leaf photo the model has never seen (for example a photo taken with a phone), then open one failure case with "Inspect Real Failure Case (Held-Out Test)" in `app/app.py`.
- Upload the demo video to Canvas.

## 7. Limitation to state in Section 8 (preprocessing change)

Notebooks `03_model_architect_experiments.ipynb` and `04_hyperparameter_tuning.ipynb` were run when `src.data.create_dataset` resized with `tf.image.resize` and `create_augmentation` used rotation factor 0.08 and zoom ±0.10. Both now follow the training pipeline (PIL bilinear resize through `preprocess_pil_image`; rotation ±20°, zoom-in up to 15 %). The logged numbers from those notebooks are kept as they were run; re-running them gives slightly different values. Write one sentence about this so the numbers in the report still match the logged runs.

## 8. Changes from the proposal to state in the report

- **Minority-class augmentation:** the proposal planned class weights *and* minority-class augmentation. Only class weights were implemented; their effect on per-class recall goes to `experiments/class_weights_per_class_recall_comparison.csv` (written by notebook 06 step 5b). Say this in Section 4 and list minority oversampling as future work in Section 8.
- **Near-duplicates:** the split groups resized, re-compressed, rotated and flipped copies of a leaf by an orientation-invariant dHash (`src/data.py::compute_image_hash`). Describe it in Section 4. Splits made before this change (the VGG16 study, the earlier baseline test rows) used a hash that missed rotated and flipped copies; the final numbers from notebook 06 use the new split.
- **Model C:** "last block unfrozen" is implemented as the last 25 ResNet-50 layers (two full conv5 bottleneck blocks plus the expand convolution of conv5_block1), with BatchNorm frozen and `lr = 5e-5`.

## 9. File paths to update in the report and slides

The repository now follows the tree in specification §6.1 exactly: `src/` holds the five core files and `notebooks/` holds only `01_eda` and `02_results`. The report and slides PDFs still name the old locations:

| In the PDFs | Now |
|---|---|
| `src/config.py`, `src/baselines.py`, `src/experiments.py`, `src/optimize.py` | the same file under `src/utils/` |
| `src/run_experiments.py --suite ablations` | `python -m src.utils.experiments --study ablations` |
| `notebooks/03_…`, `04_…`, `05_…`, `06_….ipynb` | the same file under `experiments/notebooks/` |

`python -m src.train --reproduce`, `python -m src.predict --image …` and `python -m src.evaluate …` are unchanged.
