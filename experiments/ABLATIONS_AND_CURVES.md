# Ablation Studies and Learning-Curve Interpretation

**Owners:** Nouran Reda Moustafa (Role 4: dropout, frozen vs fine-tuned, width), Adham Mohamed Waheed (Role 2: augmentation, class weights), Shahd Emad Eldeen Mossad (Role 5: VGG16 study and log).

Every number below is copied from a file in this repository; the source is given under each table. Each ablation changes **one** factor from a fixed reference and keeps everything else the same (split, seed 42, optimizer, learning rate, batch size, epochs). All numbers are on the **validation** set; the test set was not used for any of these decisions.

## Ablation 1: Does Dropout reduce overfitting?

Reference: Model B, frozen ResNet-50, Dense 512, Adam `lr=1e-3`, batch 32, 10 epochs, class weights on.

| Run | Dropout | Train acc | Val loss | Val acc |
|---|---:|---:|---:|---:|
| `B_dropout_0.5` | 0.5 | 96.19 % | **0.0845** | 97.42 % |
| `B_dropout_0.0` | 0.0 | 99.22 % | 0.1127 | 97.45 % |

Source: `experiments/experiment_log.csv`.

**Conclusion.** Without dropout the head fits the training set almost perfectly (99.22 %) while validation loss rises by 33 % (0.0845 → 0.1127) and validation accuracy does not improve. That widening train/validation gap is overfitting, so Dropout 0.5 is kept.

The 2-epoch VGG16 repeat (`ABL_dropout_on` vs `ABL_dropout_off` in `experiments/vgg16_study/ablation_studies.csv`) points the other way (macro-F1 0.4168 → 0.6252 without dropout). Its curves (`vgg16_study/curves/ABL_dropout_off_learning_curves.png`) show both losses still falling steeply after 2 epochs: the model is **underfitting**, and in that regime dropout only slows learning. We therefore rely on the 10-epoch ResNet-50 result and report the VGG16 one as a limitation of short runs.

## Ablation 2: Do class weights help the rare classes?

Reference: VGG16 frozen base, Dense 256, Dropout 0.5, augmentation on, Adam `lr=1e-4`, batch 32, 2 epochs, 20 % training subset.

| Run | Class weights | Val acc | Val macro-F1 |
|---|---|---:|---:|
| `ABL_weights_on` | balanced | 52.80 % | **0.4168** |
| `ABL_weights_off` | none | **57.51 %** | 0.3640 |

Source: `experiments/vgg16_study/ablation_studies.csv`.

**Conclusion.** Removing class weights raises accuracy by 4.7 points but lowers macro-F1 by 0.053: the model gains on the large classes and loses on the small ones. Our primary metric is macro-F1 because a missed disease in a rare class costs as much as in a common one, so class weights are kept. The per-class recall table for this ablation on the full split is `experiments/class_weights_per_class_recall_comparison.csv` (written by step 5b of `experiments/notebooks/06_colab_full_pipeline.ipynb`).

## Ablation 3: Does training-only augmentation help?

Same reference as Ablation 2.

| Run | Augmentation | Val acc | Val macro-F1 |
|---|---|---:|---:|
| `ABL_aug_on` | on (training set only; see `experiments/notebooks/04_hyperparameter_tuning.ipynb`) | 52.80 % | 0.4168 |
| `ABL_aug_off` | none | **55.59 %** | **0.4549** |

Source: `experiments/vgg16_study/ablation_studies.csv`.

**Conclusion.** After 2 epochs augmentation lowers macro-F1 by 0.038. Like Ablation 1, this is an underfitting regime: augmentation makes each epoch harder, so it pays off only once the model has trained long enough to start memorising. PlantVillage photos are taken on a uniform background, so the validation set looks like the un-augmented training set and gives augmentation little room to help in-domain. We keep augmentation because the deployed model will see field photos with other angles and lighting; `python -m src.evaluate --external-dataset data/external/plantdoc` can test that claim on PlantDoc. We state that this ablation does not show an in-domain gain.

## Ablation 4: Frozen base vs fine-tuned base

Reference: ResNet-50, Dense 512, Dropout 0.5, 10 epochs, class weights on.

| Run | Base | Learning rate | Trainable params | Val loss | Val acc | Best val acc |
|---|---|---:|---:|---:|---:|---:|
| `B_frozen` (Model B) | frozen | 1e-3 | 1,068,582 | 0.0735 | 97.67 % | 97.67 % |
| `C_finetuned` (Model C) | last 25 layers trainable, BN frozen | 5e-5 | 11,038,246 | **0.0665** | **98.32 %** | **98.96 %** |

Source: `experiments/experiment_log.csv`; trainable counts derived by hand in `report/param_count.md` §4.3.

**Conclusion.** Fine-tuning the last ResNet-50 stage lowers validation loss by 10 % and raises accuracy by 0.65 points. The ImageNet features of the last stage are generic (textures and shapes of everyday objects), and adapting them to leaf lesions helps. The small learning rate and frozen BatchNorm keep the pretrained weights from being destroyed in the first epochs. The VGG16 repeat agrees (`ABL_finetuned`: macro-F1 0.4168 → 0.7356).

This is not a single-factor change: Model C also uses a smaller learning rate, and that is part of the fine-tuning recipe in the spec (§3.4, "small learning rate").

## Extra: architecture width (Dense units)

| Run | Dense units | Params | Val loss | Val acc |
|---|---:|---:|---:|---:|
| `B_units_256` | 256 | 24,122,022 | **0.0648** | **97.97 %** |
| `B_frozen` | 512 | 24,656,294 | 0.0735 | 97.67 % |
| `B_units_1024` | 1024 | 25,724,838 | 0.1051 | 96.93 % |

**Conclusion.** A wider head does not help: 1024 units overfits (highest validation loss). 256 and 512 are within 0.3 points.

## Learning curves: overfitting or underfitting?

| Run | Curve file | What the curves show |
|---|---|---|
| VGG16 final, seed 42 (5 epochs) | `vgg16_study/curves/FINAL_seed_42_learning_curves.png` | Validation loss (0.31 → 0.19) stays **below** training loss (1.16 → 0.38) and validation accuracy (≈ 0.94) above training accuracy (≈ 0.88) for all epochs. That is **not** overfitting: dropout and augmentation are active only during training, which makes the training numbers worse. Both curves are still improving at epoch 4, so the model is slightly **underfit**; more epochs would help. |
| VGG16 ablations (2 epochs) | `vgg16_study/curves/ABL_*_learning_curves.png` | Both losses fall steeply and have not flattened: clear **underfitting**. This is why Ablations 1 and 3 on VGG16 are not used for decisions. |
| ResNet-50, no dropout (10 epochs) | `experiment_log.csv` row `B_dropout_0.0` | Train accuracy 99.22 % vs validation 97.45 %, validation loss above the dropout run: the start of **overfitting**. |
| Models A, B, C final runs | `curves/*_learning_curves.png` (written by `src/train.py`, notebook 06) | To be interpreted after the Colab run. |

## 3-seed result

| Configuration | Seeds | Val accuracy | Val macro-F1 |
|---|---|---:|---:|
| VGG16 frozen, `lr=1e-3`, batch 32, 5 epochs | 21, 42, 84 | 93.56 % ± 0.48 % | 0.9201 ± 0.0058 |
| Model C, final configuration | 42, 123, 999 | `experiments/model_c_resnet50_finetuned_multiseed_summary.json` (notebook 06, step 6) | same file |
