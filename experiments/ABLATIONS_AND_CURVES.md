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

**Conclusion.** Removing class weights raises accuracy by 4.7 points but lowers macro-F1 by 0.053: the model gains on the large classes and loses on the small ones. Our primary metric is macro-F1 because a missed disease in a rare class costs as much as in a common one, so class weights are kept. This result comes from a short run on 20 % of the data; the full-data study below does not repeat the macro-F1 gain.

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

## Full-data study on Model B (24 December 2026)

Reference `FH_REF`: frozen ResNet-50, Dense 512, Dropout 0.5, Adam `lr=1e-3`, batch 32, class weights on, no augmentation, early stopping on validation loss (patience 3, at most 15 epochs), seed 42. All 37,928 training images, 8,146 validation images. Each run changes one factor. Author of the runs: Omar Hany Adel.

| Factor | Run | Value | Val loss | Val acc | Val macro-F1 | Change |
|---|---|---|---:|---:|---:|---:|
| Reference | `FH_REF` | | 0.0851 | 97.37 % | 0.9666 | |
| Learning rate | `FH_LR_0.0003` | 3e-4 | 0.0557 | 98.43 % | 0.9804 | +0.0138 |
| Learning rate | `FH_LR_0.0001` | **1e-4** | **0.0487** | **98.58 %** | **0.9817** | **+0.0151** |
| Batch size | `FH_BS_64` | 64 | 0.0792 | 97.51 % | 0.9709 | +0.0043 |
| Batch size | `FH_BS_128` | 128 | 0.0609 | 98.12 % | 0.9765 | +0.0099 |
| Optimizer | `FH_OPT_SGD` | SGD | 0.1785 | 95.70 % | 0.9469 | -0.0197 |
| Optimizer | `FH_OPT_SGD_MOMENTUM` | SGD + momentum 0.9 | 0.0672 | 98.02 % | 0.9770 | +0.0104 |
| Dense units | `FH_UNITS_256` | 256 | 0.0752 | 97.67 % | 0.9704 | +0.0038 |
| Dense units | `FH_UNITS_1024` | 1024 | 0.0738 | 97.83 % | 0.9728 | +0.0062 |
| Dropout | `FH_DROPOUT_0.0` | none | 0.1048 | 96.71 % | 0.9601 | -0.0065 |
| Class weights | `FH_CLASSWEIGHTS_FALSE` | none | 0.0699 | 97.89 % | 0.9710 | +0.0044 |

Source: `experiments/frozen_head/study_results.csv`.

**Conclusions.**
- **Learning rate** matters most. At 1e-3 the validation loss stops improving after epoch 4; at 1e-4 it still improves at epoch 15. The larger batch and SGD with momentum also beat the reference, which fits the same reading: the reference step is too large. We chose 1e-4.
- **Optimizer.** Plain SGD at 1e-3 is still improving at epoch 15 (training loss 0.27, validation loss 0.18), so it is underfitting, not worse in principle.
- **Dropout.** Without it the best epoch is the first one: training loss then falls to 0.05 while validation loss rises from 0.105 to 0.114. That is overfitting, so dropout 0.5 stays.
- **Class weights** did *not* raise macro-F1 here (0.9666 with, 0.9710 without). They raised mean recall of the five rarest classes from 0.943 to 0.959 (`Raspberry___healthy` 0.88 to 0.96, `Potato___healthy` 0.83 to 0.88), but lowered `Corn Gray leaf spot` from 0.92 to 0.79 and `Tomato Early blight` from 0.89 to 0.81. Both are confused with a look-alike disease of the same crop, and with one seed we cannot say how much of that drop comes from the weights. `Potato___healthy` has 24 validation images, so one image is 4 points of recall. We kept class weights because they were part of the reference before the study and the gain without them is one seed only; this is a limitation, not a proven benefit. Per-class table: `experiments/class_weights_per_class_recall_comparison.csv`.

One seed per run: differences below about 0.005 should not be over-read.

## Learning curves: overfitting or underfitting?

| Run | Curve file | What the curves show |
|---|---|---|
| VGG16 final, seed 42 (5 epochs) | `vgg16_study/curves/FINAL_seed_42_learning_curves.png` | Validation loss (0.31 → 0.19) stays **below** training loss (1.16 → 0.38) and validation accuracy (≈ 0.94) above training accuracy (≈ 0.88) for all epochs. That is **not** overfitting: dropout and augmentation are active only during training, which makes the training numbers worse. Both curves are still improving at epoch 4, so the model is slightly **underfit**; more epochs would help. |
| VGG16 ablations (2 epochs) | `vgg16_study/curves/ABL_*_learning_curves.png` | Both losses fall steeply and have not flattened: clear **underfitting**. This is why Ablations 1 and 3 on VGG16 are not used for decisions. |
| ResNet-50, no dropout (10 epochs) | `experiment_log.csv` row `B_dropout_0.0` | Train accuracy 99.22 % vs validation 97.45 %, validation loss above the dropout run: the start of **overfitting**. |
| Model B final, seed 42 (15 epochs) | `frozen_head/curves/FH_FINAL_seed42_learning_curves.png` | Validation loss reaches 0.0487 at epoch 15 while training loss is 0.0254. The gap is small and validation loss has not turned up, so there is no harmful **overfitting**. In seeds 123 and 999 the best epoch is 14 and validation loss rises slightly at 15, which is where early stopping is useful. |
| Models A and C final runs | `curves/*_learning_curves.png` (written by `src/train.py`) | Training on the full data is running; to be written from the finished curves. |

## 3-seed result

| Configuration | Seeds | Val accuracy | Val macro-F1 |
|---|---|---:|---:|
| VGG16 frozen, `lr=1e-3`, batch 32, 5 epochs | 21, 42, 84 | 93.56 % ± 0.48 % | 0.9201 ± 0.0058 |
| **Model B, `lr=1e-4`, batch 32, Dense 512, Dropout 0.5** | 42, 123, 999 | 98.52 % ± 0.07 % | **0.9807 ± 0.0009** |
| Model C, final configuration | 42, 123, 999 | `experiments/model_c_resnet50_finetuned_multiseed_summary.json` (notebook 06, step 6) | same file |
