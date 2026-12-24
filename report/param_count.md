# Hand-Computed Parameter Counts (Models A, B, and C)
**Owner:** Nouran Reda Moustafa (`24100658`) — *Role 4: Model Architect*  
**Verification Code:** `src/models.py::compute_hand_parameter_counts()`

All analytical calculations below follow the AIE231 standard formulas:
- **Conv2D:** `(F_h * F_w * C_in + bias) * filters` (`bias = 0` when `use_bias=False` before BatchNorm; `1` otherwise)
- **BatchNormalization:** `4 * C` (`gamma`, `beta`, `moving_mean`, `moving_variance`; `2 * C` trainable + `2 * C` non-trainable)
- **Dense:** `(inputs * units) + units` (with bias)
- **Input, Activation, MaxPooling2D, GlobalAveragePooling2D, Dropout, Preprocessing:** `0` parameters

---

## 1. Model A: Custom 4-Block CNN (`build_custom_cnn`)

Input shape: `(None, 224, 224, 3)`, `filters=(32, 64, 128, 256)`, `kernel_size=3`, `padding='same'`, `use_bias=False` before BatchNorm, `dense_units=512`, `num_classes=38`.

```text
Input (224x224x3)
  -> [Conv2D(32, 3x3, same) -> BN -> ReLU -> MaxPool(2)]   -> (112x112x32)
  -> [Conv2D(64, 3x3, same) -> BN -> ReLU -> MaxPool(2)]   -> (56x56x64)
  -> [Conv2D(128, 3x3, same) -> BN -> ReLU -> MaxPool(2)]  -> (28x28x128)
  -> [Conv2D(256, 3x3, same) -> BN -> ReLU -> MaxPool(2)]  -> (14x14x256)
  -> GlobalAveragePooling2D                                -> (256)
  -> Dense(512, relu) -> Dropout(0.5) -> Dense(38, softmax)-> (38)
```

| Layer | Output Shape | Formula | Hand-Computed Params | Trainable | Non-Trainable | Matches `model.summary()` |
|---|---|---|---:|---:|---:|---|
| `input_image` (InputLayer) | `(None, 224, 224, 3)` | `0` | 0 | 0 | 0 | Yes |
| `block1_conv` (Conv2D) | `(None, 224, 224, 32)` | `(3 * 3 * 3 + 0) * 32` | 864 | 864 | 0 | Yes |
| `block1_bn` (BatchNorm) | `(None, 224, 224, 32)` | `4 * 32` | 128 | 64 | 64 | Yes |
| `block1_relu` (Activation) | `(None, 224, 224, 32)` | `0` | 0 | 0 | 0 | Yes |
| `block1_pool` (MaxPool2D) | `(None, 112, 112, 32)` | `0` | 0 | 0 | 0 | Yes |
| `block2_conv` (Conv2D) | `(None, 112, 112, 64)` | `(3 * 3 * 32 + 0) * 64` | 18,432 | 18,432 | 0 | Yes |
| `block2_bn` (BatchNorm) | `(None, 112, 112, 64)` | `4 * 64` | 256 | 128 | 128 | Yes |
| `block2_relu` (Activation) | `(None, 112, 112, 64)` | `0` | 0 | 0 | 0 | Yes |
| `block2_pool` (MaxPool2D) | `(None, 56, 56, 64)` | `0` | 0 | 0 | 0 | Yes |
| `block3_conv` (Conv2D) | `(None, 56, 56, 128)` | `(3 * 3 * 64 + 0) * 128` | 73,728 | 73,728 | 0 | Yes |
| `block3_bn` (BatchNorm) | `(None, 56, 56, 128)` | `4 * 128` | 512 | 256 | 256 | Yes |
| `block3_relu` (Activation) | `(None, 56, 56, 128)` | `0` | 0 | 0 | 0 | Yes |
| `block3_pool` (MaxPool2D) | `(None, 28, 28, 128)` | `0` | 0 | 0 | 0 | Yes |
| `block4_conv` (Conv2D) | `(None, 28, 28, 256)` | `(3 * 3 * 128 + 0) * 256` | 294,912 | 294,912 | 0 | Yes |
| `block4_bn` (BatchNorm) | `(None, 28, 28, 256)` | `4 * 256` | 1,024 | 512 | 512 | Yes |
| `block4_relu` (Activation) | `(None, 28, 28, 256)` | `0` | 0 | 0 | 0 | Yes |
| `block4_pool` (MaxPool2D) | `(None, 14, 14, 256)` | `0` | 0 | 0 | 0 | Yes |
| `global_average_pooling` | `(None, 256)` | `0` | 0 | 0 | 0 | Yes |
| `classifier_dense` (Dense) | `(None, 512)` | `(256 * 512) + 512` | 131,584 | 131,584 | 0 | Yes |
| `classifier_dropout` | `(None, 512)` | `0` | 0 | 0 | 0 | Yes |
| `predictions` (Dense) | `(None, 38)` | `(512 * 38) + 38` | 19,494 | 19,494 | 0 | Yes |
| **Model A Total** | — | Sum of all layers | **540,934** | **539,974** | **960** | **Yes** |

---

## 2. Model B & Model C: Transfer Learning (`ResNet-50`)

Architecture:
```text
Input (224x224x3)
  -> ImageNetPreprocessLayer (224x224x3) [0 params]
  -> ResNet-50 (include_top=False, ImageNet) -> (7x7x2048) [23,587,712 params]
  -> GlobalAveragePooling2D -> (2048) [0 params]
  -> Dense(512, relu) -> (512) [1,049,088 params]
  -> Dropout(0.5) -> (512) [0 params]
  -> Dense(38, softmax) -> (38) [19,494 params]
```

### Classifier Head (Computed by Hand)

| Layer | Output Shape | Formula | Hand-Computed Params |
|---|---|---|---:|
| `classifier_dense` (`dense_units=512`) | `(None, 512)` | `(2048 * 512) + 512` | 1,049,088 |
| `predictions` (`num_classes=38`) | `(None, 38)` | `(512 * 38) + 38` | 19,494 |
| **Head Total (`dense_units=512`)** | — | `1,049,088 + 19,494` | **1,068,582** |

*(For the width ablation in `experiments/notebooks/03_model_architect_experiments.ipynb`: `dense_units=256` gives `(2048*256+256) + (256*38+38) = 534,310` head params / `24,122,022` total; `dense_units=1024` gives `(2048*1024+1024) + (1024*38+38) = 2,137,126` head params / `25,724,838` total.)*

### Model B & C Totals vs `model.summary()`

| Quantity | Hand-Computed | `model.summary()` | Match |
|---|---:|---:|---|
| Total params (`dense_units=512`) | 24,656,294 | 24,656,294 | Yes |
| Model B trainable (frozen base) | 1,068,582 | 1,068,582 | Yes |
| Model B non-trainable | 23,587,712 | 23,587,712 | Yes |
| Model C trainable (last 25 layers unfrozen, BN frozen) | 11,038,246 | 11,038,246 | Yes (§4.3) |
| Model C non-trainable | 13,618,048 | 13,618,048 | Yes (§4.3) |

Model C's trainable split (`11,038,246 = 1,068,582` head `+ 9,969,664` unfrozen ResNet-50 convolutional weights) is derived by hand in §4.3 below and checked against Keras by `python -m src.utils.hand_counts`.

### Model B & Model C Layer-by-Layer Output Shapes

| Layer | Output Shape | Formula | Hand-Computed Params | Model B Trainable | Model C Trainable |
|---|---|---|---:|---:|---:|
| `input_image` (InputLayer) | `(None, 224, 224, 3)` | `0` | 0 | 0 | 0 |
| `resnet50_preprocess` (`ImageNetPreprocessLayer`) | `(None, 224, 224, 3)` | `0` (RGB→BGR − means) | 0 | 0 | 0 |
| `resnet50` (Functional Submodel, 175 layers) | `(None, 7, 7, 2048)` | Sum of §4.1 (per block) | 23,587,712 | 0 | 9,969,664 |
| `global_average_pooling` (GAP2D) | `(None, 2048)` | `0` | 0 | 0 | 0 |
| `classifier_dense` (Dense, ReLU) | `(None, 512)` | `(2048 * 512) + 512` | 1,049,088 | 1,049,088 | 1,049,088 |
| `classifier_dropout` (Dropout, `p=0.5`) | `(None, 512)` | `0` | 0 | 0 | 0 |
| `predictions` (Dense, Softmax) | `(None, 38)` | `(512 * 38) + 38` | 19,494 | 19,494 | 19,494 |
| **Model B / C Total** | — | Sum of all layers | **24,656,294** | **1,068,582** | **11,038,246** |

---

## 3. Architectural Design Choice Justifications (Section 3.4)

| Design Choice | Justification (1–2 Sentences) |
|---|---|
| **ReLU Activation (`relu`)** | Prevents vanishing gradients across deep convolutional and dense layers while enforcing sparse, non-negative activations at low computational cost. |
| **Softmax Output + Categorical Cross-Entropy** | Converts 38 class logits into a calibrated mutually exclusive probability distribution (`∑ p_c = 1`), where `categorical_crossentropy` directly penalizes confident wrong diagnoses. |
| **`3×3` Convolutions + `padding="same"`** | Captures fine leaf spot and blight lesion textures with minimal parameter count (`9 × C_in` per filter) while preserving boundary spatial resolution across blocks. |
| **`2×2` MaxPooling2D + `GlobalAveragePooling2D`** | Progressively halves spatial dimensions for translation invariance, and GAP collapses `14×14×256` / `7×7×2048` feature maps to `256` / `2048` features without millions of `Flatten` weights. |
| **He Normal Init + BatchNormalization (`use_bias=False`)** | Scales initial weights specifically for ReLU variance preservation and stabilizes internal activations per mini-batch, making redundant conv biases unnecessary. |
| **Dense `512` Head + `Dropout(0.5)` + Early Stopping** | Balances representational capacity for 38 fine-grained classes against overfitting (`Dense 256` vs `1024` ablation) while randomly zeroing 50% of head activations during training. |
| **Freezing BatchNorm in Model C (`lr=5e-5`)** | Adapts high-level ResNet-50 convolutional filters to leaf pathology with a small learning rate while preserving ImageNet running mean/variance statistics for stability. |

---

## 4. Backbone Hand Counts (every layer of the pretrained bases)

Computed with the formulas above from the published architectures, without reading Keras. `python -m src.utils.hand_counts` prints the same tables and builds both backbones (`weights=None`) to check every total against `count_params()`; all three checks match.

Keras' ResNet-50 and VGG16 convolutions use a bias, so Conv2D = `(F*F*C_in + 1) * filters`. BatchNormalization = `4*C`.

### 4.1 ResNet-50 (`include_top=False`, input 224×224×3) — Models B and C

Each bottleneck block is `1x1 conv (m) → BN → 3x3 conv (m) → BN → 1x1 conv (4m) → BN`, plus a `1x1 conv (4m) + BN` projection shortcut in the first block of each stage. ReLU, Add, ZeroPadding and pooling layers have 0 parameters.

| Component | Output shape | Formula | Params |
|---|---|---|---:|
| conv1 (7x7/2, 64) + BN + ReLU + 3x3/2 max-pool | `(56, 56, 64)` | `(7*7*3+1)*64 + 4*64` | 9,728 |
| conv2_block1 (projection shortcut) | `(56, 56, 256)` | `(1*1*64+1)*64 + (3*3*64+1)*64 + (1*1*64+1)*256 + (1*1*64+1)*256 + 4*256 + BN 4*(64+64+256)+4*256` | 76,928 |
| conv2_block2 | `(56, 56, 256)` | `(1*1*256+1)*64 + (3*3*64+1)*64 + (1*1*64+1)*256 + BN 4*(64+64+256)` | 71,552 |
| conv2_block3 | `(56, 56, 256)` | `(1*1*256+1)*64 + (3*3*64+1)*64 + (1*1*64+1)*256 + BN 4*(64+64+256)` | 71,552 |
| conv3_block1 (projection shortcut) | `(28, 28, 512)` | `(1*1*256+1)*128 + (3*3*128+1)*128 + (1*1*128+1)*512 + (1*1*256+1)*512 + 4*512 + BN 4*(128+128+512)+4*512` | 383,232 |
| conv3_block2 | `(28, 28, 512)` | `(1*1*512+1)*128 + (3*3*128+1)*128 + (1*1*128+1)*512 + BN 4*(128+128+512)` | 282,368 |
| conv3_block3 | `(28, 28, 512)` | `(1*1*512+1)*128 + (3*3*128+1)*128 + (1*1*128+1)*512 + BN 4*(128+128+512)` | 282,368 |
| conv3_block4 | `(28, 28, 512)` | `(1*1*512+1)*128 + (3*3*128+1)*128 + (1*1*128+1)*512 + BN 4*(128+128+512)` | 282,368 |
| conv4_block1 (projection shortcut) | `(14, 14, 1024)` | `(1*1*512+1)*256 + (3*3*256+1)*256 + (1*1*256+1)*1024 + (1*1*512+1)*1024 + 4*1024 + BN 4*(256+256+1024)+4*1024` | 1,520,128 |
| conv4_block2 | `(14, 14, 1024)` | `(1*1*1024+1)*256 + (3*3*256+1)*256 + (1*1*256+1)*1024 + BN 4*(256+256+1024)` | 1,121,792 |
| conv4_block3 | `(14, 14, 1024)` | `(1*1*1024+1)*256 + (3*3*256+1)*256 + (1*1*256+1)*1024 + BN 4*(256+256+1024)` | 1,121,792 |
| conv4_block4 | `(14, 14, 1024)` | `(1*1*1024+1)*256 + (3*3*256+1)*256 + (1*1*256+1)*1024 + BN 4*(256+256+1024)` | 1,121,792 |
| conv4_block5 | `(14, 14, 1024)` | `(1*1*1024+1)*256 + (3*3*256+1)*256 + (1*1*256+1)*1024 + BN 4*(256+256+1024)` | 1,121,792 |
| conv4_block6 | `(14, 14, 1024)` | `(1*1*1024+1)*256 + (3*3*256+1)*256 + (1*1*256+1)*1024 + BN 4*(256+256+1024)` | 1,121,792 |
| conv5_block1 (projection shortcut) | `(7, 7, 2048)` | `(1*1*1024+1)*512 + (3*3*512+1)*512 + (1*1*512+1)*2048 + (1*1*1024+1)*2048 + 4*2048 + BN 4*(512+512+2048)+4*2048` | 6,054,912 |
| conv5_block2 | `(7, 7, 2048)` | `(1*1*2048+1)*512 + (3*3*512+1)*512 + (1*1*512+1)*2048 + BN 4*(512+512+2048)` | 4,471,808 |
| conv5_block3 | `(7, 7, 2048)` | `(1*1*2048+1)*512 + (3*3*512+1)*512 + (1*1*512+1)*2048 + BN 4*(512+512+2048)` | 4,471,808 |
| **ResNet-50 base total** | `(7, 7, 2048)` | sum | **23,587,712** |

Of these, 53,120 are BatchNorm moving means/variances (always non-trainable).

### 4.2 VGG16 (`include_top=False`) — Model B variant used in `experiments/vgg16_study/`

| Layer | Output shape | Formula | Params |
|---|---|---|---:|
| block1_conv1 (3x3, 64) | `(224, 224, 64)` | `(3*3*3+1)*64` | 1,792 |
| block1_conv2 (3x3, 64) | `(224, 224, 64)` | `(3*3*64+1)*64` | 36,928 |
| block1_pool (2x2) | `(112, 112, 64)` | `0` | 0 |
| block2_conv1 (3x3, 128) | `(112, 112, 128)` | `(3*3*64+1)*128` | 73,856 |
| block2_conv2 (3x3, 128) | `(112, 112, 128)` | `(3*3*128+1)*128` | 147,584 |
| block2_pool (2x2) | `(56, 56, 128)` | `0` | 0 |
| block3_conv1 (3x3, 256) | `(56, 56, 256)` | `(3*3*128+1)*256` | 295,168 |
| block3_conv2 (3x3, 256) | `(56, 56, 256)` | `(3*3*256+1)*256` | 590,080 |
| block3_conv3 (3x3, 256) | `(56, 56, 256)` | `(3*3*256+1)*256` | 590,080 |
| block3_pool (2x2) | `(28, 28, 256)` | `0` | 0 |
| block4_conv1 (3x3, 512) | `(28, 28, 512)` | `(3*3*256+1)*512` | 1,180,160 |
| block4_conv2 (3x3, 512) | `(28, 28, 512)` | `(3*3*512+1)*512` | 2,359,808 |
| block4_conv3 (3x3, 512) | `(28, 28, 512)` | `(3*3*512+1)*512` | 2,359,808 |
| block4_pool (2x2) | `(14, 14, 512)` | `0` | 0 |
| block5_conv1 (3x3, 512) | `(14, 14, 512)` | `(3*3*512+1)*512` | 2,359,808 |
| block5_conv2 (3x3, 512) | `(14, 14, 512)` | `(3*3*512+1)*512` | 2,359,808 |
| block5_conv3 (3x3, 512) | `(14, 14, 512)` | `(3*3*512+1)*512` | 2,359,808 |
| block5_pool (2x2) | `(7, 7, 512)` | `0` | 0 |
| **VGG16 base total** | `(7, 7, 512)` | sum | **14,714,688** |
| GAP → Dense(256) → Dropout → Dense(38) head | `(38)` | `(512*256+256) + (256*38+38)` | 141,094 |
| **VGG16 Model B total** | | | **14,855,782** (matches `experiment_log.csv`) |

### 4.3 Model C trainable split (last 25 ResNet-50 layers unfrozen, BatchNorm frozen)

The last 25 layers of Keras' ResNet-50 are all of `conv5_block3` (10 layers), all of `conv5_block2` (10 layers) and the last 5 layers of `conv5_block1` (`3_conv`, `0_bn`, `3_bn`, `add`, `out`). BatchNorm stays frozen, so only the convolutions in that range train:

| Unfrozen weights | Formula | Params |
|---|---|---:|
| conv5_block2 convolutions | `(1*1*2048+1)*512 + (3*3*512+1)*512 + (1*1*512+1)*2048` | 4,459,520 |
| conv5_block3 convolutions | same as block 2 | 4,459,520 |
| conv5_block1 `3_conv` | `(1*1*512+1)*2048` | 1,050,624 |
| Unfrozen backbone total | | 9,969,664 |
| + classifier head | §2 | 1,068,582 |
| **Model C trainable** | | **11,038,246** |
| **Model C non-trainable** | `24,656,294 − 11,038,246` | **13,618,048** |
