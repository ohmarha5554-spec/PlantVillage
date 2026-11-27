# Hand-Computed Parameter Counts (Model B / Model C)

Architecture: ResNet-50 (ImageNet, include_top=False) -> GlobalAveragePooling2D
-> Dense(512, relu) -> Dropout(0.5) -> Dense(38, softmax)

## 1. Layers with no parameters
- Input, Lambda (preprocess), GlobalAveragePooling2D, Dropout: **0 params**

## 2. Pretrained base
- ResNet-50 (no top): **23,587,712 params** (value reported by Keras)

## 3. Classifier head (computed by hand)
Dense layer formula: params = (inputs x units) + units (bias)

| Layer | Calculation | Params |
|---|---|---|
| Dense(512) | 2048 x 512 + 512 | 1,049,088 |
| Dense(38) | 512 x 38 + 38 | 19,494 |
| **Head total** | 1,049,088 + 19,494 | **1,068,582** |

## 4. Totals
Total = 23,587,712 + 1,068,582 = **24,656,294**

## 5. Comparison with model.summary()

| Quantity | Hand-computed | model.summary() | Match |
|---|---|---|---|
| Total params | 24,656,294 | 24,656,294 | Yes |
| Model B trainable | 1,068,582 | 1,068,582 | Yes |
| Model B non-trainable | 23,587,712 | 23,587,712 | Yes |
| Model C trainable | - | 11,038,246 | - |
| Model C non-trainable | - | 13,618,048 | - |

## 6. Model C (last 25 layers unfrozen, BatchNorm kept frozen)
Model C has the same total (24,656,294). Its trainable count is 11,038,246
(head 1,068,582 + 9,969,664 unfrozen ResNet-50 params), taken from model.summary().
The split depends on which layers fall in the last 25 and which of them are BatchNorm,
so it is reported from Keras rather than derived by hand.