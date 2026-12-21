"""
Hand parameter counts for the pretrained backbones (ResNet-50, VGG16) and Model C.

Owner: Nouran Reda Moustafa (24100658), Role 4: Model Architect.

The counts here are derived from the published architectures with the AIE231 formulas
only; nothing is read from Keras. `verify_against_keras()` then builds the same networks
(``weights=None``, so no download) and checks every total against ``count_params()``.

Formulas (Keras layers, all convolutions in these backbones use a bias):
    Conv2D             = (F * F * C_in + 1) * filters
    BatchNormalization = 4 * C   (gamma, beta trainable; moving mean/var non-trainable)
    Dense              = inputs * units + units

Run: ``python -m src.utils.hand_counts`` (prints the tables and the Keras check).
"""
from __future__ import annotations

from typing import Dict, List, Tuple


def conv_params(kernel: int, c_in: int, filters: int) -> int:
    """Returns Conv2D parameters with bias: (F * F * C_in + 1) * filters."""
    return (kernel * kernel * c_in + 1) * filters


def bn_params(channels: int) -> int:
    """Returns BatchNormalization parameters: 4 * C (2 trainable, 2 non-trainable per channel)."""
    return 4 * channels


def dense_params(inputs: int, units: int) -> int:
    """Returns Dense parameters: inputs * units + units."""
    return inputs * units + units


# ResNet-50 stages: (stage name, number of bottleneck blocks, bottleneck width m). Output width = 4m.
RESNET50_STAGES: Tuple[Tuple[str, int, int], ...] = (
    ("conv2", 3, 64),
    ("conv3", 4, 128),
    ("conv4", 6, 256),
    ("conv5", 3, 512),
)


def bottleneck_block(c_in: int, m: int, projection: bool) -> Dict[str, int]:
    """
    Hand count of one ResNet-50 bottleneck block (1x1 -> 3x3 -> 1x1, each followed by BN).

    The first block of every stage has a 1x1 projection shortcut (conv + BN) because
    the channel count changes from c_in to 4m.
    """
    parts = {
        "1x1 reduce conv": conv_params(1, c_in, m),
        "1x1 reduce BN": bn_params(m),
        "3x3 conv": conv_params(3, m, m),
        "3x3 BN": bn_params(m),
        "1x1 expand conv": conv_params(1, m, 4 * m),
        "1x1 expand BN": bn_params(4 * m),
    }
    if projection:
        parts["shortcut conv"] = conv_params(1, c_in, 4 * m)
        parts["shortcut BN"] = bn_params(4 * m)
    return parts


def resnet50_hand_count() -> List[Dict[str, object]]:
    """
    Returns one row per ResNet-50 component (stem and every block) with its hand count.

    Each row has: component, output shape for a 224x224x3 input, formula text, params,
    conv_params (weights that become trainable when unfrozen) and bn_params.
    """
    rows: List[Dict[str, object]] = []
    stem_conv = conv_params(7, 3, 64)
    stem_bn = bn_params(64)
    rows.append({
        "component": "conv1 (7x7/2, 64) + BN + ReLU + 3x3/2 max-pool",
        "output_shape": "(56, 56, 64)",
        "formula": "(7*7*3+1)*64 + 4*64",
        "params": stem_conv + stem_bn,
        "conv_params": stem_conv,
        "bn_params": stem_bn,
    })
    spatial = {"conv2": 56, "conv3": 28, "conv4": 14, "conv5": 7}
    c_in = 64
    for stage, n_blocks, m in RESNET50_STAGES:
        for b in range(1, n_blocks + 1):
            parts = bottleneck_block(c_in, m, projection=(b == 1))
            conv = sum(v for k, v in parts.items() if "conv" in k)
            bn = sum(v for k, v in parts.items() if "BN" in k)
            shortcut = f" + (1*1*{c_in}+1)*{4*m} + 4*{4*m}" if b == 1 else ""
            rows.append({
                "component": f"{stage}_block{b}" + (" (projection shortcut)" if b == 1 else ""),
                "output_shape": f"({spatial[stage]}, {spatial[stage]}, {4*m})",
                "formula": (
                    f"(1*1*{c_in}+1)*{m} + (3*3*{m}+1)*{m} + (1*1*{m}+1)*{4*m}"
                    f"{shortcut} + BN 4*({m}+{m}+{4*m})" + (f"+4*{4*m}" if b == 1 else "")
                ),
                "params": conv + bn,
                "conv_params": conv,
                "bn_params": bn,
            })
            c_in = 4 * m
    return rows


# VGG16 convolutional base: (block, [filters per conv]); every conv is 3x3 'same' + ReLU, then 2x2 max-pool.
VGG16_BLOCKS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("block1", (64, 64)),
    ("block2", (128, 128)),
    ("block3", (256, 256, 256)),
    ("block4", (512, 512, 512)),
    ("block5", (512, 512, 512)),
)


def vgg16_hand_count() -> List[Dict[str, object]]:
    """Returns one row per VGG16 convolution layer with its output shape and hand count."""
    rows: List[Dict[str, object]] = []
    c_in, size = 3, 224
    for block, filters in VGG16_BLOCKS:
        for i, f in enumerate(filters, start=1):
            rows.append({
                "component": f"{block}_conv{i} (3x3, {f})",
                "output_shape": f"({size}, {size}, {f})",
                "formula": f"(3*3*{c_in}+1)*{f}",
                "params": conv_params(3, c_in, f),
            })
            c_in = f
        size //= 2
        rows.append({"component": f"{block}_pool (2x2)", "output_shape": f"({size}, {size}, {c_in})",
                     "formula": "0", "params": 0})
    return rows


def head_hand_count(features: int, dense_units: int, num_classes: int = 38) -> int:
    """Returns the classifier head count: GAP (0) + Dense(dense_units) + Dense(num_classes)."""
    return dense_params(features, dense_units) + dense_params(dense_units, num_classes)


def model_c_unfrozen_conv_params() -> Dict[str, int]:
    """
    Hand count of the ResNet-50 weights that Model C trains (last 25 base layers, BN frozen).

    In Keras' ResNet-50 the last 25 layers are: conv5_block3 (10 layers), conv5_block2
    (10 layers) and the last 5 layers of conv5_block1 (3_conv, 0_bn, 3_bn, add, out).
    BatchNormalization stays frozen, so only the convolutions count:
    two full conv5 blocks plus conv5_block1's 1x1 expand convolution.
    """
    m, c_in = 512, 2048
    full_block = conv_params(1, c_in, m) + conv_params(3, m, m) + conv_params(1, m, 4 * m)
    block1_expand = conv_params(1, m, 4 * m)
    return {
        "conv5_block2 convs": full_block,
        "conv5_block3 convs": full_block,
        "conv5_block1 3_conv": block1_expand,
        "total": 2 * full_block + block1_expand,
    }


def summary_totals(dense_units_resnet: int = 512, dense_units_vgg: int = 256, num_classes: int = 38) -> Dict[str, int]:
    """Returns the hand-computed totals for Model B/C (ResNet-50) and the VGG16 variant of Model B."""
    resnet = sum(int(r["params"]) for r in resnet50_hand_count())
    resnet_bn = sum(int(r["bn_params"]) for r in resnet50_hand_count())
    vgg = sum(int(r["params"]) for r in vgg16_hand_count())
    head_r = head_hand_count(2048, dense_units_resnet, num_classes)
    head_v = head_hand_count(512, dense_units_vgg, num_classes)
    unfrozen = model_c_unfrozen_conv_params()["total"]
    return {
        "resnet50_base": resnet,
        "resnet50_bn_non_trainable": resnet_bn // 2,
        "resnet50_head": head_r,
        "model_b_resnet_total": resnet + head_r,
        "model_b_resnet_trainable": head_r,
        "model_c_trainable": head_r + unfrozen,
        "model_c_non_trainable": resnet + head_r - (head_r + unfrozen),
        "vgg16_base": vgg,
        "vgg16_head": head_v,
        "model_b_vgg16_total": vgg + head_v,
    }


def verify_against_keras(unfreeze_last_n_layers: int = 25) -> Dict[str, Tuple[int, int, bool]]:
    """
    Builds the backbones in Keras (weights=None, no download) and compares each hand total
    with count_params(). Returns {name: (hand, keras, match)}.
    """
    import tensorflow as tf

    keras = tf.keras
    hand = summary_totals()
    checks: Dict[str, Tuple[int, int]] = {}

    resnet = keras.applications.ResNet50(include_top=False, weights=None, input_shape=(224, 224, 3))
    checks["resnet50_base"] = (hand["resnet50_base"], resnet.count_params())

    # Reproduce Model C's freezing rule from src.models.build_transfer_model.
    resnet.trainable = True
    for layer in resnet.layers[: len(resnet.layers) - unfreeze_last_n_layers]:
        layer.trainable = False
    for layer in resnet.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    keras_unfrozen = sum(int(tf.size(w)) for w in resnet.trainable_weights)
    checks["model_c_unfrozen_conv"] = (model_c_unfrozen_conv_params()["total"], keras_unfrozen)

    vgg = keras.applications.VGG16(include_top=False, weights=None, input_shape=(224, 224, 3))
    checks["vgg16_base"] = (hand["vgg16_base"], vgg.count_params())

    return {k: (h, kv, h == kv) for k, (h, kv) in checks.items()}


def main() -> None:
    """Prints the hand-count tables and the Keras verification."""
    print("ResNet-50 (include_top=False) hand count")
    for r in resnet50_hand_count():
        print(f"  {r['component']:<45} {r['output_shape']:<16} {r['params']:>12,}")
    print("VGG16 (include_top=False) hand count")
    for r in vgg16_hand_count():
        print(f"  {r['component']:<45} {r['output_shape']:<16} {r['params']:>12,}")
    print("Model C unfrozen convolutions:", model_c_unfrozen_conv_params())
    for k, v in summary_totals().items():
        print(f"  {k:<28} {v:>12,}")
    print("Keras check (hand, keras, match):")
    for k, v in verify_against_keras().items():
        print(f"  {k:<28} {v}")


if __name__ == "__main__":
    main()
