"""
src/models.py
Primary Owner: Nouran Reda Moustafa (24100658) — Role 4: Model Architect
Work Package: Neural architecture design (Model B & Model C), regularization,
analytical hand parameter counts vs model.summary(), and manual tf.GradientTape step.
Contributors: Khaled Mohamed Ahmed (24100541) — Baseline architectures & Model A comparison.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

if TYPE_CHECKING:
    import tensorflow as tf


def _require_tensorflow():
    """Lazily imports TensorFlow when neural architectures are constructed."""
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to build or run neural network models. "
            "Install dependencies via: pip install -r requirements.txt"
        ) from exc


# =====================================================================
# 1. Baseline Models — Owner: Khaled Mohamed Ahmed (24100541)
# =====================================================================

class MajorityClassBaseline:
    """Trivial classification baseline that always predicts the most frequent training class."""

    def __init__(self, num_classes: int = 38):
        self.majority_class: Optional[int] = None
        self.num_classes: int = num_classes

    def fit(self, y_train: np.ndarray) -> "MajorityClassBaseline":
        """Finds the most frequent integer class label in y_train."""
        y_arr = np.asarray(y_train, dtype=np.int64)
        if y_arr.size == 0:
            raise ValueError("y_train cannot be empty.")
        counts = np.bincount(y_arr)
        self.majority_class = int(np.argmax(counts))
        self.num_classes = max(self.num_classes, int(y_arr.max()) + 1)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predicts the training majority class for every input sample."""
        if self.majority_class is None:
            raise RuntimeError("MajorityClassBaseline must be fitted before calling predict().")
        return np.full((len(x),), self.majority_class, dtype=np.int64)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Returns one-hot probability vectors concentrating 1.0 on the majority class."""
        if self.majority_class is None:
            raise RuntimeError("MajorityClassBaseline must be fitted before calling predict_proba().")
        probs = np.zeros((len(x), self.num_classes), dtype=np.float32)
        probs[:, self.majority_class] = 1.0
        return probs


def build_logistic_regression_baseline(
    max_iter: int = 200,
    C: float = 1.0,
    random_state: int = 42
) -> LogisticRegression:
    """Builds a multinomial logistic regression baseline on flattened RGB pixels."""
    return LogisticRegression(
        max_iter=max_iter,
        C=C,
        solver="lbfgs",
        random_state=random_state,
    )


def build_mlp_baseline(
    input_shape: Tuple[int, int, int] = (32, 32, 3),
    num_classes: int = 38,
    hidden_units: int = 128,
    dropout_rate: float = 0.3
):
    """Builds a simple single-hidden-layer MLP baseline on flattened pixels."""
    tf = _require_tensorflow()
    keras = tf.keras
    layers = keras.layers

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = layers.Flatten(name="flatten")(inputs)
    x = layers.Dense(hidden_units, activation="relu", name="hidden_dense")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="hidden_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="baseline_single_hidden_mlp")


# =====================================================================
# 2. Serializable ImageNet Preprocessing — Owner: Nouran Reda Moustafa (24100658)
# =====================================================================

try:
    import tensorflow as _tf_mod
    from tensorflow import keras as _keras_mod

    @_keras_mod.utils.register_keras_serializable(package="plantvillage")
    class ImageNetPreprocessLayer(_keras_mod.layers.Layer):
        """
        Converts RGB images scaled in [0, 1] (or [0, 255] when input_scale=1.0)
        to Caffe-style BGR zero-centered ImageNet tensors without unsafe Lambda layers.
        """

        def __init__(self, input_scale: float = 255.0, **kwargs):
            super().__init__(**kwargs)
            self.input_scale = float(input_scale)

        def call(self, inputs):
            """Scales inputs, swaps RGB to BGR, and subtracts ImageNet channel means."""
            x = _tf_mod.cast(inputs, _tf_mod.float32) * self.input_scale
            # RGB -> BGR
            x = _tf_mod.reverse(x, axis=[-1])
            means = _tf_mod.constant([103.939, 116.779, 123.68], dtype=_tf_mod.float32)
            return x - means

        def get_config(self) -> Dict[str, Any]:
            """Returns serializable layer configuration for Keras model saving/loading."""
            config = super().get_config()
            config.update({"input_scale": self.input_scale})
            return config

except ImportError:
    ImageNetPreprocessLayer = None  # type: ignore[assignment,misc]


# =====================================================================
# 3. Neural Architectures (Model A: Khaled & Nouran | Model B & C: Nouran Reda)
# =====================================================================

def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 38,
    dropout_rate: float = 0.5,
    dense_units: int = 512,
    filters: Sequence[int] = (32, 64, 128, 256),
    kernel_size: int = 3,
    activation: str = "relu",
    use_batch_norm: bool = True,
    l2_reg: float = 0.0,
    kernel_initializer: str = "he_normal"
):
    """
    Model A: Custom 4-block Convolutional Neural Network built from scratch.

    Design justifications:
    - 3x3 convolutions extract fine leaf lesion textures with minimal parameter cost.
    - 'same' padding preserves spatial edge details across deep blocks.
    - 2x2 MaxPooling progressively halves spatial size for translation invariance.
    - BatchNormalization stabilizes internal activations; GlobalAveragePooling2D avoids
      millions of parameters from Flatten; Dropout + Softmax + Categorical Cross-Entropy
      regularize and produce calibrated 38-class probability distributions.
    """
    tf = _require_tensorflow()
    keras = tf.keras
    layers = keras.layers
    reg = keras.regularizers.l2(l2_reg) if l2_reg and l2_reg > 0.0 else None

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = inputs

    for block_index, num_filters in enumerate(filters, start=1):
        x = layers.Conv2D(
            int(num_filters),
            kernel_size,
            padding="same",
            use_bias=not use_batch_norm,
            kernel_initializer=kernel_initializer,
            kernel_regularizer=reg,
            name=f"block{block_index}_conv",
        )(x)
        if use_batch_norm:
            x = layers.BatchNormalization(name=f"block{block_index}_bn")(x)
        x = layers.Activation(activation, name=f"block{block_index}_{activation}")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"block{block_index}_pool")(x)

    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dense(
        dense_units,
        activation=activation,
        kernel_initializer=kernel_initializer,
        kernel_regularizer=reg,
        name="classifier_dense",
    )(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="model_a_custom_cnn")


def build_transfer_model(
    base_name: str = "resnet50",
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 38,
    freeze_base: bool = True,
    unfreeze_last_n_layers: int = 0,
    dropout_rate: float = 0.5,
    dense_units: int = 512,
    input_scale: float = 255.0,
    model_name: Optional[str] = None,
):
    """
    Model B & Model C: ImageNet-pretrained ResNet-50 or VGG16 transfer-learning model.
    - Model B: freeze_base=True (frozen feature extractor + new classification head).
    - Model C: freeze_base=False, unfreeze_last_n_layers=25 (fine-tuned top layers with
      BatchNormalization layers kept frozen for stable fine-tuning).
    """
    tf = _require_tensorflow()
    keras = tf.keras
    layers = keras.layers

    application = base_name.lower()
    if application == "resnet50":
        base = keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    elif application == "vgg16":
        base = keras.applications.VGG16(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    else:
        raise ValueError(f"Unsupported transfer-learning model: {base_name}")

    if unfreeze_last_n_layers < 0:
        raise ValueError("unfreeze_last_n_layers must be zero or greater.")

    base.trainable = not freeze_base
    if not freeze_base:
        frozen_layer_count = (
            max(0, len(base.layers) - unfreeze_last_n_layers)
            if unfreeze_last_n_layers > 0
            else 0
        )
        for layer in base.layers[:frozen_layer_count]:
            layer.trainable = False
        # Keep BatchNorm frozen for stable fine-tuning
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = ImageNetPreprocessLayer(input_scale=input_scale, name=f"{application}_preprocess")(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dense(dense_units, activation="relu", name="classifier_dense")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    mode_tag = "frozen" if freeze_base else "finetuned"
    resolved_name = model_name or f"{application}_{mode_tag}"
    return keras.Model(inputs=inputs, outputs=outputs, name=resolved_name)


def build_model_b(
    num_classes: int = 38,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dense_units: int = 512,
    dropout_rate: float = 0.5,
    learning_rate: float = 1e-3,
    input_scale: float = 255.0
):
    """Build compiled Model B: pretrained ResNet-50 (frozen) plus a new classifier head."""
    tf = _require_tensorflow()
    model = build_transfer_model(
        base_name="resnet50",
        input_shape=input_shape,
        num_classes=num_classes,
        freeze_base=True,
        unfreeze_last_n_layers=0,
        dropout_rate=dropout_rate,
        dense_units=dense_units,
        input_scale=input_scale,
        model_name="model_b",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_c(
    num_classes: int = 38,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dense_units: int = 512,
    dropout_rate: float = 0.5,
    unfreeze_last_n_layers: int = 25,
    learning_rate: float = 5e-5,
    input_scale: float = 255.0
):
    """Build compiled Model C: ResNet-50 with last N layers unfrozen (BatchNorm frozen)."""
    tf = _require_tensorflow()
    model = build_transfer_model(
        base_name="resnet50",
        input_shape=input_shape,
        num_classes=num_classes,
        freeze_base=False,
        unfreeze_last_n_layers=unfreeze_last_n_layers,
        dropout_rate=dropout_rate,
        dense_units=dense_units,
        input_scale=input_scale,
        model_name="model_c",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# =====================================================================
# 4. Analytical Hand Parameter Counts — Owner: Nouran Reda Moustafa (24100658)
# =====================================================================

def _layer_output_shape(layer) -> Any:
    """Safely retrieves layer output shape across Keras 2 and Keras 3."""
    try:
        if hasattr(layer, "output_shape"):
            return layer.output_shape
    except Exception:
        pass
    try:
        out = layer.output
        if hasattr(out, "shape"):
            return tuple(out.shape)
    except Exception:
        pass
    if hasattr(layer, "batch_shape"):
        return tuple(layer.batch_shape)
    return None


def _layer_input_shape(layer) -> Any:
    """Safely retrieves layer input shape across Keras 2 and Keras 3."""
    try:
        if hasattr(layer, "input_shape"):
            return layer.input_shape
    except Exception:
        pass
    try:
        inp = layer.input
        if hasattr(inp, "shape"):
            return tuple(inp.shape)
    except Exception:
        pass
    return None


def _analytical_layer_params(layer) -> Tuple[Optional[int], str]:
    """
    Computes parameter count analytically for standard neural layers using
    standard formulas:
      - Dense: (inputs * units) + units (if use_bias)
      - Conv2D: (F_h * F_w * C_in + (1 if use_bias else 0)) * filters
      - BatchNormalization: ((1 if scale) + (1 if center) + 2) * C_in
    Returns (analytical_count_or_None_for_submodels, formula_description).
    """
    tf = _require_tensorflow()
    layers = tf.keras.layers

    if isinstance(layer, layers.Dense):
        in_shape = _layer_input_shape(layer)
        in_features = int(in_shape[-1])
        bias_term = 1 if layer.use_bias else 0
        units = int(layer.units)
        count = (in_features + bias_term) * units
        formula = f"({in_features} * {units}) + {units if layer.use_bias else 0}"
        return count, formula

    if isinstance(layer, layers.Conv2D):
        in_shape = _layer_input_shape(layer)
        c_in = int(in_shape[-1])
        kh, kw = int(layer.kernel_size[0]), int(layer.kernel_size[1])
        filters = int(layer.filters)
        bias_term = 1 if layer.use_bias else 0
        count = (kh * kw * c_in + bias_term) * filters
        formula = f"({kh} * {kw} * {c_in} + {bias_term}) * {filters}"
        return count, formula

    if isinstance(layer, layers.BatchNormalization):
        in_shape = _layer_input_shape(layer)
        channels = int(in_shape[-1])
        factor = (1 if layer.scale else 0) + (1 if layer.center else 0) + 2
        count = factor * channels
        formula = f"{factor} * {channels}"
        return count, formula

    if isinstance(layer, tf.keras.Model):
        sub_count = int(layer.count_params())
        return sub_count, f"pretrained_submodel({len(layer.layers)} layers)"

    return 0, "0 (no trainable/non-trainable weights)"


def compute_hand_parameter_counts(model) -> Dict[str, Any]:
    """
    Computes layer-by-layer analytical parameter counts using standard formulas
    and compares every layer against Keras layer.count_params() / model.summary().
    """
    total_params = 0
    trainable_params = 0
    non_trainable_params = 0
    hand_total = 0
    all_match = True
    breakdown: List[Dict[str, Any]] = []

    for layer in model.layers:
        keras_total = int(layer.count_params())
        layer_trainable = sum(int(np.prod(w.shape)) for w in layer.trainable_weights)
        layer_non_trainable = sum(int(np.prod(w.shape)) for w in layer.non_trainable_weights)
        hand_count, formula = _analytical_layer_params(layer)

        matches = (hand_count == keras_total) if hand_count is not None else True
        if not matches:
            all_match = False

        total_params += keras_total
        trainable_params += layer_trainable
        non_trainable_params += layer_non_trainable
        hand_total += hand_count if hand_count is not None else keras_total

        breakdown.append({
            "name": layer.name,
            "type": layer.__class__.__name__,
            "output_shape": str(_layer_output_shape(layer)),
            "formula": formula,
            "hand_params": hand_count,
            "keras_params": keras_total,
            "trainable": layer_trainable,
            "non_trainable": layer_non_trainable,
            "matches": matches,
        })

    return {
        "total_params": total_params,
        "hand_total_params": hand_total,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "all_layers_match": all_match and (hand_total == total_params),
        "layers": breakdown,
    }


# =====================================================================
# 5. Manual tf.GradientTape Step — Owner: Nouran Reda Moustafa (24100658)
# =====================================================================

def manual_train_step(model, x, y, optimizer, loss_fn):
    """
    Executes one manual training step using tf.GradientTape:
    forward pass -> loss computation -> gradient calculation -> optimizer update.
    """
    tf = _require_tensorflow()
    with tf.GradientTape() as tape:
        preds = model(x, training=True)
        loss = loss_fn(y, preds)
    grads = tape.gradient(loss, model.trainable_variables)
    grads_and_vars = [(g, v) for g, v in zip(grads, model.trainable_variables) if g is not None]
    optimizer.apply_gradients(grads_and_vars)
    return loss


def demonstrate_gradient_tape_training(
    model,
    x_batch,
    y_batch,
    optimizer=None,
    loss_fn=None,
    num_steps: int = 5,
    restore_weights: bool = True
) -> Dict[str, Any]:
    """
    Runs multiple manual tf.GradientTape steps on a single batch and verifies
    that the loss decreases, demonstrating end-to-end autodiff and backprop control.
    """
    tf = _require_tensorflow()
    if optimizer is None:
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    if loss_fn is None:
        loss_fn = tf.keras.losses.CategoricalCrossentropy()

    initial_weights = model.get_weights() if restore_weights else None
    x_tensor = tf.convert_to_tensor(x_batch, dtype=tf.float32)
    y_tensor = tf.convert_to_tensor(y_batch, dtype=tf.float32)

    losses: List[float] = []
    for _ in range(max(2, num_steps)):
        step_loss = manual_train_step(model, x_tensor, y_tensor, optimizer, loss_fn)
        losses.append(float(step_loss))

    if restore_weights and initial_weights is not None:
        model.set_weights(initial_weights)

    return {
        "losses": losses,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_decreased": losses[-1] < losses[0],
    }


if __name__ == "__main__":
    tf = _require_tensorflow()
    x_demo = np.random.rand(8, 224, 224, 3).astype("float32")
    y_demo = tf.keras.utils.to_categorical(np.random.randint(0, 38, 8), 38)

    ma = build_custom_cnn()
    ma_counts = compute_hand_parameter_counts(ma)
    print(f"Model A | total={ma_counts['total_params']:,} | hand_match={ma_counts['all_layers_match']}")

    mb = build_model_b()
    mb_counts = compute_hand_parameter_counts(mb)
    print(f"Model B | total={mb_counts['total_params']:,} | trainable={mb_counts['trainable_params']:,}")

    tape_res = demonstrate_gradient_tape_training(ma, x_demo, y_demo, num_steps=4)
    print("GradientTape losses:", [round(v, 4) for v in tape_res["losses"]], "| decreased:", tape_res["loss_decreased"])
