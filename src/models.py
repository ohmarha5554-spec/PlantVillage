"""Model definitions for Model B and Model C (transfer learning on PlantVillage)."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model_b(num_classes=38, input_shape=(224, 224, 3),
                  dense_units=512, dropout_rate=0.5, learning_rate=1e-3):
    """Build Model B: pretrained ResNet-50 (frozen) plus a new classifier head.

    Args:
        num_classes: number of output classes.
        input_shape: input image shape.
        dense_units: units in the hidden Dense layer.
        dropout_rate: dropout rate before the output layer.
        learning_rate: learning rate for Adam.

    Returns:
        A compiled Keras model.
    """
    base = keras.applications.ResNet50(
        include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.Lambda(keras.applications.resnet50.preprocess_input,
                      name="preprocess")(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dense(dense_units, activation="relu", name="classifier_dense")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    mode_tag = "frozen" if freeze_base else "finetuned"
    return keras.Model(inputs=inputs, outputs=outputs, name=f"{application}_{mode_tag}")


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
    )
    model._name = "model_b"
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
    )
    model._name = "model_c"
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
    if hasattr(layer, "output_shape"):
        return layer.output_shape
    if hasattr(layer, "output") and hasattr(layer.output, "shape"):
        return tuple(layer.output.shape)
    return None


def _layer_input_shape(layer) -> Any:
    """Safely retrieves layer input shape across Keras 2 and Keras 3."""
    if hasattr(layer, "input_shape"):
        return layer.input_shape
    if hasattr(layer, "input") and hasattr(layer.input, "shape"):
        return tuple(layer.input.shape)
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

    in_shape = _layer_input_shape(layer)

    if isinstance(layer, layers.Dense):
        in_features = int(in_shape[-1])
        bias_term = 1 if layer.use_bias else 0
        units = int(layer.units)
        count = (in_features + bias_term) * units
        formula = f"({in_features} * {units}) + {units if layer.use_bias else 0}"
        return count, formula

    if isinstance(layer, layers.Conv2D):
        c_in = int(in_shape[-1])
        kh, kw = int(layer.kernel_size[0]), int(layer.kernel_size[1])
        filters = int(layer.filters)
        bias_term = 1 if layer.use_bias else 0
        count = (kh * kw * c_in + bias_term) * filters
        formula = f"({kh} * {kw} * {c_in} + {bias_term}) * {filters}"
        return count, formula

    if isinstance(layer, layers.BatchNormalization):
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
    tf = _require_tensorflow()
    total_params = 0
    trainable_params = 0
    non_trainable_params = 0
    hand_total = 0
    all_match = True
    breakdown: List[Dict[str, Any]] = []

    for layer in model.layers:
        keras_total = int(layer.count_params())
        layer_trainable = sum(int(tf.size(w)) for w in layer.trainable_weights)
        layer_non_trainable = sum(int(tf.size(w)) for w in layer.non_trainable_weights)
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
