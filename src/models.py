"""Model definitions for PlantVillage baselines and neural architectures."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_custom_cnn(
    input_shape=(224, 224, 3),
    num_classes=38,
    dropout_rate=0.5,
    dense_units=512,
    filters=(32, 64, 128, 256),
    kernel_size=3,
):
    """Build Model A: a four-block CNN trained from scratch."""
    inputs = keras.Input(shape=input_shape)
    x = inputs
    for block_index, num_filters in enumerate(filters, start=1):
        x = layers.Conv2D(
            num_filters,
            kernel_size,
            padding="same",
            use_bias=False,
            name=f"block{block_index}_conv",
        )(x)
        x = layers.BatchNormalization(name=f"block{block_index}_bn")(x)
        x = layers.Activation("relu", name=f"block{block_index}_relu")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"block{block_index}_pool")(x)

    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dense(dense_units, activation="relu", name="classifier_dense")(x)
    x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="model_a_custom_cnn")


def build_transfer_model(
    base_name="resnet50",
    input_shape=(224, 224, 3),
    num_classes=38,
    freeze_base=True,
    unfreeze_last_n_layers=0,
    dropout_rate=0.5,
    dense_units=512,
):
    """Build a ResNet-50 or VGG16 transfer-learning model."""
    application = base_name.lower()
    if application == "resnet50":
        base = keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
        preprocess = keras.applications.resnet50.preprocess_input
    elif application == "vgg16":
        base = keras.applications.VGG16(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
        preprocess = keras.applications.vgg16.preprocess_input
    else:
        raise ValueError(f"Unsupported transfer-learning model: {base_name}")

    if unfreeze_last_n_layers < 0:
        raise ValueError("unfreeze_last_n_layers must be zero or greater.")

    base.trainable = not freeze_base
    if not freeze_base:
        frozen_layer_count = max(0, len(base.layers) - unfreeze_last_n_layers)
        for layer in base.layers[:frozen_layer_count]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.Lambda(
        lambda images: preprocess(images * 255.0),
        name=f"{application}_preprocess",
    )(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = layers.Dense(dense_units, activation="relu", name="classifier_dense")(x)
    x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=f"{application}_transfer")


def compute_hand_parameter_counts(model):
    """Return total and trainable parameter counts for model reporting."""
    total_params = sum(int(tf.size(variable)) for variable in model.weights)
    trainable_params = sum(int(tf.size(variable)) for variable in model.trainable_weights)
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": total_params - trainable_params,
    }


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
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="model_b")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_c(num_classes=38, input_shape=(224, 224, 3),
                  dense_units=512, dropout_rate=0.5,
                  unfreeze_last_n_layers=25, learning_rate=5e-5):
    """Build Model C: ResNet-50 with the last N layers unfrozen for fine-tuning.

    Args:
        num_classes: number of output classes.
        input_shape: input image shape.
        dense_units: units in the hidden Dense layer.
        dropout_rate: dropout rate before the output layer.
        unfreeze_last_n_layers: number of ResNet-50 layers to unfreeze.
        learning_rate: small learning rate for fine-tuning.

    Returns:
        A compiled Keras model.
    """
    model = build_model_b(num_classes, input_shape, dense_units, dropout_rate)
    model._name = "model_c"

    base = model.get_layer("resnet50")
    base.trainable = True
    for layer in base.layers[:-unfreeze_last_n_layers]:
        layer.trainable = False
    # keep BatchNorm frozen for stable fine-tuning
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def manual_train_step(model, x, y, optimizer, loss_fn):
    """Run one manual training step using tf.GradientTape.

    Args:
        model: a Keras model.
        x: batch of input images.
        y: batch of one-hot labels.
        optimizer: a Keras optimizer.
        loss_fn: a Keras loss function.

    Returns:
        The loss value for this step.
    """
    with tf.GradientTape() as tape:
        preds = model(x, training=True)
        loss = loss_fn(y, preds)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss


if __name__ == "__main__":
    import numpy as np
    x = np.random.rand(8, 224, 224, 3).astype("float32") * 255
    y = keras.utils.to_categorical(np.random.randint(0, 38, 8), 38)

    mb = build_model_b()
    mb.summary()
    mc = build_model_c()
    mc.summary()

    loss = manual_train_step(
        mb, x, y, keras.optimizers.Adam(1e-3),
        keras.losses.CategoricalCrossentropy())
    print("Manual step loss:", float(loss))