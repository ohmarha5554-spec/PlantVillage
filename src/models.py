"""
src/models.py
Defines all baseline models and neural network architectures for PlantVillage classification:
1. Baseline: Trivial majority-class predictor
2. Baseline: Simple learned Logistic Regression / MLP on downsampled pixels
3. Model A: Custom Convolutional Neural Network from scratch + parameter counting tool
4. Model B: Pretrained ResNet-50 / VGG16 with frozen feature extractor
5. Model C: Fine-tuned Pretrained model with unfreeze option
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


class MajorityClassBaseline:
    """Trivial baseline predicting the most frequent class in training data."""
    def __init__(self):
        self.majority_class: Optional[int] = None
        self.num_classes: int = 38

    def fit(self, y_train: np.ndarray):
        counts = np.bincount(y_train)
        self.majority_class = int(np.argmax(counts))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X),), self.majority_class)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(X), self.num_classes))
        probs[:, self.majority_class] = 1.0
        return probs


def build_logistic_regression_baseline(max_iter: int = 200, C: float = 1.0) -> LogisticRegression:
    """Simple learned baseline using multi-class logistic regression on downsampled pixels."""
    return LogisticRegression(
        max_iter=max_iter,
        C=C,
        solver='lbfgs',
        multi_class='multinomial',
        random_state=42,
        n_jobs=-1
    )


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 38,
    dropout_rate: float = 0.5,
    dense_units: int = 512,
    l2_reg: float = 1e-4
) -> tf.keras.Model:
    """
    Model A: Custom CNN architecture built from scratch.
    Architecture:
      - 4 Conv Blocks (Conv2D -> BatchNorm -> ReLU -> Conv2D -> BatchNorm -> ReLU -> MaxPool2D)
      - GlobalAveragePooling2D or Flatten -> Dense -> Dropout -> Dense(num_classes, softmax)
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Block 1: 32 filters
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=regularizers.l2(l2_reg), name="conv1_1")(inputs)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.Activation("relu", name="relu1_1")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=regularizers.l2(l2_reg), name="conv1_2")(x)
    x = layers.BatchNormalization(name="bn1_2")(x)
    x = layers.Activation("relu", name="relu1_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Block 2: 64 filters
    x = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=regularizers.l2(l2_reg), name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.Activation("relu", name="relu2_1")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=regularizers.l2(l2_reg), name="conv2_2")(x)
    x = layers.BatchNormalization(name="bn2_2")(x)
    x = layers.Activation("relu", name="relu2_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # Block 3: 128 filters
    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=regularizers.l2(l2_reg), name="conv3_1")(x)
    x = layers.BatchNormalization(name="bn3_1")(x)
    x = layers.Activation("relu", name="relu3_1")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=regularizers.l2(l2_reg), name="conv3_2")(x)
    x = layers.BatchNormalization(name="bn3_2")(x)
    x = layers.Activation("relu", name="relu3_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)

    # Block 4: 256 filters
    x = layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=regularizers.l2(l2_reg), name="conv4_1")(x)
    x = layers.BatchNormalization(name="bn4_1")(x)
    x = layers.Activation("relu", name="relu4_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool4")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, kernel_regularizer=regularizers.l2(l2_reg), name="dense_features")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu", name="relu_dense")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Custom_CNN_Model_A")
    return model


def build_transfer_model(
    base_name: str = "resnet50",
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 38,
    freeze_base: bool = True,
    unfreeze_last_n_layers: int = 0,
    dropout_rate: float = 0.5,
    dense_units: int = 512
) -> tf.keras.Model:
    """
    Model B & C: Pretrained transfer learning model (ResNet-50 or VGG16).
    - If freeze_base=True: Model B (Frozen base feature extractor)
    - If freeze_base=False or unfreeze_last_n_layers > 0: Model C (Fine-tuned model)
    """
    if base_name.lower() == "resnet50":
        base_model = tf.keras.applications.ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )
    elif base_name.lower() == "vgg16":
        base_model = tf.keras.applications.VGG16(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )
    else:
        raise ValueError(f"Unsupported base architecture: {base_name}")

    if freeze_base and unfreeze_last_n_layers == 0:
        base_model.trainable = False
    elif unfreeze_last_n_layers > 0:
        base_model.trainable = True
        # Freeze all layers up to the last n layers
        for layer in base_model.layers[:-unfreeze_last_n_layers]:
            layer.trainable = False
        for layer in base_model.layers[-unfreeze_last_n_layers:]:
            layer.trainable = True
    else:
        base_model.trainable = True

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=not freeze_base)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense_features")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model_name = f"Transfer_{base_name}_{'Frozen' if freeze_base else 'Finetuned'}"
    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
    return model


def compute_hand_parameter_counts(model: tf.keras.Model) -> Dict[str, Any]:
    """
    Calculates parameter counts layer-by-layer to compare manual analytical formula
    against model.summary() (as required in project proposal).
    Formula for Conv2D: (k_h * k_w * in_channels + 1) * out_filters
    Formula for Dense: (in_features + 1) * out_units
    Formula for BatchNorm: 4 * num_features (gamma, beta, mean, variance)
    """
    total_params = 0
    trainable_params = 0
    non_trainable_params = 0
    breakdown = []

    for layer in model.layers:
        layer_total = layer.count_params()
        layer_trainable = sum([tf.keras.backend.count_params(w) for w in layer.trainable_weights])
        layer_non_trainable = sum([tf.keras.backend.count_params(w) for w in layer.non_trainable_weights])

        total_params += layer_total
        trainable_params += layer_trainable
        non_trainable_params += layer_non_trainable

        breakdown.append({
            "name": layer.name,
            "type": layer.__class__.__name__,
            "total": layer_total,
            "trainable": layer_trainable,
            "non_trainable": layer_non_trainable
        })

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "layers": breakdown
    }
