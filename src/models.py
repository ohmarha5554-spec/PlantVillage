"""Model definitions for Model B and Model C (transfer learning on PlantVillage)."""


def build_model_b(num_classes=38, input_shape=(224, 224, 3)):
    """Build Model B: pretrained base (frozen) plus a new classifier head.

    Args:
        num_classes: number of output classes.
        input_shape: input image shape.

    Returns:
        A compiled-ready Keras model.
    """
    pass


def build_model_c(num_classes=38, input_shape=(224, 224, 3)):
    """Build Model C: pretrained base with the last block unfrozen for fine-tuning.

    Args:
        num_classes: number of output classes.
        input_shape: input image shape.

    Returns:
        A compiled-ready Keras model.
    """
    pass