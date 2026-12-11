"""Shared registry of from-scratch tf.keras models (Section 4A of PROJECT_PLAYBOOK.md).

STRICT RULE:
- ONLY use `tf.keras.layers` (or custom `tf.keras.layers.Layer` subclasses).
- NEVER import or use `tf.keras.applications.*`, `torchvision.models.*`, or `timm`.
- Final classification layer MUST output `(batch, num_classes)` softmax probabilities
  with `dtype="float32"` so `mixed_float16` GPU training stays numerically safe.

Members 2-5 register their model builders in `MODEL_REGISTRY` below:
- Member 2: `"vgg"`           -> `build_vgg`
- Member 3: `"resnet"`        -> `build_resnet`
- Member 4: `"multiscale_se"` -> `build_multiscale_se`
- Member 5: `"convnext"` / `"hybrid_vit"` -> `build_convnext` / `build_hybrid_vit`
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import tensorflow as tf
from tensorflow.keras import layers

ModelBuilder = Callable[[Tuple[int, int, int], int, float], tf.keras.Model]


def _build_smoke_cnn(
    input_shape: Tuple[int, int, int] = (256, 256, 3),
    num_classes: int = 11,
    dropout_rate: float = 0.2,
) -> tf.keras.Model:
    """Tiny from-scratch CNN strictly for pipeline `--smoke-test` verification."""
    inputs = layers.Input(shape=input_shape, name="image")
    x = layers.Conv2D(16, 3, strides=2, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D(2)(x)
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling2D()(x)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="probs",
    )(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="smoke_cnn")


# Members 2-5 add their builders to MODEL_REGISTRY:
MODEL_REGISTRY: Dict[str, ModelBuilder] = {
    "smoke": _build_smoke_cnn,
}


def get_model(
    name: str,
    input_shape: Tuple[int, int, int] = (256, 256, 3),
    num_classes: int = 11,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Instantiate a registered from-scratch model by name."""
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise KeyError(
            f"Model '{name}' is not registered in src/models.py yet. "
            f"Currently registered: [{available}]. "
            f"(Expected keys from Members 2-5: 'vgg', 'resnet', 'multiscale_se', 'convnext', 'hybrid_vit')"
        )
    return MODEL_REGISTRY[key](
        input_shape=input_shape,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
    )
