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

if __package__:
    from .convnext import build_convnext
    from .hybrid_vit import build_hybrid_vit
else:
    from convnext import build_convnext
    from hybrid_vit import build_hybrid_vit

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


def build_vgg(
    input_shape: Tuple[int, int, int] = (256, 256, 3),
    num_classes: int = 11,
    dropout_rate: float = 0.35,
) -> tf.keras.Model:
    """Build the team's five-stage VGG baseline with randomly initialized weights."""
    inputs = layers.Input(shape=input_shape, name="image")
    x = inputs
    for stage, filters in enumerate((32, 64, 128, 256, 512), start=1):
        for index in (1, 2):
            prefix = f"block{stage}_conv{index}"
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=prefix)(x)
            x = layers.BatchNormalization(name=f"{prefix}_bn")(x)
            x = layers.ReLU(name=f"{prefix}_relu")(x)
        x = layers.MaxPool2D(2, name=f"block{stage}_pool")(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="probs")(x)
    return tf.keras.Model(inputs, outputs, name="CustomVGG")


#3id
def residual_block(x, filters, stride=1):
    shortcut = x

    # Main Path
    x = layers.Conv2D(
        filters, 3, strides=stride,
        padding="same", use_bias=False,
        kernel_initializer="he_normal"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(
        filters, 3,
        padding="same", use_bias=False,
        kernel_initializer="he_normal"
    )(x)

    x = layers.BatchNormalization()(x)

    # Shortcut Path
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters, 1, strides=stride,
            padding="same", use_bias=False,
            kernel_initializer="he_normal"
        )(shortcut)

        shortcut = layers.BatchNormalization()(shortcut)

    # Merge Both Paths
    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)

    return x


def build_resnet(
        
    input_shape: Tuple[int, int, int] = (256, 256, 3),
    num_classes: int = 11,
    dropout_rate: float = 0.3,
) -> tf.keras.Model:

    inputs = layers.Input(shape=input_shape, name="image")

     # Stem
    x = layers.Conv2D(
        64, 3, strides=2,
        padding="same", use_bias=False,
        kernel_initializer="he_normal"
    )(inputs)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(
        64, 3,
        padding="same", use_bias=False,
        kernel_initializer="he_normal"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.MaxPool2D(
        3, strides=2, padding="same"
    )(x)

    # Stage 1
    x = residual_block(x, 64, stride=1)
    x = residual_block(x, 64, stride=1)

    # Stage 2
    x = residual_block(x, 128, stride=2)
    x = residual_block(x, 128, stride=1)

    # Stage 3
    x = residual_block(x, 256, stride=2)
    x = residual_block(x, 256, stride=1)

    # Stage 4
    x = residual_block(x, 512, stride=2)
    x = residual_block(x, 512, stride=1)

    # Classification Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="probs"
    )(x)

    return tf.keras.Model(inputs, outputs, name="CustomResNet")

# ============================================================
# ELJOO - CustomMultiScaleSE
# ============================================================

def conv_bn_relu(x, filters, kernel_size, strides=1, dilation_rate=1):

    x = layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        dilation_rate=dilation_rate,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    return x


def se_block(x, reduction=16):


    channels = x.shape[-1]

    s = layers.GlobalAveragePooling2D()(x)

    s = layers.Dense(
        max(channels // reduction, 1),
        activation="relu"
    )(s)

    s = layers.Dense(
        channels,
        activation="sigmoid"
    )(s)

    s = layers.Reshape((1, 1, channels))(s)

    return layers.Multiply()([x, s])


def multi_scale_block(x, filters):

    branch = filters // 4

    b1 = conv_bn_relu(x, branch, 1)

    b2 = conv_bn_relu(x, branch, 1)
    b2 = conv_bn_relu(b2, branch, 3)

    b3 = conv_bn_relu(x, branch, 1)
    b3 = conv_bn_relu(
        b3,
        branch,
        3,
        dilation_rate=2
    )

    b4 = layers.MaxPooling2D(
        pool_size=3,
        strides=1,
        padding="same"
    )(x)

    b4 = conv_bn_relu(b4, branch, 1)

    # Combine all branches
    y = layers.Concatenate()([b1, b2, b3, b4])

    # Project concatenated features
    y = layers.Conv2D(
        filters=filters,
        kernel_size=1,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal"
    )(y)

    y = layers.BatchNormalization()(y)

    # Channel attention
    y = se_block(y)

    # Residual shortcut
    shortcut = x

    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(
            filters=filters,
            kernel_size=1,
            padding="same",
            use_bias=False,
            kernel_initializer="he_normal"
        )(shortcut)

        shortcut = layers.BatchNormalization()(shortcut)

    # Residual addition
    y = layers.Add()([y, shortcut])

    return layers.ReLU()(y)


def build_multiscale_se(
    input_shape=(256, 256, 3),
    num_classes=11,
    dropout_rate=0.35
):

    inputs = layers.Input(
        shape=input_shape,
        name="image"
    )
    x = conv_bn_relu(inputs, 64, 3, strides=2)
    x = conv_bn_relu(x, 64, 3)
    stages = [
        (96, 2),
        (192, 2),
        (384, 3),
        (640, 3),
    ]

    for filters, num_blocks in stages:

        # Downsampling
        x = layers.MaxPooling2D(
            pool_size=2,
            strides=2,
            padding="valid"
        )(x)

        # Multi-scale residual blocks
        for _ in range(num_blocks):
            x = multi_scale_block(x, filters)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="probs"
    )(x)

    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="CustomMultiScaleSE"
    )

MODEL_REGISTRY: Dict[str, ModelBuilder] = {
    "smoke": _build_smoke_cnn,
    "vgg": build_vgg,
    "resnet": build_resnet,
    "multiscale_se": build_multiscale_se,
    "convnext": build_convnext,
    "hybrid_vit": build_hybrid_vit,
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
    
  # 3id

