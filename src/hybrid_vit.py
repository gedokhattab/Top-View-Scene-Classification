"""From-scratch hybrid CNN and Vision Transformer classifier."""

import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="SceneClassification")
class SpatialPositionEmbedding(layers.Layer):
    """Learn a position vector for every spatial token."""

    def build(self, input_shape):
        self.embedding = self.add_weight(
            name="embedding",
            shape=(input_shape[1], input_shape[2]),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + tf.cast(self.embedding, inputs.dtype)


def _encoder_block(tokens, embed_dim, heads, dropout_rate):
    normalized = layers.LayerNormalization(epsilon=1e-6)(tokens)
    attention = layers.MultiHeadAttention(
        num_heads=heads, key_dim=embed_dim // heads, dropout=dropout_rate,
    )(normalized, normalized)
    tokens = layers.Add()([tokens, attention])

    mlp = layers.LayerNormalization(epsilon=1e-6)(tokens)
    mlp = layers.Dense(4 * embed_dim, activation="gelu")(mlp)
    mlp = layers.Dropout(dropout_rate)(mlp)
    mlp = layers.Dense(embed_dim)(mlp)
    mlp = layers.Dropout(dropout_rate)(mlp)
    return layers.Add()([tokens, mlp])


def build_hybrid_vit(
    input_shape=(256, 256, 3), num_classes=11, dropout_rate=0.3,
):
    """Encode spatial tokens from a CNN stem and return float32 probabilities."""
    embed_dim = 128
    inputs = layers.Input(shape=input_shape, name="image")
    features = inputs
    for channels, stride in ((32, 4), (64, 2), (embed_dim, 2)):
        features = layers.Conv2D(
            channels, 3, strides=stride, padding="same", use_bias=False,
        )(features)
        features = layers.BatchNormalization()(features)
        features = layers.Activation("gelu")(features)

    token_count = features.shape[1] * features.shape[2]
    tokens = layers.Reshape((token_count, embed_dim), name="spatial_tokens")(features)
    tokens = SpatialPositionEmbedding(name="spatial_positions")(tokens)
    for _ in range(3):
        tokens = _encoder_block(tokens, embed_dim, heads=4, dropout_rate=0.1)

    features = layers.GlobalAveragePooling1D()(tokens)
    features = layers.LayerNormalization(epsilon=1e-6)(features)
    features = layers.Dropout(dropout_rate)(features)
    probabilities = layers.Dense(
        num_classes, activation="softmax", dtype="float32", name="probs",
    )(features)
    return tf.keras.Model(inputs, probabilities, name="CustomHybridViT")
