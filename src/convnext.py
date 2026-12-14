"""Member 5's from-scratch ConvNeXt model."""
import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="M5")
class LayerScale(layers.Layer):
    def build(self, input_shape):
        self.gamma = self.add_weight(
            name="gamma", shape=(input_shape[-1],),
            initializer=tf.keras.initializers.Constant(1e-6),
        )

    def call(self, inputs):
        return inputs * tf.cast(self.gamma, inputs.dtype)


def convnext_block(x, dim, drop_path):
    shortcut = x
    x = layers.DepthwiseConv2D(7, padding="same")(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Dense(4 * dim, activation="gelu")(x)
    x = layers.Dense(dim)(x)
    x = LayerScale()(x)
    # One dropout decision per image, shared across the residual branch.
    if drop_path:
        x = layers.Dropout(drop_path, noise_shape=(None, 1, 1, 1))(x)
    return layers.Add()([shortcut, x])


def build_convnext(input_shape=(256, 256, 3), num_classes=11, dropout_rate=0.3):
    dims = (64, 128, 256, 512)
    depths = (2, 2, 4, 2)
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(dims[0], 4, strides=4)(inputs)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    index = 0
    for stage, (dim, depth) in enumerate(zip(dims, depths)):
        if stage:
            x = layers.LayerNormalization(epsilon=1e-6)(x)
            x = layers.Conv2D(dim, 2, strides=2)(x)
        for _ in range(depth):
            x = convnext_block(x, dim, drop_path=0.1 * index / (sum(depths) - 1))
            index += 1

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Dropout(dropout_rate)(x)
    probs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, probs, name="CustomConvNeXt")


if __name__ == "__main__":
    model = build_convnext()
    model.summary()
    y = model(tf.random.uniform((2, 256, 256, 3)), training=False)
    tf.debugging.assert_type(y, tf.float32)
    tf.debugging.assert_equal(tf.shape(y), [2, 11])
    tf.debugging.assert_all_finite(y, "Invalid probabilities")
    tf.debugging.assert_near(tf.reduce_sum(y, axis=1), tf.ones(2), atol=1e-5)
    print("Forward pass OK", y.shape, model.count_params())
