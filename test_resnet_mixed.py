import tensorflow as tf
from src.models import get_model

tf.keras.mixed_precision.set_global_policy("mixed_float16")

model = get_model("resnet")

x = tf.random.uniform((2, 256, 256, 3))
y = model(x, training=False)

print("Global Policy:", tf.keras.mixed_precision.global_policy())
print("Conv Compute dtype:", model.layers[1].compute_dtype)
print("Output Shape:", y.shape)
print("Output dtype:", y.dtype)
print("Probability Sums:", tf.reduce_sum(y, axis=1).numpy())

assert y.shape == (2, 11)
assert y.dtype == tf.float32
assert model.layers[1].compute_dtype == "float16"

tf.debugging.assert_all_finite(y, "Invalid predictions")

tf.debugging.assert_near(
    tf.reduce_sum(y, axis=1),
    tf.ones(2),
    atol=1e-5
)

print("Mixed Precision tests passed!")