import tensorflow as tf
from src.models import get_model

model = get_model("resnet")

# Model Architecture
model.summary()

# Dummy Input
x = tf.random.uniform((2, 256, 256, 3))

# Forward Pass
y = model(x, training=False)

print("Input Shape:", x.shape)
print("Output Shape:", y.shape)
print("Output dtype:", y.dtype)
print("Probability Sums:", tf.reduce_sum(y, axis=1).numpy())
print("Total Parameters:", model.count_params())

# Verification
assert y.shape == (2, 11)
assert y.dtype == tf.float32
tf.debugging.assert_all_finite(y, "Invalid predictions")
tf.debugging.assert_near(
    tf.reduce_sum(y, axis=1),
    tf.ones(2),
    atol=1e-5
)

print("All ResNet tests passed!")