import tensorflow as tf
import numpy as np
import os

# Training data for y = 2x
x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 4, 6, 8, 10], dtype=float)

# Build the model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, input_shape=[1])
])

# Compile the model
model.compile(optimizer='sgd', loss='mean_squared_error')

# Load previous weights if they exist
if os.path.exists('model_weights.weights.h5'):
    model.load_weights('model_weights.weights.h5')
    print("Model weights loaded successfully.")
else:
    print("You're chopped")

# Train the model
for epoch in range(100):
    model.fit(x, y, epochs=1, verbose=0)
    print("Training epoch: ", epoch)

# Save the model weights
model.save_weights('model_weights.weights.h5')
print("Model weights saved successfully.")

# Test prediction
print("Prediction for x=6: ", model.predict(np.array([6.0])))