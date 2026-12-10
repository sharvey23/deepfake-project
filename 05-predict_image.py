
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf

# Configure command-line arguments
parser = argparse.ArgumentParser(
    description="Classify a facial image as real or fake."
)
parser.add_argument("image", help="Path to a cropped facial image")
args = parser.parse_args()

image_path = Path(args.image)
model_path = Path("tmp_checkpoint/best_model.h5")

# Verify files exist
if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

if not model_path.is_file():
    raise FileNotFoundError(f"Model not found: {model_path}")

# Load the trained model
model = tf.keras.models.load_model(
    model_path, compile=False
)

# Prepare the image
image = tf.keras.utils.load_img(
    image_path,
    target_size=(128, 128),
    color_mode="rgb"
)

image_array = tf.keras.utils.img_to_array(image)
image_array = np.expand_dims(image_array, axis=0)

# Generate prediction
prediction = float(
    model.predict(image_array, verbose=0)[0][0]
)

classification = "REAL" if prediction >= 0.5 else "FAKE"

# Display results
print("\n--- Deepfake Detection Result ---")
print(f"Image: {image_path.name}")
print(f"Real score: {prediction:.2%}")
print(f"Fake score: {1 - prediction:.2%}")
print(f"Classification: {classification}")
print("\nWarning: Experimental model. Do not use")
print("as the sole method of identity verification.")
