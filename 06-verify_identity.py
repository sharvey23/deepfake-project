
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

# Configure command-line arguments
parser = argparse.ArgumentParser(
    description="Deepfake defense verification prototype"
)
parser.add_argument("image", help="Path to cropped facial image")
args = parser.parse_args()

image_path = Path(args.image)
model_path = Path("tmp_checkpoint/best_model.h5")
log_path = Path("verification_log.csv")

# Validate files
if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

if not model_path.is_file():
    raise FileNotFoundError(f"Model not found: {model_path}")

# Load trained deepfake detection model
model = tf.keras.models.load_model(
    model_path, compile=False
)

# Prepare facial image
image = tf.keras.utils.load_img(
    image_path,
    target_size=(128, 128),
    color_mode="rgb"
)

image_array = tf.keras.utils.img_to_array(image)
image_array = np.expand_dims(image_array, axis=0)

# Run deepfake detection
prediction = float(
    model.predict(image_array, verbose=0)[0][0]
)

classification = "REAL" if prediction >= 0.5 else "FAKE"

print("\n--- Deepfake Defense System ---")
print("SIMULATION ONLY - No actual identity authentication")
print(f"Image: {image_path.name}")
print(f"Real score: {prediction:.2%}")
print(f"Fake score: {1 - prediction:.2%}")
print(f"Detector classification: {classification}")

# Collect sensitive request information
print("\n--- Sensitive Request ---")
request = input("Enter request description: ").strip()

# Simulate independent identity verification
print("\n--- Out-of-Band Verification ---")
print("Verify the requester through a trusted,")
print("independent communication channel.")

verified = input(
    "Was identity independently verified? (yes/no): "
).strip().lower() == "yes"

authorized = input(
    "Was the specific request authorized? (yes/no): "
).strip().lower() == "yes"

# Make security decision
if not verified:
    decision = "BLOCKED"
    reason = "Independent identity verification failed"

elif not authorized:
    decision = "BLOCKED"
    reason = "Request authorization failed"

elif classification == "FAKE":
    decision = "REVIEW REQUIRED"
    reason = "Verification passed but detector flagged image"

else:
    decision = "APPROVED"
    reason = "Identity verification and authorization passed"

# Display final decision
print("\n--- Final Security Decision ---")
print(f"Decision: {decision}")
print(f"Reason: {reason}")

# Record decision in audit log
write_header = not log_path.exists() or log_path.stat().st_size == 0

with open(log_path, "a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    if write_header:
        writer.writerow([
            "Timestamp",
            "Image",
            "Request",
            "Real_Score",
            "Fake_Score",
            "Detector_Classification",
            "Identity_Verified",
            "Request_Authorized",
            "Decision",
            "Reason"
        ])

    writer.writerow([
        datetime.now(timezone.utc).isoformat(),
        image_path.name,
        request,
        round(prediction, 4),
        round(1 - prediction, 4),
        classification,
        verified,
        authorized,
        decision,
        reason
    ])

print("\nDecision recorded in verification_log.csv")
