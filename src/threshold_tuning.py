import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

print("\nLoading Autoencoder...")

model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "autoencoder.keras")
)

X_val = np.load(os.path.join(OUTPUT_DIR, "X_val.npy"))

# Calculate reconstruction errors on normal validation data
reconstructed = model.predict(X_val, verbose=0)

errors = np.mean(
    np.square(X_val - reconstructed),
    axis=1
)

# Compare different thresholds using normal validation data only
percentiles = [90, 95, 97, 98, 99, 99.5]

print("\nTHRESHOLD COMPARISON")
print("-" * 55)

best_threshold = None
best_percentile = None

for percentile in percentiles:

    threshold = float(np.percentile(errors, percentile))

    # False positive rate on normal validation observations
    false_positives = np.sum(errors > threshold)
    false_positive_rate = false_positives / len(errors)

    print(
        f"Percentile: {percentile:5}% | "
        f"Threshold: {threshold:.6f} | "
        f"False Positive Rate: {false_positive_rate:.2%}"
    )

    if percentile == 99:
        best_threshold = threshold
        best_percentile = percentile

# Save selected threshold
with open(os.path.join(MODEL_DIR, "threshold.json"), "w") as f:
    json.dump({
        "threshold": best_threshold,
        "method": "99th percentile of normal validation reconstruction errors",
        "percentile": best_percentile
    }, f, indent=4)

print("\nSelected threshold:", best_threshold)
print("Threshold saved successfully!")