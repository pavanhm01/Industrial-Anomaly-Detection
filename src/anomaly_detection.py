import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

print("\nLoading trained Autoencoder...")

# Load trained model
model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "autoencoder.keras")
)

# Load anomaly threshold
with open(os.path.join(MODEL_DIR, "threshold.json")) as f:
    threshold = json.load(f)["threshold"]

# Load testing data
X_test = np.load(os.path.join(OUTPUT_DIR, "X_test.npy"))
y_test = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

print("Model loaded successfully!")
print("Testing observations:", len(X_test))
print("Threshold:", threshold)

# Reconstruct test observations
print("\nDetecting anomalies...")

reconstructed = model.predict(X_test, verbose=0)

# Calculate reconstruction errors
errors = np.mean(
    np.square(X_test - reconstructed),
    axis=1
)

# Predict anomalies
y_pred = (errors > threshold).astype(int)

# Calculate evaluation metrics
precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

cm = confusion_matrix(y_test, y_pred)

print("\n====================================")
print("ANOMALY DETECTION RESULTS")
print("====================================")

print("Actual Normal:", np.sum(y_test == 0))
print("Actual Abnormal:", np.sum(y_test == 1))

print("Predicted Normal:", np.sum(y_pred == 0))
print("Predicted Abnormal:", np.sum(y_pred == 1))

print("\nPrecision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Abnormal"],
    zero_division=0
))

# Save predictions
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Reconstruction_Error": errors,
    "Machine_Status": [
        "ABNORMAL" if p == 1 else "NORMAL"
        for p in y_pred
    ]
})

results.to_csv(
    os.path.join(OUTPUT_DIR, "anomaly_results.csv"),
    index=False
)

# Save evaluation metrics
metrics = {
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "threshold": float(threshold),
    "confusion_matrix": cm.tolist()
}

with open(
    os.path.join(OUTPUT_DIR, "evaluation_metrics.json"),
    "w"
) as f:
    json.dump(metrics, f, indent=4)

print("\nResults saved successfully!")
print("outputs/anomaly_results.csv")
print("outputs/evaluation_metrics.json")

print("\nANOMALY DETECTION COMPLETED!")