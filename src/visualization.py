import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Load evaluation results
results = np.load(
    os.path.join(OUTPUT_DIR, "evaluation_metrics.json"),
    allow_pickle=True
) if False else None

with open(os.path.join(OUTPUT_DIR, "evaluation_metrics.json")) as f:
    metrics = json.load(f)

data = np.load(
    os.path.join(OUTPUT_DIR, "y_test.npy")
)

import pandas as pd

df = pd.read_csv(
    os.path.join(OUTPUT_DIR, "anomaly_results.csv")
)

# 1. Confusion Matrix
cm = np.array(metrics["confusion_matrix"])

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Abnormal"],
    yticklabels=["Normal", "Abnormal"]
)

plt.title("Industrial Anomaly Detection - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png")
)
plt.close()

# 2. Reconstruction Error Distribution
plt.figure(figsize=(9, 5))

normal_errors = df[
    df["Actual"] == 0
]["Reconstruction_Error"]

abnormal_errors = df[
    df["Actual"] == 1
]["Reconstruction_Error"]

plt.hist(
    normal_errors,
    bins=50,
    alpha=0.6,
    label="Normal"
)

plt.hist(
    abnormal_errors,
    bins=50,
    alpha=0.6,
    label="Abnormal"
)

plt.axvline(
    metrics["threshold"],
    linestyle="--",
    label="Detection Threshold"
)

plt.title("Reconstruction Error Distribution")
plt.xlabel("Reconstruction Error")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "error_distribution.png")
)
plt.close()

print("\nVISUALIZATION COMPLETED!")
print("Generated:")
print("1. outputs/confusion_matrix.png")
print("2. outputs/error_distribution.png")