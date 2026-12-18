import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ==========================================
# INDUSTRIAL ANOMALY DETECTION
# DATA PREPROCESSING
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "ai4i2020.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# 1. LOAD DATASET

print("\nLoading Industrial Dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# 2. SELECT SENSOR FEATURES

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[FEATURES].copy()
y = df["Machine failure"].astype(int).copy()


# 3. CHECK MISSING VALUES

print("\nChecking Missing Values:")

print(X.isnull().sum())

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Dataset contains missing values.")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Unexpected machine failure labels.")


# 4. SEPARATE NORMAL AND ABNORMAL DATA

normal_data = X[y == 0]
abnormal_data = X[y == 1]

print("\nNormal Observations:", len(normal_data))
print("Abnormal Observations:", len(abnormal_data))


# 5. SPLIT NORMAL DATA

# 70% normal data for training
# 15% normal data for validation
# 15% normal data for testing

normal_train, normal_temp = train_test_split(
    normal_data,
    test_size=0.30,
    random_state=42
)

normal_val, normal_test = train_test_split(
    normal_temp,
    test_size=0.50,
    random_state=42
)


# 6. NORMALIZE SENSOR DATA

scaler = StandardScaler()

X_train = scaler.fit_transform(normal_train)

X_val = scaler.transform(normal_val)

X_normal_test = scaler.transform(normal_test)

X_abnormal = scaler.transform(abnormal_data)


# 7. PREPARE TEST DATA

X_test = np.concatenate(
    [X_normal_test, X_abnormal],
    axis=0
)

y_test = np.concatenate([
    np.zeros(len(X_normal_test), dtype=int),
    np.ones(len(X_abnormal), dtype=int)
])


# 8. SAVE PROCESSED DATA

np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)

np.save(os.path.join(OUTPUT_DIR, "X_val.npy"), X_val)

np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)

np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)

with open(
    os.path.join(MODEL_DIR, "features.json"),
    "w"
) as f:
    json.dump(FEATURES, f, indent=4)


# 9. DISPLAY FINAL RESULTS

print("\n===================================")
print("DATA PREPROCESSING COMPLETED")
print("===================================")

print("Training Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)

print("\nTest Normal:", np.sum(y_test == 0))
print("Test Abnormal:", np.sum(y_test == 1))

print("\nSaved Files:")
print("X_train.npy")
print("X_val.npy")
print("X_test.npy")
print("y_test.npy")
print("scaler.pkl")
print("features.json")

print("\nPreprocessing Successfully Completed!")