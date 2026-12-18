import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


# ==========================================
# INDUSTRIAL ANOMALY DETECTION
# AUTOENCODER MODEL TRAINING
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)


# 1. LOAD PREPROCESSED DATA

print("\nLoading preprocessed data...")

X_train = np.load(os.path.join(OUTPUT_DIR, "X_train.npy"))
X_val = np.load(os.path.join(OUTPUT_DIR, "X_val.npy"))

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)


# 2. BUILD AUTOENCODER

print("\nBuilding Autoencoder Architecture...")

input_layer = Input(shape=(X_train.shape[1],))

# Encoder
encoded = Dense(16, activation="relu")(input_layer)
encoded = Dense(8, activation="relu")(encoded)

# Bottleneck
bottleneck = Dense(3, activation="relu")(encoded)

# Decoder
decoded = Dense(8, activation="relu")(bottleneck)
decoded = Dense(16, activation="relu")(decoded)

# Output
output_layer = Dense(X_train.shape[1], activation="linear")(decoded)

autoencoder = Model(inputs=input_layer, outputs=output_layer)

autoencoder.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse"
)

autoencoder.summary()


# 3. TRAIN AUTOENCODER

print("\nStarting Autoencoder Training...")

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=5,
    min_lr=0.00001
)

history = autoencoder.fit(
    X_train,
    X_train,
    epochs=100,
    batch_size=64,
    validation_data=(X_val, X_val),
    callbacks=[early_stopping, reduce_lr],
    shuffle=True,
    verbose=1
)


# 4. SAVE TRAINED MODEL

model_path = os.path.join(MODEL_DIR, "autoencoder.keras")

autoencoder.save(model_path)

print("\nModel saved successfully:", model_path)


# 5. CALCULATE RECONSTRUCTION ERRORS

print("\nCalculating Reconstruction Errors...")

val_predictions = autoencoder.predict(X_val, verbose=0)

val_errors = np.mean(
    np.square(X_val - val_predictions),
    axis=1
)


# 6. DETERMINE ANOMALY THRESHOLD

# Threshold is determined using only normal validation observations.
# The 99th percentile allows approximately 1% validation
# observations to exceed the threshold.

threshold = float(np.percentile(val_errors, 99))

threshold_path = os.path.join(MODEL_DIR, "threshold.json")

with open(threshold_path, "w") as file:
    json.dump(
        {"threshold": threshold},
        file,
        indent=4
    )

print("\nAnomaly Threshold:", threshold)


# 7. PLOT TRAINING AND VALIDATION LOSS

plt.figure(figsize=(9, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Autoencoder Training Performance")
plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "training_loss.png"),
    dpi=300
)

plt.close()


# 8. PLOT RECONSTRUCTION ERROR DISTRIBUTION

plt.figure(figsize=(9, 5))

plt.hist(
    val_errors,
    bins=50,
    alpha=0.7,
    label="Normal Validation Errors"
)

plt.axvline(
    threshold,
    linestyle="--",
    label="Anomaly Threshold"
)

plt.title("Normal Reconstruction Error Distribution")
plt.xlabel("Reconstruction Error")
plt.ylabel("Frequency")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "reconstruction_threshold.png"),
    dpi=300
)

plt.close()


# 9. DISPLAY RESULTS

print("\n==========================================")
print("AUTOENCODER TRAINING COMPLETED")
print("==========================================")

print("Model Architecture: Encoder + Bottleneck + Decoder")
print("Input Features:", X_train.shape[1])
print("Training Observations:", len(X_train))
print("Validation Observations:", len(X_val))
print("Epochs Completed:", len(history.history["loss"]))
print("Final Training Loss:", history.history["loss"][-1])
print("Final Validation Loss:", history.history["val_loss"][-1])
print("Anomaly Threshold:", threshold)

print("\nGenerated Files:")
print("models/autoencoder.keras")
print("models/threshold.json")
print("outputs/training_loss.png")
print("outputs/reconstruction_threshold.png")

print("\nAUTOENCODER READY FOR ANOMALY DETECTION!")