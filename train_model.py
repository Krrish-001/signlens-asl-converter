import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models, callbacks
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so it never blocks on macOS
import matplotlib.pyplot as plt


# 1. Load extracted dataset
data = np.load("model/dataset.npz")
X, y, labels = data["X"], data["y"], data["labels"]
print(f"Loaded {len(X)} samples across {len(labels)} classes.")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)

# 2. Production-grade MLP with GaussianNoise for real-world webcam robustness
model = models.Sequential([
    layers.Input(shape=(X.shape[1],)),
    layers.GaussianNoise(0.015),  # Simulates webcam landmark jitter during training
    layers.Dense(256, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.25),
    layers.Dense(64, activation="relu"),
    layers.BatchNormalization(),
    layers.Dense(len(labels), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

cbs = [
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    callbacks.ModelCheckpoint("model/sign_cnn.keras", monitor="val_accuracy", save_best_only=True)
]

def augment_landmarks_3d(coords_flat, max_angle_deg=15):
    """Randomly rotates the 21x3 hand landmarks in 3D space to simulate different webcam angles."""
    coords = coords_flat[:63].reshape(21, 3).copy()
    angles = np.radians(np.random.uniform(-max_angle_deg, max_angle_deg, size=3))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)

    # 3D Rotation matrices (X, Y, Z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx

    rotated = coords @ R.T
    # Recompute the 10 pairwise distances after rotation (distances stay invariant, add tiny jitter)
    dists = coords_flat[63:] + np.random.normal(0, 0.005, size=10)
    return np.concatenate([rotated.flatten(), dists]).astype(np.float32)

# 3. Train
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=64,
    callbacks=cbs
)

prefix = "letter"

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="Train")
axes[0].plot(history.history["val_accuracy"], label="Validation")
axes[0].set_title(f"{prefix.title()} Model Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Train")
axes[1].plot(history.history["val_loss"], label="Validation")
axes[1].set_title(f"{prefix.title()} Model Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"model/{prefix}_training_curves.png", dpi=150)
plt.close()
print(f"Saved model/{prefix}_training_curves.png")


# 4. Evaluate
y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
print("\n--- Classification Report ---")
print(classification_report(y_val, y_pred, target_names=labels))

np.save("model/labels.npy", labels)
print("Saved best model to model/sign_cnn.keras")
