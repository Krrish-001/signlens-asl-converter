import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras import layers, models, callbacks
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so it never blocks on macOS
import matplotlib.pyplot as plt


data = np.load("model/phrases_dataset.npz")
X, y, labels = data["X"], data["y"], data["labels"]
print(f"Loaded {len(X)} sequences across {len(labels)} phrases.")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)

model = models.Sequential([
    layers.Input(shape=(30, 126)),
    layers.GaussianNoise(0.015),
    layers.Conv1D(128, kernel_size=3, activation="relu", padding="same"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Bidirectional(layers.GRU(64, return_sequences=False)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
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
    callbacks.ModelCheckpoint("model/phrase_gru.keras", monitor="val_accuracy", save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    callbacks=cbs
)

prefix = "phrase"  # change to "phrase" in train_phrases.py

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


y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
print("\n--- Phrase Classification Report ---")
print(classification_report(y_val, y_pred, target_names=labels))

np.save("model/phrase_labels.npy", labels)
print("Saved phrase model to model/phrase_gru.keras")