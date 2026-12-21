import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model

from utils.preprocessing import extract_features, extract_two_hand_frame


def measure_latency(fn, warmup: int = 10, runs: int = 200) -> dict:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    return {
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "effective_fps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
    }


def save_confusion_matrix(y_true, y_pred, labels, out_path: str, title: str, figsize=(10, 9)):
    fig, ax = plt.subplots(figsize=figsize)
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=labels,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
        ax=ax,
    )
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def find_sample_frame() -> tuple[np.ndarray, str]:
    """Tries to grab a real hand image from raw_dataset/ for realistic MediaPipe timing."""
    candidate_dirs = [
        "raw_dataset/asl_alphabet_train/asl_alphabet_train/A",
        "raw_dataset/asl_alphabet_train/asl_alphabet_train/B",
    ]
    for d in candidate_dirs:
        if os.path.isdir(d):
            for fname in os.listdir(d):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    img = cv2.imread(os.path.join(d, fname))
                    if img is not None:
                        return cv2.resize(img, (320, 240)), f"{d}/{fname}"
    # Fallback synthetic frame if raw_dataset was deleted
    return np.zeros((240, 320, 3), dtype=np.uint8), "synthetic_blank_frame"


def evaluate_model(name: str, model_path: str, data_path: str, cm_path: str, figsize):
    if not (os.path.exists(model_path) and os.path.exists(data_path)):
        print(f"Skipping {name}: missing {model_path} or {data_path}")
        return None

    data = np.load(data_path)
    X, y, labels = data["X"], data["y"], data["labels"]
    model = load_model(model_path)

    expected_shape = model.input_shape[1:]
    if X.shape[1:] != expected_shape:
        raise ValueError(
            f"{name} shape mismatch: model expects {expected_shape}, dataset has {X.shape[1:]}. "
            "Re-run extraction/training so both match."
        )

    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )

    y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    acc = float(accuracy_score(y_val, y_pred))
    macro_f1 = float(f1_score(y_val, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_val, y_pred, average="weighted"))

    save_confusion_matrix(y_val, y_pred, labels, cm_path, f"{name} Confusion Matrix", figsize=figsize)

    sample = np.expand_dims(X_val[0], axis=0)
    model_lat = measure_latency(lambda: model(sample, training=False).numpy(), warmup=10, runs=200)

    return {
        "input_shape": list(expected_shape),
        "classes": int(len(labels)),
        "val_samples": int(len(y_val)),
        "val_accuracy_pct": round(acc * 100.0, 2),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "weighted_f1_pct": round(weighted_f1 * 100.0, 2),
        "model_only_latency": model_lat,
        "confusion_matrix": cm_path,
    }


def main():
    report = {}

    letter_res = evaluate_model(
        "Letters (MLP)",
        "model/sign_cnn.keras",
        "model/dataset.npz",
        "model/letter_confusion_matrix.png",
        figsize=(12, 10),
    )
    if letter_res:
        report["letters"] = letter_res

    phrase_res = evaluate_model(
        "Phrases (Conv1D+BiGRU)",
        "model/phrase_gru.keras",
        "model/phrases_dataset.npz",
        "model/phrase_confusion_matrix.png",
        figsize=(9, 8),
    )
    if phrase_res:
        report["phrases"] = phrase_res

    # End-to-end MediaPipe + feature extraction + inference timing
    if os.path.exists("model/hand_landmarker.task") and letter_res:
        letter_model = load_model("model/sign_cnn.keras")
        phrase_model = load_model("model/phrase_gru.keras") if phrase_res else None

        base_options = python.BaseOptions(model_asset_path="model/hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.6
        )
        detector = vision.HandLandmarker.create_from_options(options)

        frame_bgr, frame_src = find_sample_frame()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        def e2e_letter_step():
            res = detector.detect(mp_image)
            if res.hand_landmarks:
                feats = extract_features(res.hand_landmarks[0], mirror_x=False)
                letter_model(np.expand_dims(feats, 0), training=False).numpy()

        report["end_to_end_letter_pipeline"] = {
            "sample_source": frame_src,
            **measure_latency(e2e_letter_step, warmup=5, runs=60),
        }

        if phrase_model is not None:
            dummy_seq = np.zeros((1, 30, 126), dtype=np.float32)

            def e2e_phrase_step():
                res = detector.detect(mp_image)
                vec = extract_two_hand_frame(res)
                dummy_seq[0, -1] = vec
                phrase_model(dummy_seq, training=False).numpy()

            report["end_to_end_phrase_pipeline"] = {
                "sample_source": frame_src,
                **measure_latency(e2e_phrase_step, warmup=5, runs=60),
            }

    os.makedirs("model", exist_ok=True)
    with open("model/benchmark_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Benchmark Summary ===")
    print(json.dumps(report, indent=2))
    print("\nSaved report to model/benchmark_report.json")


if __name__ == "__main__":
    main()
