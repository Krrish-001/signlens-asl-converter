# SignLens — Real-Time Sign Language to Text Converter

A dual-mode ASL translation web app built with **MediaPipe Hand Landmarker (Tasks API)**, **TensorFlow/Keras**, **FastAPI WebSockets**, and a zero-dependency web UI with live skeleton overlays, Top-3 probability bars, and Web Speech Text-to-Speech.

| Fingerspelling (A–Z) | Daily Phrases |
| :---: | :---: |
| ![Fingerspelling Demo](assets/demo_letters.gif) | ![Daily Phrases Demo](assets/demo_phrases.gif) |

## Architecture

```text
Browser Webcam (320px, 10 FPS, unflipped frame)
        │  WebSocket (/ws?mode=letters | phrases)
        ▼
FastAPI Server ──► MediaPipe Hand Landmarker (21 3D keypoints, up to 2 hands)
        │
        ├─► Letters Mode:  88-dim features ──► MLP (28 classes: A–Z, del, space)
        └─► Phrases Mode:  30×126 sequence ──► Conv1D + BiGRU (11 daily phrases)
        │
        ▼
Confidence Threshold + Consecutive-Frame Smoothing + Cooldown Timer
        │
        ▼
SignLens UI (Skeleton overlay, Top-3 bars, Hold meter, Transcript + Web Speech TTS)
```

### Key Engineering Decisions
* **Landmarks over raw pixels:** Converts camera frames into wrist-relative, scale-invariant coordinates to drop lighting/background sensitivity and keep CPU-only inference fast.
* **88-feature static vector (`utils/preprocessing.py`):** 63 normalized `(x, y, z)` coordinates + 10 pairwise fingertip/wrist distances + 15 finger-joint cosine angles, augmented with horizontal mirroring for left/right hand invariance.
* **Zero training-serving skew:** Both training and inference share `utils/preprocessing.py`. Webcam mirroring is applied in CSS only (`scaleX(-1)`) so frames sent over WebSocket always stay unflipped.
* **Temporal stability:** Confidence gating, streak consensus, and post-lock cooldowns prevent flickering and duplicate outputs.

## Model Performance (CPU)

| Mode | Architecture | Classes | Val Samples | Val Accuracy | Macro F1 | Model Latency (mean) | End-to-End Pipeline (mean / FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fingerspelling** | Deep MLP (88 features) | 28 | 6071 | 99.14% | 99.01% | 1.81 ms | 11.24 ms / 89.0 FPS |
| **Daily Phrases** | Conv1D + BiGRU (30×126) | 11 | 628 | 87.1% | 87.04% | 54.62 ms | 67.21 ms / 14.9 FPS |

* **Supported Phrases (11):** `drink, food, happy, hello, home, no, please, thankyou, wait, water, yes`
* **Confusion Matrices:**

| Letters Confusion Matrix | Phrases Confusion Matrix |
| :---: | :---: |
| ![Letters Confusion Matrix](model/letter_confusion_matrix.png) | ![Phrases Confusion Matrix](model/phrase_confusion_matrix.png) |

## Quick Start

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p model
curl -L -o model/hand_landmarker.task \
  [https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)

python -m uvicorn server:app --reload
```

Open **`http://127.0.0.1:8000`** (health check: **`http://127.0.0.1:8000/health`**).

To regenerate evaluation metrics and confusion matrices:
```bash
python benchmark.py
```

## Datasets & Attribution
Raw datasets are excluded from this repository. Credits to the original authors:
* **Fingerspelling (A–Z):** [ASL Alphabet Dataset (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
* **Daily Phrases:** [Google – Isolated Sign Language Recognition / GISLR (Kaggle)](https://www.kaggle.com/competitions/asl-signs)
