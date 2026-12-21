# SignLens — Real-Time Sign Language to Text Converter

A dual-mode ASL translation web app built with **MediaPipe Hand Landmarker (Tasks API)**, **TensorFlow/Keras**, **FastAPI WebSockets**, and a zero-dependency studio UI with live skeleton overlays, Top-3 probability bars, and Web Speech Text-to-Speech.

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
* **Landmarks over raw pixels:** Converts camera frames into wrist-relative, scale-invariant 3D coordinates to reduce sensitivity to lighting, skin tone, and backgrounds while keeping CPU-only inference fast.
* **88-feature static vector (`utils/preprocessing.py`):** 63 normalized `(x, y, z)` coordinates + 10 pairwise fingertip/wrist distances + 15 finger-joint cosine angles, augmented with horizontal mirroring for left/right hand invariance.
* **Zero training-serving skew:** Training and live inference share `utils/preprocessing.py`. Webcam mirroring is CSS-only (`scaleX(-1)`) so frames sent over WebSocket always match training orientation.
* **Temporal stability:** Confidence gating, consecutive-frame streak consensus, and post-lock cooldowns (`1.2s` letters / `1.5s` phrases) prevent flickering and duplicate outputs.

## Model Performance (CPU)

| Mode | Architecture | Classes | Val Samples | Val Accuracy | Macro F1 | Model Latency (mean / p95) | End-to-End Pipeline (mean / FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fingerspelling** | Deep MLP (88 features) | 28 | 6,071 | 99.14% | 99.01% | 1.81 ms / 1.83 ms | 11.24 ms / 89.0 FPS |
| **Daily Phrases** | Conv1D + BiGRU (30×126) | 11 | 628 | 87.10% | 87.04% | 54.62 ms / 58.27 ms | 67.21 ms / 14.9 FPS |

*Note: In live phrase mode, the Conv1D + BiGRU runs once every 5 frames (`2 Hz` at 10 FPS stream), keeping sustained CPU load low.*

* **Supported Phrases (11):** `drink, food, happy, hello, home, no, please, thankyou, wait, water, yes`

| Letters Confusion Matrix | Phrases Confusion Matrix |
| :---: | :---: |
| ![Letters Confusion Matrix](model/letter_confusion_matrix.png) | ![Phrases Confusion Matrix](model/phrase_confusion_matrix.png) |

## Quick Start

Pre-trained models and `model/hand_landmarker.task` are included, so you can run locally right after cloning:

```bash
git clone [https://github.com/Krrish-001/signlens-asl-converter.git](https://github.com/Krrish-001/signlens-asl-converter.git)
cd signlens-asl-converter

python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

python -m uvicorn server:app --reload
```

Open **`http://127.0.0.1:8000`** (health check: **`http://127.0.0.1:8000/health`**).

*(Optional — only needed if `model/hand_landmarker.task` is missing):*
```bash
mkdir -p model
curl -L -o model/hand_landmarker.task \
  [https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
```

To re-run CPU benchmarks and regenerate confusion matrices (requires the extracted `.npz` datasets):
```bash
python benchmark.py
```

## Project Structure

```text
├── server.py                # FastAPI + WebSocket dual-mode inference server & /health API
├── index.html               # SignLens studio frontend (skeleton overlay, Top-3 bars, TTS)
├── utils/preprocessing.py   # Shared 88-dim letter & 126-dim two-hand feature extractors
├── extract_dataset.py       # MediaPipe landmark extraction for static ASL alphabet
├── collect_data.py          # Custom webcam data collection utility
├── train_model.py           # Letters MLP training script
├── train_phrases.py         # Phrases Conv1D + BiGRU training script
├── benchmark.py             # Accuracy, Macro F1, latency & confusion matrix generator
├── model/                   # Saved Keras models, label maps, MediaPipe task & metrics
└── assets/                  # Demo GIFs
```

## Known Limitations & Roadmap
* **Phrase trajectory overlap:** Wrist-relative per-frame normalization removes global hand trajectory relative to the body, causing most phrase confusions among `happy`, `please`, and `thankyou` plus `home → food`. Adding frame-to-frame velocity deltas and relative wrist displacement is next.
* **Signer-disjoint evaluation:** Current validation splits are stratified across clips; upgrading to `GroupShuffleSplit` by `participant_id` on GISLR will better measure unseen-signer generalization.
* **Client-side deployment:** Converting both models to ONNX / TensorFlow.js for zero-latency browser-only execution.

## Datasets & Attribution
Raw datasets are excluded from this repository. Credits to the original authors:
* **Fingerspelling (A–Z):** [ASL Alphabet Dataset (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
* **Daily Phrases:** [Google – Isolated Sign Language Recognition / GISLR (Kaggle)](https://www.kaggle.com/competitions/asl-signs)
