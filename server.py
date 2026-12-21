import base64
import logging
import os
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tensorflow.keras.models import load_model

from utils.preprocessing import extract_features, extract_two_hand_frame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Sign Language to Text API")

# Config
LETTER_CONFIDENCE = 0.85
LETTER_BUFFER_SIZE = 6
LETTER_COOLDOWN_SEC = 1.2

PHRASE_CONFIDENCE = 0.80
PHRASE_SEQ_LEN = 30
PHRASE_STEP = 5
PHRASE_COOLDOWN_SEC = 1.5

# Load models safely
letter_model = letter_labels = None
phrase_model = phrase_labels = None
detector = None
load_error = None

try:
    letter_model = load_model("model/sign_cnn.keras")
    letter_labels = np.load("model/labels.npy")
    phrase_model = load_model("model/phrase_gru.keras")
    phrase_labels = np.load("model/phrase_labels.npy")

    base_options = python.BaseOptions(model_asset_path="model/hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6
    )
    detector = vision.HandLandmarker.create_from_options(options)
    logger.info(
        "Models loaded (%d letter classes, %d phrase classes).",
        len(letter_labels),
        len(phrase_labels),
    )
except Exception as exc:
    load_error = str(exc)
    logger.exception("Failed to load models on startup.")


def models_ready() -> bool:
    return all(x is not None for x in (letter_model, letter_labels, phrase_model, phrase_labels, detector))


def get_top_k(probs: np.ndarray, labels_arr: np.ndarray, k: int = 3) -> list:
    idxs = np.argsort(probs)[::-1][:k]
    return [
        {"label": str(labels_arr[i]), "confidence": round(float(probs[i]) * 100, 1)}
        for i in idxs
    ]


def serialize_hands(results) -> list:
    if not results.hand_landmarks:
        return []
    return [
        [[round(lm.x, 4), round(lm.y, 4)] for lm in hand_lms]
        for hand_lms in results.hand_landmarks
    ]


@app.get("/health")
def health_check():
    ready = models_ready()
    payload = {
        "status": "ok" if ready else "degraded",
        "models_loaded": ready,
        "letter_classes": int(len(letter_labels)) if letter_labels is not None else 0,
        "phrase_classes": int(len(phrase_labels)) if phrase_labels is not None else 0,
        "mediapipe_task_present": os.path.exists("model/hand_landmarker.task"),
        "error": load_error,
    }
    return JSONResponse(content=payload, status_code=200 if ready else 503)


@app.get("/api/meta")
def get_meta():
    return {
        "letter_labels": [str(x) for x in letter_labels] if letter_labels is not None else [],
        "phrase_labels": [str(x) for x in phrase_labels] if phrase_labels is not None else [],
    }


@app.get("/api/confusion-matrix/{kind}")
def get_confusion_matrix(kind: str):
    paths = {
        "letters": "model/letter_confusion_matrix.png",
        "phrases": "model/phrase_confusion_matrix.png",
    }
    path = paths.get(kind)
    if not path or not os.path.exists(path):
        return JSONResponse({"error": "Confusion matrix not found"}, status_code=404)
    return FileResponse(path, media_type="image/png")


@app.get("/")
def serve_frontend():
    return FileResponse("index.html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, mode: str = Query("letters")):
    if mode not in ("letters", "phrases"):
        mode = "letters"

    await websocket.accept()
    if not models_ready():
        await websocket.send_json({
            "live": "Server models not ready",
            "confidence": 0,
            "confirmed": "",
            "cooldown": 0,
            "progress": 0.0,
            "top_k": [],
            "hands": [],
            "error": load_error or "Missing model artifacts",
        })
        await websocket.close(code=1011)
        return

    letter_buffer = deque(maxlen=LETTER_BUFFER_SIZE)
    phrase_seq = deque(maxlen=PHRASE_SEQ_LEN)
    last_phrase_top_k = []
    frame_counter = 0
    cooldown_until = 0.0

    try:
        while True:
            data = await websocket.receive_text()

            try:
                encoded = data.split(",", 1)[1] if "," in data else data
                img_bytes = base64.b64decode(encoded)
                frame = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = detector.detect(mp_image)
                hands_payload = serialize_hands(results)
            except Exception as exc:
                logger.warning("Frame decode/detection error: %s", exc)
                await websocket.send_json({
                    "live": "Frame error",
                    "confidence": 0,
                    "confirmed": "",
                    "cooldown": 0,
                    "progress": 0.0,
                    "top_k": [],
                    "hands": [],
                })
                continue

            now = time.monotonic()
            if now < cooldown_until:
                remaining = round(cooldown_until - now, 1)
                await websocket.send_json({
                    "live": f"Hold cleared ({remaining}s)",
                    "confidence": 0,
                    "confirmed": "",
                    "cooldown": remaining,
                    "progress": 0.0,
                    "top_k": [],
                    "hands": hands_payload,
                })
                continue

            try:
                # --- MODE 1: STATIC LETTERS (A-Z) ---
                if mode == "letters":
                    if results.hand_landmarks:
                        feats = extract_features(results.hand_landmarks[0], mirror_x=False)
                        probs = letter_model(np.expand_dims(feats, 0), training=False).numpy()[0]
                        idx, conf = int(np.argmax(probs)), float(np.max(probs))
                        lbl = str(letter_labels[idx])
                        top_k = get_top_k(probs, letter_labels, 3)

                        if conf >= LETTER_CONFIDENCE:
                            letter_buffer.append(lbl)
                            # Count consecutive matching predictions from the end
                            streak = 0
                            for item in reversed(letter_buffer):
                                if item == lbl:
                                    streak += 1
                                else:
                                    break
                            confirmed = streak >= LETTER_BUFFER_SIZE
                            progress = round(min(streak, LETTER_BUFFER_SIZE) / LETTER_BUFFER_SIZE, 2)

                            await websocket.send_json({
                                "live": lbl,
                                "confidence": round(conf * 100, 1),
                                "confirmed": lbl if confirmed else "",
                                "cooldown": 0,
                                "progress": progress,
                                "top_k": top_k,
                                "hands": hands_payload,
                            })
                            if confirmed:
                                letter_buffer.clear()
                                cooldown_until = now + LETTER_COOLDOWN_SEC
                        else:
                            await websocket.send_json({
                                "live": "...",
                                "confidence": round(conf * 100, 1),
                                "confirmed": "",
                                "cooldown": 0,
                                "progress": 0.0,
                                "top_k": top_k,
                                "hands": hands_payload,
                            })
                    else:
                        letter_buffer.clear()
                        await websocket.send_json({
                            "live": "No hand detected",
                            "confidence": 0,
                            "confirmed": "",
                            "cooldown": 0,
                            "progress": 0.0,
                            "top_k": [],
                            "hands": [],
                        })

                # --- MODE 2: DYNAMIC DAILY PHRASES (30-FRAME SEQUENCE) ---
                else:
                    if results.hand_landmarks:
                        phrase_seq.append(extract_two_hand_frame(results))
                        frame_counter += 1

                        if len(phrase_seq) == PHRASE_SEQ_LEN and frame_counter % PHRASE_STEP == 0:
                            inp = np.expand_dims(np.array(phrase_seq, dtype=np.float32), axis=0)
                            probs = phrase_model(inp, training=False).numpy()[0]
                            idx, conf = int(np.argmax(probs)), float(np.max(probs))
                            lbl = str(phrase_labels[idx])
                            last_phrase_top_k = get_top_k(probs, phrase_labels, 3)

                            confirmed = lbl if conf >= PHRASE_CONFIDENCE else ""
                            await websocket.send_json({
                                "live": lbl,
                                "confidence": round(conf * 100, 1),
                                "confirmed": confirmed,
                                "cooldown": 0,
                                "progress": 1.0,
                                "top_k": last_phrase_top_k,
                                "hands": hands_payload,
                            })
                            if confirmed:
                                phrase_seq.clear()
                                last_phrase_top_k = []
                                frame_counter = 0
                                cooldown_until = now + PHRASE_COOLDOWN_SEC
                        else:
                            await websocket.send_json({
                                "live": f"Recording motion ({len(phrase_seq)}/{PHRASE_SEQ_LEN})...",
                                "confidence": 0,
                                "confirmed": "",
                                "cooldown": 0,
                                "progress": round(len(phrase_seq) / PHRASE_SEQ_LEN, 2),
                                "top_k": last_phrase_top_k,
                                "hands": hands_payload,
                            })
                    else:
                        phrase_seq.clear()
                        last_phrase_top_k = []
                        frame_counter = 0
                        await websocket.send_json({
                            "live": "No hand detected",
                            "confidence": 0,
                            "confirmed": "",
                            "cooldown": 0,
                            "progress": 0.0,
                            "top_k": [],
                            "hands": [],
                        })
            except Exception as exc:
                logger.exception("Inference error in mode=%s: %s", mode, exc)
                await websocket.send_json({
                    "live": "Inference error",
                    "confidence": 0,
                    "confirmed": "",
                    "cooldown": 0,
                    "progress": 0.0,
                    "top_k": [],
                    "hands": hands_payload,
                })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected (mode=%s).", mode)
