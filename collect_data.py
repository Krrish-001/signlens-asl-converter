import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils.preprocessing import extract_normalized_landmarks

ACTIONS = ["A", "B", "C", "L", "V", "HELLO", "THANKS"]
SAMPLES_PER_ACTION = 200
DATA_DIR = "data"

base_options = python.BaseOptions(model_asset_path="model/hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

for action in ACTIONS:
    action_dir = os.path.join(DATA_DIR, action)
    os.makedirs(action_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        cv2.putText(
            frame, f"Prepare sign '{action}' - Press 'S' to record",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2
        )
        cv2.imshow("Collect Data", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            break
        elif key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            exit()

    count = 0
    while count < SAMPLES_PER_ACTION:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)

        if results.hand_landmarks:
            hand_lms = results.hand_landmarks[0]

            # Draw landmarks on screen
            h, w, _ = frame.shape
            for lm in hand_lms:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

            landmarks = extract_normalized_landmarks(hand_lms)
            np.save(os.path.join(action_dir, f"{count}.npy"), landmarks)
            count += 1

        cv2.putText(
            frame, f"Recording '{action}': {count}/{SAMPLES_PER_ACTION}",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2
        )
        cv2.imshow("Collect Data", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print("Data collection complete.")
