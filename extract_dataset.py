import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from utils.preprocessing import extract_features

# Point to BOTH dataset folders (update the second path to match your unzipped folder)
DATASET_DIRS = [
    "raw_dataset/asl_alphabet_train/asl_alphabet_train",
    "raw_dataset_2/ASL_Alphabet_Dataset/asl_alphabet_train",
]

MAX_IMAGES_PER_CLASS_PER_DATASET = 500
SKIP_CLASSES = {"nothing"}

# Normalize inconsistent folder names across datasets
LABEL_ALIASES = {
    "delete": "del",
    "del": "del",
    "space": "space",
}

def normalize_label(folder_name: str) -> str:
    low = folder_name.strip().lower()
    if low in LABEL_ALIASES:
        return LABEL_ALIASES[low]
    return folder_name.strip().upper()

base_options = python.BaseOptions(model_asset_path="model/hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# Collect all valid class names across all datasets
all_classes = set()
for d_dir in DATASET_DIRS:
    if not os.path.exists(d_dir):
        print(f"Warning: '{d_dir}' not found, skipping.")
        continue
    for d in os.listdir(d_dir):
        if os.path.isdir(os.path.join(d_dir, d)):
            norm = normalize_label(d)
            if norm.lower() not in SKIP_CLASSES:
                all_classes.add(norm)

classes = sorted(all_classes)
class_to_idx = {c: i for i, c in enumerate(classes)}

X, y = [], []

for d_dir in DATASET_DIRS:
    if not os.path.exists(d_dir):
        continue
    print(f"\n--- Processing: {d_dir} ---")

    for folder in sorted(os.listdir(d_dir)):
        cls_path = os.path.join(d_dir, folder)
        if not os.path.isdir(cls_path):
            continue

        cls_name = normalize_label(folder)
        if cls_name not in class_to_idx:
            continue

        idx = class_to_idx[cls_name]
        files = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ][:MAX_IMAGES_PER_CLASS_PER_DATASET]

        detected = 0
        for fname in files:
            img = cv2.imread(os.path.join(cls_path, fname))
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = detector.detect(mp_image)

            if results.hand_landmarks:
                hand_lms = results.hand_landmarks[0]
                # Original + mirrored for left/right hand invariance
                X.append(extract_features(hand_lms, mirror_x=False))
                y.append(idx)
                X.append(extract_features(hand_lms, mirror_x=True))
                y.append(idx)
                detected += 1

        print(f"  {cls_name}: {detected}/{len(files)} hands detected ({detected * 2} samples)")

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

os.makedirs("model", exist_ok=True)
np.savez_compressed("model/dataset.npz", X=X, y=y, labels=np.array(classes))
print(f"\nDone! Merged {len(X)} samples (shape {X.shape}) across {len(classes)} classes.")
