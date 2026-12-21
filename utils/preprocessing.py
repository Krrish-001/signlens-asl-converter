import numpy as np

# 10 key pairwise distances
DISTANCE_PAIRS = [
    (4, 8), (4, 12), (4, 16), (4, 20),
    (8, 12), (12, 16), (16, 20),
    (8, 0), (12, 0), (20, 0)
]

# 15 joint triplets (a, b, c) where b is the vertex joint
ANGLE_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20)
]

def extract_features(hand_landmarks, mirror_x: bool = False) -> np.ndarray:
    """88-dim feature vector for static letters (A-Z)."""
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
        dtype=np.float32
    )
    if mirror_x:
        coords[:, 0] = 1.0 - coords[:, 0]

    coords -= coords[0].copy()
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 1e-6:
        coords /= max_dist

    dists = np.array(
        [np.linalg.norm(coords[i] - coords[j]) for i, j in DISTANCE_PAIRS],
        dtype=np.float32
    )

    angles = []
    for a, b, c in ANGLE_TRIPLETS:
        v1 = coords[a] - coords[b]
        v2 = coords[c] - coords[b]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        angles.append(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))

    return np.concatenate([coords.flatten(), dists, np.array(angles, dtype=np.float32)])

def normalize_single_hand(coords: np.ndarray) -> np.ndarray:
    """Wrist-relative + scale-invariant normalization for a (21, 3) array."""
    if np.all(coords == 0) or np.isnan(coords).any():
        return np.zeros((21, 3), dtype=np.float32)
    coords = coords - coords[0].copy()
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 1e-6:
        coords = coords / max_dist
    return coords.astype(np.float32)

def extract_two_hand_frame(results) -> np.ndarray:
    """126-dim vector [left_hand (63), right_hand (63)] for dynamic phrases."""
    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)

    if results.hand_landmarks and results.handedness:
        for hand_lms, handedness in zip(results.hand_landmarks, results.handedness):
            label = handedness[0].category_name  # "Left" or "Right"
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32)
            norm = normalize_single_hand(coords)
            if label == "Left":
                left = norm
            else:
                right = norm

    return np.concatenate([left.flatten(), right.flatten()])
