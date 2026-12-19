"""Predict gripper contact with bystanders from segmented depth points."""

from functools import lru_cache

import numpy as np

from shifang.paths import MODELS

WEIGHTS = MODELS / "clearance.npz"


def occupancy(xy, points):
    # Fold along the two symmetry axes of the parallel gripper.
    bins = (abs(points[:, :2] - xy) / 0.0075).astype(int)
    bins = bins[(bins[:, 0] < 13) & (bins[:, 1] < 9)]
    mask = np.zeros((13, 9), dtype=np.float32)
    mask[bins[:, 0], bins[:, 1]] = 1
    return mask.ravel()


@lru_cache(maxsize=1)
def weights():
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return f["w"], f["b"], float(f["threshold"])


def predict(xy, points):
    w, b, threshold = weights()
    prob = float(1 / (1 + np.exp(-np.clip(occupancy(xy, points) @ w + b, -40, 40))))
    return prob, prob >= threshold
