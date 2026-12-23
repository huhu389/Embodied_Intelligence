"""Estimate payload from the entire strong retry, including partial lifts."""

import numpy as np

from shifang.paths import MODELS

SLIP = MODELS / "slip.npz"


def features(trace):
    """Use only force and depth during lift and dwell, never simulator state."""
    x = np.asarray(trace, dtype="f4")
    if x.shape[-2:] != (52, 2):
        raise ValueError("Expected 52 force/depth samples")
    windows = x[..., 22:, :].reshape(*x.shape[:-2], 10, 3, 2).mean(-2)
    return np.concatenate(
        (
            windows.reshape(*x.shape[:-2], 20),
            windows.max(-2),
            windows[..., -2:, :].mean(-2),
        ),
        axis=-1,
    )


class SlipNet:
    def __init__(self, weights=SLIP):
        with np.load(weights, allow_pickle=False) as archive:
            self.params = dict(archive)

    def predict(self, trace):
        p = self.params
        x = (features(trace) - p["mean"]) / p["std"]
        for layer in range(3):
            x = x @ p[f"w{layer}"] + p[f"b{layer}"]
            if layer < 2:
                x = np.maximum(x, 0)
        return np.clip(240 * (1 + x[..., 0]), 0, 480)
