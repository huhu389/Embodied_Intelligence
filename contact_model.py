"""NumPy deployment of the trained PyTorch networks. No simulator imports."""

from pathlib import Path
import numpy as np

BUNDLED = Path(__file__).with_name("models") / "contact.npz"


def decide_grip(scores, stable):
    choice = scores.argmax(-1)
    return np.where(
        (choice == 0) & (stable < 0.5), 1 + scores[..., 1:].argmax(-1), choice
    )


def encode(trace, action):
    # trace has 52 time-ordered [N, mm] pairs. Remove absolute simulation time.
    a = np.asarray(trace, dtype=np.float32)
    if a.shape[-2:] != (52, 2):
        raise ValueError("Expected 52 force/depth samples")
    z = a / np.array([5.0, 22.0], dtype=np.float32)
    windows = np.stack([z[..., i : i + 4, :].mean(-2) for i in range(0, 52, 4)], -2)
    tail = z[..., -10:, :]
    return np.concatenate(
        [
            windows.reshape(*a.shape[:-2], 26),
            tail.mean(-2),
            tail.std(-2),
            np.eye(4, dtype=np.float32)[action],
        ],
        axis=-1,
    )


class ContactNet:
    def __init__(self, path=BUNDLED):
        with np.load(path, allow_pickle=False) as f:
            self.params = {k: f[k] for k in f.files}

    def predict(self, trace, action):
        p = self.params
        x = (encode(trace, action) - p["mean"]) / p["std"]
        for k in range(3):
            x = x @ p[f"w{k}"] + p[f"b{k}"]
            if k < 2:
                x = np.maximum(x, 0)
        logits = x[..., :4]
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return (
            probs / probs.sum(-1, keepdims=True),
            1 / (1 + np.exp(-np.clip(x[..., 4], -40, 40))),
            np.clip((x[..., 5] + 1) * 240, 0, 480),
        )
