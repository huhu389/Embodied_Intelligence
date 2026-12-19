"""One-step action values, exported as plain arrays for NumPy inference."""

from functools import lru_cache

import numpy as np

from shifang.paths import DATASETS, MODELS

PUBLISHED = MODELS / "push.npz"
DATA = DATASETS / "push.npz"


@lru_cache(maxsize=4)
def load_model(path=PUBLISHED):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def forward(x, model):
    z = np.clip((np.asarray(x) - model["mean"]) / model["scale"], -4, 4)
    h = np.tanh(z @ model["w"] + model["b"])
    return z, h, h @ model["v"] + model["bias"]


def score(x, model):
    return forward(x, model)[2]
