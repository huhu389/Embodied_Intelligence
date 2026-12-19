"""Object-relative movement primitives fitted to dual XYZ, aperture and yaw."""

import json

import numpy as np

from shifang.paths import DATASETS


def basis(n, k):
    # Normalized Gaussian time bases preserve constant commands.
    phase = np.linspace(0, k - 1, n)
    phi = np.exp(-0.5 * ((phase[:, None] - np.arange(k)) / 0.72) ** 2)
    return phi / phi.sum(1, keepdims=True)


def compact(samples):
    """Retain synchronized pauses, but cap uninformative mouse idle periods."""
    actions = np.array([s["command"] for s in samples])
    if actions.shape[-1] == 4:
        actions = np.pad(actions, ((0, 0), (0, 0), (0, 1)))
    change = (
        np.flatnonzero(np.any(abs(np.diff(actions, axis=0)) > 1e-6, axis=(1, 2))) + 1
    )
    if len(change) < 2:
        raise ValueError("示范运动不足")
    indices = [
        np.arange(i, min(i + 6, j))
        for i, j in zip(np.r_[0, change], np.r_[change, len(actions)])
    ]
    return actions[np.concatenate(indices)]


def fit(records):
    # Regress a vector of temporal coefficients per demonstration. Kernel
    # regression over observed layouts predicts coefficients for a new scene.
    paths = [compact(r["samples"]) for r in records]
    k = min(160, max(12, int(np.median([len(p) for p in paths]) / 2)))
    weights = []
    contexts = []
    errors = []
    for r, path in zip(records, paths):
        context = np.asarray(r["anchors"])
        contexts.append(context)
        path[:, :, :2] -= context
        phi = basis(len(path), k)
        target = path.reshape(len(path), 10)
        w = np.linalg.solve(phi.T @ phi + np.eye(k) * 1e-4, phi.T @ target)
        weights.append(w)
        errors.append(np.mean((phi @ w - target).reshape(-1, 5)[:, :4] ** 2))
    return dict(
        w=np.array(weights),
        context=np.array(contexts),
        duration=np.array(list(map(len, paths))),
    ), float(np.sqrt(np.mean(errors)) * 1000)


def predict(model, anchors):
    delta = model["context"] - anchors
    logits = -np.sum(delta**2, axis=(1, 2)) / (2 * 0.028**2)
    alpha = np.exp(logits - logits.max())
    alpha /= alpha.sum()
    coeff = np.einsum("i,ijk->jk", alpha, model["w"])
    n = round(float(alpha @ model["duration"]))
    target = (basis(n, len(coeff)) @ coeff).reshape(n, 2, -1)
    if target.shape[-1] == 4:
        target = np.pad(target, ((0, 0), (0, 0), (0, 1)))
    target[:, :, :2] += anchors
    # Project infeasible overlaps onto the shared wrist separation boundary.
    overlap = np.maximum(0, 0.141 - (target[:, 1, 0] - target[:, 0, 0]))
    target[:, :, 0] += overlap[:, None] * np.array([-0.5, 0.5])
    return target


def example_model():
    # The published, explicitly identified browser test is never a user label.
    data = json.loads((DATASETS / "dual-smoke.json").read_text())
    return fit(
        [
            dict(
                anchors=[[-0.18, -0.015], [0.18, -0.015]],
                samples=[dict(command=c) for c in data["commands"]],
            )
        ]
    )[0]
