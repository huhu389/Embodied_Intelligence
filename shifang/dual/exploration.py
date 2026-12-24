"""Dual-arm inference. The controller only sees calibrated force/depth histories."""

from functools import lru_cache

import numpy as np

from shifang.paths import MODELS

WEIGHTS = MODELS / "dual-explore.npz"
BUDGET = 6  # individual measurements, including simultaneous measurements
BINS = np.array([-3, -2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3])
ACTIONS = ("交付", "停止", "探索新样本", "复核首选", "复核次选")
MODES = ("explore", "window", "tuned", "adaptive")
STRESS_MODES = ("explore", "tuned", "vote", "adaptive")


@lru_cache(maxsize=1)
def published():
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        return dict(archive)


def physical(x, start, end):
    return x[..., start:end, 0].mean(-1) * (1000 / 9.81) - 90


def features(x):
    f, h = x[..., 0], x[..., 1]
    # During gross slip the load can already be back on the table in the
    # dwell. Limit the influence of the subsequent force collapse.
    tail = np.maximum(f[..., 41:49].mean(-1), f[..., 40] - 0.12)
    base = tail * (1000 / 9.81) - 90
    force = [
        (f[..., a:b].mean(-1) - tail)
        for a, b in [
            (25, 29),
            (29, 35),
            (35, 39),
            (39, 41),
            (41, 45),
            (45, 49),
            (49, 52),
        ]
    ]
    height = [h[..., i] for i in (28, 34, 39, 43, 47, 51)]
    return base, np.stack(
        [
            base,
            f[..., :16].mean(-1),
            *force,
            *height,
            h[..., 51] - h[..., 39],
            f[..., 41:49].std(-1),
        ],
        axis=-1,
    )


def estimate(x, p):
    base, z = features(x)
    z = np.clip((z - p["mean"]) / p["std"], -8, 8)
    for i in range(3):
        z = z @ p[f"w{i}"] + p[f"b{i}"]
        if i < 2:
            z = np.maximum(0, z)
    mu = base + z[..., 0]
    sd = np.exp(np.clip(z[..., 1], -1.5, 4.5)) * p["scale"]
    return mu.clip(0, 480), sd


def measure(trace, mode):
    p = published()
    x = np.asarray(trace, dtype=float)[:, 1:]
    if x.shape != (52, 2) or not np.isfinite(x).all():
        raise RuntimeError("试提传感器记录不完整")
    if mode in ("explore", "adaptive"):
        mu, sd = estimate(x, p)
    else:
        a, b = (39, 46) if mode == "window" else p["window"]
        mu = physical(x, a, b).clip(0, 480)
        sd = p[("tuned" if mode == "vote" else mode) + "_sd"]
    return float(mu), float(sd)


def state_index(margin, more_uncertain):
    return np.searchsorted(BINS, margin) * 2 + np.asarray(more_uncertain, dtype=int)


def evidence(best, second, s1, s2, maximum, target):
    if maximum:
        return (best - second) / np.hypot(s1, s2)
    return (best - target) / s1


def decide(memory, safe, maximum, target, mode, remaining):
    """First collect a bimanual pair. Learned Q controls stopping and follow-ups."""
    seen = sorted((i for i in safe if memory[i].fresh), key=lambda i: -memory[i].mean)
    unseen = [i for i in safe if not memory[i].fresh]
    if len(seen) < 2 and unseen and remaining:
        return 2, unseen[0], None
    if not seen or (
        maximum and (len(seen) + len(unseen) < 3 or (unseen and not remaining))
    ):
        return 1, None, None
    best = seen[0]
    second = seen[1] if len(seen) > 1 else best
    a, b = memory[best], memory[second]
    z = evidence(a.mean, b.mean, a.sd, b.sd, maximum, target)
    candidates = [best, None, unseen[0] if unseen else None, best, second]
    # A displacement can invalidate a measurement late in an episode.
    if unseen and remaining != BUDGET - 2 and mode == "explore":
        if remaining:
            return 2, unseen[0], None
        if maximum:
            return 1, None, None
    if mode == "explore":
        idx = state_index(z, a.sd >= b.sd)
        # If one station is occluded, map two measured stations to the
        # closest trained fully-observed decision horizon.
        horizon = remaining if unseen else min(remaining, BUDGET - 3)
        q = published()["q"][
            int(maximum), int(bool(unseen) and remaining > 0), horizon, idx
        ].copy()
        if maximum and unseen:
            q[[0, 1, 3, 4]] = -np.inf
        if not unseen:
            q[2] = -np.inf
        if not remaining:
            q[2:] = -np.inf
        if len(seen) < 2:
            q[4] = -np.inf
        if not np.isfinite(q).any():
            return 1, None, None
        action = int(q.argmax())
        return (
            action,
            candidates[action],
            [round(float(v), 4) if np.isfinite(v) else None for v in q],
        )
    # Strong rules also use remaining probes to resolve borderline measurements.
    if unseen and (maximum or z < 1.96):
        action = 2 if remaining else 1
    elif z >= 1.96 or (not remaining and (maximum or (mode == "vote" and z >= 0))):
        action = 0
    elif not remaining or z < -1.96:
        action = 1
    else:
        action = 4 if maximum and b.sd > a.sd else 3
    return action, candidates[action], None
