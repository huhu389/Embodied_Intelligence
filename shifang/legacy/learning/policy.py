"""Phase-specific behavior cloning. Five bootstrapped tanh MLPs, trained with Adam."""

import numpy as np

from shifang.physics.sim import Arm, scene

CENTER = np.array([[-0.18, 0.0], [0.18, 0.0]])
SCALE = np.array([0.115, 0.18])


def fit(x, y, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(x), len(x), replace=True)
    x, y = x[ids], y[ids]
    params = [
        rng.normal(0, 0.55, (2, 24)),
        rng.normal(0, 0.2, 24),
        rng.normal(0, 0.16, (24, 2)),
        np.zeros(2),
    ]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    w, b, u, c = params
    for t in range(1, 251):
        h = np.tanh(x @ w + b)
        err = (h @ u + c - y) / len(x)
        dh = (err @ u.T) * (1 - h * h)
        grads = [x.T @ dh, dh.sum(0), h.T @ err, err.sum(0)]
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            p -= 0.018 * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
    return params


class Policy:
    def __init__(self, samples):
        self.models = []
        for phase in range(2):
            pairs = [(s["obs"], s["action"]) for s in samples if s["phase"] == phase]
            if not pairs:
                raise ValueError("请先完成一次抓取和放置示范")
            x, y = map(np.array, zip(*pairs))
            a, b = [(z - CENTER[phase]) / SCALE for z in (x, y)]
            self.models.append([fit(a, b, seed) for seed in range(5)])

    def predict(self, phase, obs):
        x = (np.asarray(obs) - CENTER[phase]) / SCALE
        votes = np.array(
            [np.tanh(x @ w + b) @ u + c for w, b, u, c in self.models[phase]]
        )
        points = votes * SCALE + CENTER[phase]
        aim = np.clip(points.mean(0), [-0.31, -0.21], [0.31, 0.21])
        spread = np.linalg.norm(points.std(0)) * 1000
        return aim.tolist(), round(float(spread), 2)


def threshold(mode, base, history):
    # Tighten after failures, relax after successes. Only use preceding episodes.
    if mode != "D" or not history:
        return base
    recent = history[-8:]
    rate = sum(r["success"] for r in recent) / len(recent)
    return round(base * (0.6 + 0.8 * rate), 2)


def scripted(seeds):
    # Separate convenience dataset. Never reported as human labels.
    return [
        dict(obs=xy, action=xy, phase=i, seed=k, source="script")
        for k in seeds
        for i, xy in enumerate(scene(k))
    ]


def evaluate(policy, seeds):
    rows = []
    for seed in seeds:
        a = Arm(*scene(seed))
        pick, uncertainty = policy.predict(0, a.block())
        a.execute(pick, False)
        lifted = a.lifted()
        if lifted:
            place, _ = policy.predict(1, a.goal)
            a.execute(place, True)
        rows.append(
            dict(
                seed=seed,
                lift=lifted,
                success=lifted and a.success(),
                pick_spread_mm=uncertainty,
            )
        )
    return rows
