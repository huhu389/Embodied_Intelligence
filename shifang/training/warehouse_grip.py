"""Counterfactual MuJoCo rollouts for five carry actions, split by scene."""

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from shifang.duty.gear_world import GearWorld, STATIONS, TYPES, solids
from shifang.duty.grip import ACTIONS, FILE, vector
from shifang.paths import DATASETS

DATA = DATASETS / "gear-grip.npz"


def sample(seed):
    rng = np.random.default_rng(seed)
    f = "ABCD"[seed % 4]
    _, _, _, width, d, h, mass = TYPES[f]
    arm = int(f in "CD")
    phi = rng.uniform(-np.pi, np.pi)
    radius = rng.uniform(208, 307)
    x = (arm * 2 - 1) * 480 + radius * np.cos(phi)
    y = radius * np.sin(phi)
    o = dict(
        family=f,
        w=width,
        d=d,
        h=h,
        mass=mass * rng.uniform(0.83, 1.24),
        shape="cylinder" if f == "B" else "box",
        mu=rng.uniform(0.115, 0.55) if seed % 7 else rng.uniform(0.55, 1.18),
        x=x,
        y=y,
        yaw=rng.uniform(-90, 90),
        solids=solids(f),
    )
    zone = f if rng.random() < 0.5 else f + "2"
    goal = (*STATIONS[zone][:2], 110)
    init = GearWorld([o], STATIONS)
    if rng.random() < 0.34:
        goal = (90 * (2 * arm - 1), -435, 0)
    impulse = rng.uniform(-0.18, 0.18, 2) if seed % 3 else np.zeros(2)
    rows = []
    for j in range(len(ACTIONS)):
        w = copy.copy(init)
        w.d = copy.copy(init.d)
        w.pose = init.pose.copy()
        w.yaw = init.yaw.copy()
        w.training_action = j
        w.motion = "learned"
        bumped = False
        try:
            for _ in w.carry(0, goal, arm):
                if w.phase == "垂直提取" and w.pose[arm, 2] > 0.118 and not bumped:
                    w.d.qvel[12:14] += impulse
                    bumped = True
            ok = (
                w.within(0, zone, 1)
                if goal[2]
                else np.linalg.norm(w.objects[0, :2] * 1000 - goal[:2]) < 17
            )
        except ValueError:
            ok = False
        err = np.linalg.norm(w.objects[0, :2] * 1000 - goal[:2])
        rows.append([int(ok), w.d.time - init.d.time, err])
    return vector(init, 0, goal, arm), rows


def fit(dataset=DATA, output=FILE, actions=ACTIONS):
    with np.load(dataset) as data:
        x, y = data["x"], data["y"]
    a, b = (len(x) * k // 10 // 4 * 4 for k in (7, 8))
    mean = x[:a].mean(0)
    scale = x[:a].std(0).clip(0.001)
    z = np.clip((x - mean) / scale, -4, 4) if output != FILE else (x - mean) / scale
    reward = y[:, :, 0] * (1 - 0.021 * y[:, :, 1] - 0.002 * np.minimum(20, y[:, :, 2]))
    rng = np.random.default_rng(367)
    # Random hidden features, multi-output ridge, regularization by validation loss.
    w = rng.normal(0, 0.27, (x.shape[1], 96))
    offset = rng.normal(0, 0.7, 96)
    hidden = np.tanh(z @ w + offset)
    bias = reward[:a].mean(0)
    best = np.inf
    for alpha in (0.2, 1, 5, 20, 80, 320):
        h = hidden[:a]
        v = np.linalg.solve(
            h.T @ h + alpha * np.eye(h.shape[1]), h.T @ (reward[:a] - bias)
        )
        pred = hidden @ v + bias
        loss = ((pred[a:b] - reward[a:b]) ** 2).mean()
        if loss < best:
            best = loss
            weights = v
            reg = alpha
    chosen = (hidden[b:] @ weights + bias).argmax(1)
    fixed = int(reward[:a].mean(0).argmax())
    rows = [y[b:, 0], y[b:, fixed], y[b:][np.arange(len(chosen)), chosen]]
    common = np.all([r[:, 0] for r in rows], axis=0)
    results = {
        k: dict(ok=int(r[:, 0].sum()), seconds=round(float(r[common, 1].mean()), 3))
        for k, r in zip(("rule_route", "rule_tuned", "learned"), rows)
    }
    report = dict(
        groups=[a, b - a, len(chosen)],
        regularization=reg,
        best_fixed=fixed,
        common=int(common.sum()),
        test=results,
        choices=np.bincount(chosen, minlength=len(actions)).tolist(),
    )
    print(report)
    report.update(
        {
            k: p.tolist()
            for k, p in dict(
                mean=mean, scale=scale, b=offset, bias=bias, w=w, v=weights
            ).items()
        }
    )
    output.write_text(json.dumps(report), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=int, default=640)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    if not args.fit_only:
        seeds = np.arange(191000, 191000 + args.scenes)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for i, row in enumerate(pool.map(sample, map(int, seeds), chunksize=2)):
                if i % 40 == 0:
                    print(i, flush=True)
                rows.append(row)
        x, y = zip(*rows)
        np.savez_compressed(DATA, seeds=seeds, x=x, y=y)
    fit()
