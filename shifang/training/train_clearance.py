"""Collect gripper-obstacle contact outcomes and fit a depth classifier on CPU."""

import os

from shifang.paths import DATASETS

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from math import cos, pi, sin
from pathlib import Path

import mujoco as mj
import numpy as np

from shifang.physics.clutter import PROPS, observe
from shifang.physics.probe_world import GRIPS, LIFT, Rig
from shifang.physics.sim import HIGH, LOW, OPEN, ik
from shifang.push.clearance import occupancy


def example(k):
    seed = 12800000 + k
    rng = np.random.default_rng(seed)
    rig = Rig(
        [160] * 3,
        [1.15] * 3,
        ["cup", "box"][k % 2],
        seed,
        0.1,
        rng.uniform(0.45, 1.35),
        8,
    )
    # Pack all unused bodies away from the gripper. Place one near the sample.
    i = int(rng.integers(8))
    q = rig.d.qpos[6:].reshape(-1, 7)
    q[:3] = [
        [0, 0, 0.025, 1, 0, 0, 0],
        [0.285, 0.1, 0.025, 1, 0, 0, 0],
        [-0.285, 0.1, 0.025, 1, 0, 0, 0],
    ]
    for j, (_, kind, (w, d, h), _) in enumerate(PROPS):
        q[3 + j] = [
            -0.30 + 0.19 * (j % 4),
            0.225 if j < 4 else -0.235,
            h / 2,
            1,
            0,
            0,
            0,
        ]
    _, kind, (w, d, h), _ = PROPS[i]
    for _ in range(100):
        angle = rng.uniform(-pi, pi)
        yaw = rng.uniform(-pi, pi)
        radius = rng.uniform(0.04, 0.14)
        x, y = radius * cos(angle), radius * sin(angle)
        q[3 + i] = [x, y, h / 2, cos(yaw / 2), 0, 0, sin(yaw / 2)]
        mj.mj_forward(rig.model, rig.d)
        if not any(
            set(rig.model.geom_bodyid[c.geom])
            == {rig.first_body, rig.first_body + 3 + i}
            for c in rig.d.contact
        ):
            break
    rig.d.qvel[:] = 0
    rig.pose = np.array([0.0, 0.0, HIGH, OPEN])
    rig.d.qpos[:6] = rig.d.ctrl[:] = ik(*rig.pose)
    mj.mj_step(rig.model, rig.d, nstep=80)
    seen, pts, labels = observe(rig)
    xy = seen[0][:2]
    feature = occupancy(xy, pts[labels != 0])
    fingers = {rig.model.body("left").id, rig.model.body("right").id}
    obstacle = rig.first_body + 3 + i
    hit = False
    for z, gap, n in [(LOW + LIFT, OPEN, 18), (LOW, OPEN, 10), (LOW, GRIPS[1], 12)]:
        for _ in rig.move(xy, z, gap, n):
            for c in rig.d.contact:
                pair = set(rig.model.geom_bodyid[c.geom])
                if obstacle in pair and pair & fingers:
                    hit = True
                    break
            if hit:
                break
        if hit:
            break
    return feature, hit, [seed, i, x, y, yaw]


def counts(y, p, t):
    pos = p >= t
    return dict(
        n=len(y),
        collisions=int(y.sum()),
        missed=int((~pos & y).sum()),
        false_alarm=int((pos & ~y).sum()),
        accuracy=float((pos == y).mean()),
    )


def fit(data, out):
    with np.load(data, allow_pickle=False) as f:
        x, y = f["x"], f["y"]
    n = len(x)
    cut = n * 3 // 4
    end = n * 7 // 8
    # Logistic regression with L2 and Adam. Model selection by validation loss.
    x = np.c_[x, np.ones(n)]
    w = np.zeros(x.shape[1])
    rng = np.random.default_rng(19)

    def scores(a):
        return 1 / (1 + np.exp(-np.clip(a, -40, 40)))

    best = np.inf
    m = v = step = 0
    history = []
    for epoch in range(100):
        for idx in np.array_split(rng.permutation(cut), max(1, cut // 64)):
            g = x[idx].T @ (scores(x[idx] @ w) - y[idx]) / len(idx)
            g[:-1] += 0.00025 * w[:-1]
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            step += 1
            w -= 0.04 * m / (1 - 0.9**step) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        a = x @ w
        loss = np.logaddexp(0, a) - y * a
        val = float(loss[cut:end].mean())
        history.append([epoch + 1, float(loss[:cut].mean()), val])
        if val < best:
            best = val
            chosen = w.copy()
            best_epoch = epoch + 1
    p = scores(x @ chosen)

    def cost(t):
        c = counts(y[cut:end], p[cut:end], t)
        return 5 * c["missed"] + c["false_alarm"]

    t = float(min(np.arange(0.05, 0.96, 0.025), key=cost))
    result = dict(
        train=cut,
        epoch=best_epoch,
        threshold=t,
        validation=counts(y[cut:end], p[cut:end], t),
        test=counts(y[end:], p[end:], t),
    )
    print(result, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "clearance.npz", w=chosen[:-1], b=chosen[-1], threshold=t)
    (out / "clearance.json").write_text(
        json.dumps(dict(**result, history=history), indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--collect", type=int, default=0)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument(
        "--data", type=Path, help="Input file or destination for --collect"
    )
    cli.add_argument("--out", type=Path, default=Path("data/trained"))
    args = cli.parse_args()
    if args.data is None:
        args.data = (
            Path("data/clearance.npz") if args.collect else DATASETS / "clearance.npz"
        )
    if args.collect:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = []
            for row in pool.map(example, range(args.collect), chunksize=8):
                rows.append(row)
                if len(rows) % 256 == 0:
                    print(len(rows), flush=True)
        x, y, meta = map(np.array, zip(*rows))
        args.data.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.data, x=x, y=y, meta=meta)
    fit(args.data, args.out)
