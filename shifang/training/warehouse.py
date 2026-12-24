"""Collect MuJoCo labels by scene, fit a warehouse-specific push value function."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import math
import time
import numpy as np
import mujoco as mj

from shifang.duty.gear_world import GearWorld, STATIONS, TYPES, solids
from shifang.duty.separate import cloud, gap, options, preview
from shifang.duty.push_policy import features, rule
from shifang.push.model import PUBLISHED
from shifang.paths import DATASETS

DATA = DATASETS / "gear-push.npz"


def scene(seed):
    rng = np.random.default_rng(seed)
    base = np.array([rng.uniform(-0.21, 0.21), rng.uniform(-0.19, 0.19)])
    direction = rng.uniform(-math.pi, math.pi)
    v = np.array([math.cos(direction), math.sin(direction)])
    items = []
    for k in range(2):
        f = rng.choice(list(TYPES))
        _, _, _, w, d, h, mass = TYPES[f]
        x, y = (base + (k - 0.5) * 0.135 * v) * 1000
        items.append(
            dict(
                family=f,
                w=w,
                d=d,
                h=h,
                mass=mass * rng.uniform(0.82, 1.18),
                mu=rng.uniform(0.5, 1.25),
                x=x,
                y=y,
                yaw=int(rng.integers(-90, 90)),
                solids=solids(f),
            )
        )
    world = GearWorld(items, STATIONS)
    lo, hi = 0.02, 0.14
    desired = rng.uniform(0.0001, 0.021)
    for _ in range(13):
        length = (lo + hi) * 0.5
        world.objects[:, :2] = base + np.array([-0.5, 0.5])[:, None] * length * v
        mj.mj_forward(world.model, world.d)
        if gap(world, 0, 1) < desired:
            lo = length
        else:
            hi = length
    mj.mj_step(world.model, world.d, nstep=75)
    return world


def choices(w):
    points = {i: cloud(w, i) for i in [0, 1]}
    p = np.vstack(list(points.values()))
    ids = np.repeat([3, 4], [len(points[i]) for i in (0, 1)])
    return points, options(w, 0, 1, points, p, ids, PUBLISHED)


def collect(seed):
    rng = np.random.default_rng(seed + 731)
    w = scene(seed)
    before = gap(w, 0, 1)
    pts, moves = choices(w)
    if len(moves) < 6 or before >= 0.022:
        return None
    selected = list(
        dict.fromkeys(
            [
                max(range(len(moves)), key=lambda i: rule(moves[i])),
                0,
                *rng.permutation(len(moves)),
            ]
        )
    )[:6]
    x, y = [], []
    for j in selected:
        m = moves[j]
        ok = preview(w, m, [0, 1], before)
        x.append(features(w, pts, m))
        y.append([int(ok), int(ok), m["length"], int(not ok)])
    return seed, x, y


def dataset(n, workers):
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for i, row in enumerate(
            pool.map(collect, range(31000, 31000 + n), chunksize=2)
        ):
            if row is not None:
                rows.append(row)
            if i % 50 == 0:
                print(i, len(rows), round(time.perf_counter() - start, 1), flush=True)
    ids, x, y = zip(*rows)
    np.savez_compressed(
        DATA, meta=np.column_stack((np.arange(len(ids)), ids)), x=x, y=y
    )
    print("dataset", len(ids), np.mean(np.array(y)[:, :, 1], axis=0), flush=True)


def fit():
    import tempfile
    import json
    from pathlib import Path
    from shifang.paths import MODELS
    from shifang.training.train_push import train
    from shifang.push.model import load_model

    with tempfile.TemporaryDirectory() as root:
        report = train(root, dataset=DATA, epochs=120)
        (MODELS / "gear-push.npz").write_bytes((Path(root) / "push.npz").read_bytes())
        load_model.cache_clear()
    (MODELS / "gear-push.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(report["groups"], report["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--scenes", type=int, default=1000)
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    if not args.fit_only:
        dataset(args.scenes, args.workers)
    fit()
