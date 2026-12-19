"""Matched one-step MuJoCo trials. Generate held-out layouts independently."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from shifang.physics.clutter import PROPS, arrangement
from shifang.physics.probe_world import TRAY
from shifang.probe.experiment import Experiment
from shifang.push.planner import baseline, candidates, features


def scene(seed):
    """Put one rotated prop near a sample or on the tray, rejecting overlaps."""
    rng = np.random.default_rng(seed)
    for _ in range(80):
        k = int(rng.integers(1, 2**31))
        poses = np.array(list(arrangement(k, 8)))
        i = int(rng.choice([-1, 0, 1, 2]))
        j = int(rng.integers(3, 11))
        _, kind, (w, h, _), _ = PROPS[j - 3]
        radius = w / 2 if kind == "cylinder" else np.hypot(w, h) / 2
        if i == -1:
            xy = TRAY + rng.uniform([-0.053, -0.023], [0.053, 0.023])
        else:
            xy = poses[i, :2] + [
                rng.choice([-1, 1]) * (radius + rng.uniform(0.031, 0.059)),
                rng.uniform(-0.037, 0.037),
            ]
        if np.any(abs(xy) + radius > [0.390, 0.292]):
            continue
        if any(
            a not in (i, j)
            and np.linalg.norm(p[:2] - xy)
            < radius
            + (0.04 if a < 3 else np.linalg.norm(PROPS[a - 3][2][:2]) / 2)
            + 0.006
            for a, p in enumerate(poses)
        ):
            continue
        poses[j, :2] = xy
        c = dict(
            items=8,
            layout_seed=k,
            seed=seed,
            shape=str(rng.choice(["box", "cup"])),
            loads=rng.integers(20, 441, 3).tolist(),
            friction=rng.uniform(0.6, 1.5, 3).tolist(),
            errors=float(rng.uniform(0.2, 2)),
            noise=0.1,
        )
        e = Experiment()
        e.prepare(c, True, poses.ravel())
        if not (e.tray_busy if i == -1 else i in e.blocked):
            continue
        moves = [
            m for m in candidates(e.points, e.ids, e.depth, [i], []) if m["body"] == j
        ]
        if len(moves) < 5:
            continue
        mu = float(rng.uniform(0.38, 1.38))
        e.rig.model.geom_friction[e.rig.model.body(f"prop{j - 3}").geomadr[0], 0] = mu
        return e, moves, mu
    raise RuntimeError(f"Cannot place obstacle {seed}")


def rollout(e, move, frames=None):
    """Replay a branch with identical initial servo, scene and sensor state."""
    branch = deepcopy(e)
    move = deepcopy(move)
    for _ in branch.clear_path(move):
        if frames is not None:
            frames.append(branch.rig.frame())
    q = branch.rig.d.qpos[6:].reshape(-1, 7)
    original = e.rig.d.qpos[6:].reshape(-1, 7)
    shift = np.linalg.norm(q[:, :2] - original[:, :2], axis=1)
    shift[move["body"]] = 0
    collateral = float(shift.max())
    unsafe = bool(
        np.any(1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2) < 0.85)
        or np.any(abs(q[:, :2]) > [0.4, 0.30])
        or np.any(q[:, 2] < 0)
    )
    ok = bool(
        move["cleared"]
        and not unsafe
        and collateral < 0.008
        and move["after"] is not None
    )
    cost = move["length"] + min(1.0, collateral * 30) + float(unsafe)
    return dict(
        success=ok,
        cleared=bool(move["cleared"]),
        unsafe=unsafe,
        collateral_mm=round(1000 * collateral, 2),
        displacement_mm=move["displacement_mm"],
        reward=round(2 * int(ok) - cost, 5),
    )


def collect(seed):
    e, moves, mu = scene(seed)
    rule = baseline(moves)
    other = [m for m in moves if m is not rule]
    rng = np.random.default_rng(seed + 71)
    chosen = [rule] + [other[k] for k in rng.choice(len(other), 4, replace=False)]
    rows = []
    for m in chosen:
        r = rollout(e, m)
        rows.append(
            (
                features(e.points, e.ids, e.depth, m),
                [
                    r[k]
                    for k in (
                        "reward",
                        "success",
                        "cleared",
                        "unsafe",
                        "collateral_mm",
                        "displacement_mm",
                    )
                ],
            )
        )
    return [
        seed,
        e.c["layout_seed"],
        rule["target"],
        rule["body"],
        mu,
        e.c["errors"],
    ], *zip(*rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--groups", type=int, default=1200)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("data/push.npz"))
    args = p.parse_args()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(collect, range(21000000, 21000000 + args.groups)):
            results.append(r)
            if len(results) % 50 == 0:
                print(len(results), flush=True)
    meta, x, y = map(np.asarray, zip(*results))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, meta=meta, x=x, y=y)
    print(x.shape, y.mean(0))
