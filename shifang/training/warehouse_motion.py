"""Offline contextual bandit: paired profile rollouts with held-out physical variation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from math import dist
import numpy as np
from shifang.duty.gear_world import GearWorld, STATIONS, TYPES, solids
from shifang.duty.motion import PROFILES, PROFILE_PATH
from shifang.paths import DATASETS


def samples(seed):
    rng = np.random.default_rng(seed)
    f = "ABCD"[seed % 4]
    _, _, _, w, d, h, mass = TYPES[f]
    arm = int(STATIONS[f][0] > 0)
    theta = rng.uniform(-np.pi, np.pi)
    radius = rng.uniform(210, 300)
    x = (2 * arm - 1) * 480 + radius * np.cos(theta)
    y = radius * np.sin(theta)
    obj = dict(
        x=x,
        y=y,
        yaw=rng.uniform(-90, 90),
        family=f,
        shape="cylinder" if f == "B" else "box",
        w=w,
        d=d,
        h=h,
        mass=mass * rng.uniform(0.7, 1.45),
        mu=rng.uniform(0.3, 1.15),
        solids=solids(f),
    )
    w0 = GearWorld([obj], STATIONS)
    goal = (*STATIONS[f][:2], 110)
    runs = []
    for profile in range(len(PROFILES)):
        world = copy.copy(w0)
        world.d = copy.copy(w0.d)
        world.pose = w0.pose.copy()
        world.yaw = w0.yaw.copy()
        world.motion = profile
        try:
            for _ in world.carry(0, goal, arm):
                pass
            ok = world.within(0, f, 1)
        except ValueError:
            ok = False
        error = dist(world.objects[0, :2] * 1000, goal[:2])
        runs.append((int(ok), round(world.d.time - w0.d.time, 3), round(error, 3)))
    return runs


def train(n, workers):
    with ProcessPoolExecutor(workers) as pool:
        data = np.array(list(pool.map(samples, range(95000, 95000 + n), chunksize=2)))
    np.savez_compressed(DATASETS / "gear-motion.npz", outcomes=data)
    split = n * 2 // 3 // 4 * 4
    reward = (
        data[:, :, 0] - 0.012 * data[:, :, 1] - 0.003 * np.minimum(data[:, :, 2], 20)
    )
    selected = {
        f: int(reward[k:split:4].mean(0).argmax()) for k, f in enumerate("ABCD")
    }
    fixed = int(reward[:split].mean(0).argmax())
    test = data[split:]
    chosen = test[
        np.arange(len(test)), [selected["ABCD"[i % 4]] for i in range(len(test))]
    ]
    shared = (chosen[:, 0] > 0) & (test[:, fixed, 0] > 0) & (test[:, 0, 0] > 0)

    def metrics(rows):
        return dict(
            ok=int(rows[:, 0].sum()),
            seconds=round(float(rows[shared, 1].mean()), 3),
            error_mm=round(float(rows[shared, 2].mean()), 3),
        )

    report = dict(
        train=split,
        test=len(test),
        common=int(shared.sum()),
        selected=selected,
        best_fixed=fixed,
        standard=metrics(test[:, 0]),
        fixed=metrics(test[:, fixed]),
        learned=metrics(chosen),
        train_success=data[:split, :, 0].mean(0).round(4).tolist(),
    )
    PROFILE_PATH.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--scenes", type=int, default=360)
    args = p.parse_args()
    train(args.scenes, args.workers)
