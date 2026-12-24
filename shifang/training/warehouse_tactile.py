"""Pair transit actions after identical lifts. No hidden material input."""

import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from shifang.duty.gear_world import GearWorld, STATIONS, TYPES, solids
from shifang.duty.tactile import FILE, ACTIONS
from shifang.paths import DATASETS
from .warehouse_grip import fit
import copy

DATA = DATASETS / "gear-tactile.npz"


def collect(seed):
    rng = np.random.default_rng(seed)
    f = "AB"[seed % 2]
    _, _, _, width, d, h, mass = TYPES[f]
    phi = rng.uniform(-np.pi, np.pi)
    x, y = -480 + 264 * np.cos(phi), 264 * np.sin(phi)
    mu = rng.uniform(0.112, 0.235) if seed % 5 else rng.uniform(0.24, 1.12)
    o = dict(
        family=f,
        w=width,
        d=d,
        h=h,
        mass=mass * rng.uniform(0.92, 1.08),
        shape="box" if f == "A" else "cylinder",
        mu=mu,
        x=x,
        y=y,
        yaw=rng.uniform(-90, 90),
        solids=solids(f),
    )
    zone = f if rng.random() < 0.5 else f + "2"
    goal = (*STATIONS[zone][:2], 110)
    phi = rng.uniform(-np.pi, np.pi)
    impulse = (
        rng.uniform(0.12, 0.34) * np.array([np.cos(phi), np.sin(phi)])
        if seed % 3
        else np.zeros(2)
    )
    init = GearWorld([o], STATIONS)
    target = []
    for action in ACTIONS:
        w = copy.copy(init)
        w.d = copy.copy(init.d)
        w.pose = init.pose.copy()
        w.yaw = init.yaw.copy()
        w.motion = "learned"
        w.sensor_action = action
        w.disturbances = {(0, "air"): impulse}
        try:
            for _ in w.carry(0, goal, 0, park_after=False):
                pass
            ok = w.within(0, zone, 1)
        except ValueError:
            ok = False
        if not hasattr(w, "measurement"):
            return
        target.append(
            [
                int(ok),
                w.d.time - init.d.time,
                np.linalg.norm(w.objects[0, :2] * 1000 - goal[:2]),
            ]
        )
    return seed, w.measurement, target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--scenes", type=int, default=480)
    args = p.parse_args()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(
            pool.map(collect, range(398000, 398000 + args.scenes), chunksize=2)
        ):
            if r:
                rows.append(r)
            if i % 40 == 0:
                print(i, flush=True)
    seed, x, y = zip(*rows)
    np.savez_compressed(DATA, seeds=seed, x=x, y=y)
    fit(DATA, FILE, ACTIONS)
