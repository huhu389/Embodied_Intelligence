"""Collect paired strong-probe traces on the actual dual-arm MuJoCo rig."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from shifang.dual.planning import scan
from shifang.dual.policy import example_model
from shifang.dual.task import DualTask


def collect(k):
    seed = 400000 + k
    rng = np.random.default_rng(seed)
    loads = rng.integers(0, 481, 3)
    if k % 4 < 2:
        loads[:2] = rng.integers(150, 251, 2)
    config = dict(
        strategy="legacy",
        seed=seed,
        mu=float(rng.uniform(0.5, 1.3)),
        loads=loads.tolist(),
        friction=rng.uniform(0.5, 1.5, 3).tolist(),
        shape=("cup", "box")[k % 2],
    )
    t = DualTask(config, example_model(), "example")
    # Keep physical actuator dynamics, resample electronic noise in training.
    t.force = lambda a: float(t.e.d.actuator_force[6 * a + 3])
    for _ in t.clear():
        pass
    safe, *_ = scan(t.e, config["shape"])
    if not all(i in safe for i in (0, 1)):
        return []
    for i in (0, 1):
        t.memory[i].next_level = 1
    for _ in t.probe({0: 0, 1: 1}, safe):
        pass
    return [
        (seed, int(loads[r["i"]]), np.array(r["trace"])[:, 1:]) for r in t.measurements
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--output", type=Path, default=Path("data/dual-probes.npz"))
    args = p.parse_args()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, batch in enumerate(pool.map(collect, range(768), chunksize=2), 1):
            rows.extend(batch)
            if k % 64 == 0:
                print(k, len(rows), flush=True)
                seed, grams, x = map(np.asarray, zip(*rows))
                args.output.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    args.output, seed=seed, grams=grams, trace=x.astype("f4")
                )
