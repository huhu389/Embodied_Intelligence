"""Generate grouped, counterfactual MuJoCo trials. No labels from the rule controller."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from shifang.physics.probe_world import LEVELS
from shifang.probe.experiment import DEFAULT, Experiment


def trial(sim, i, level):
    cut = []
    trajectory = sim.probe(i, level)
    for _ in trajectory:
        if sim.stage == "稳态测量":
            # Privileged labels only. They are not part of the neural input.
            cut.append(1000 * sim.rig.d.qpos[8 + 7 * i] - 25)
    return np.array(sim.samples[-1]["trace"])[:, 1:], min(cut[-6:]), cut[-1] - cut[0]


def collect_group(key):
    split, k = key
    seed = 7200000 + 100000 * split + k
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.52, 0.84) if split in (3, 4, 5) else rng.uniform(0.85, 1.5)
    noise = rng.uniform(0.03, 0.2)
    errors = rng.uniform(0.45, 1.35)
    mass = int(rng.integers(0, 481))
    shape = int(rng.integers(2))
    i = int(rng.integers(3))
    sim = Experiment()
    sim.prepare(
        dict(
            DEFAULT,
            loads=[mass] * 3,
            friction=[mu] * 3,
            noise=noise,
            errors=errors,
            shape=["cup", "box"][shape],
            seed=seed,
        ),
        True,
    )
    records = [trial(sim, i, LEVELS[0])]
    sim.scan()
    if i not in sim.centers:
        # A displaced object no longer permits matched retries.
        print("Incomplete group, replacement seed:", seed, seed + 10000, flush=True)
        return collect_group((split, k + 10000))
    # Each of the three alternative actions starts after the same light probe.
    rig = sim.rig

    for level in LEVELS[1:]:
        sim.rig = copy(rig)
        sim.rig.d = copy(rig.d)
        sim.rig.rng = deepcopy(rig.rng)
        sim.rig.instrument = deepcopy(rig.instrument)
        records.append(trial(sim, i, level))
    return (
        [split, seed, shape, i, mass, mu, noise, errors],
        np.stack([r[0] for r in records]),
        np.array([r[1:] for r in records]),
    )


def generate(n, workers, dest, slippery=False):
    tasks = [
        (s, k) for s, num in enumerate([n, n // 8, n // 8, n // 8]) for k in range(num)
    ]
    if slippery:
        tasks = [(s, k) for s, num in [(4, n), (5, n // 8)] for k in range(num)]
    start = time.perf_counter()
    rows = []
    if dest.exists():
        with np.load(dest, allow_pickle=False) as old:
            rows = list(zip(old["meta"], old["trace"], old["actual"]))
        if len(rows) > len(tasks) or any(
            int(row[0][0]) != t[0] or (int(row[0][1]) - 7200000) % 10000 != t[1]
            for row, t in zip(rows, tasks)
        ):
            raise ValueError(
                "Existing file is a different dataset; use another --output"
            )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, row in enumerate(
            pool.map(collect_group, tasks[len(rows) :], chunksize=4), len(rows) + 1
        ):
            rows.append(row)
            if j % 128 == 0 or j == len(tasks):
                print(j, len(tasks), round(time.perf_counter() - start, 1), flush=True)
            if j % 512 == 0 or j == len(tasks):
                meta, trace, actual = map(np.array, zip(*rows))
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    dest,
                    meta=meta,
                    trace=trace.astype("f4"),
                    actual=actual.astype("f4"),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=2048)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--output", type=Path, default=Path("data/contact.npz"))
    p.add_argument("--slippery", action="store_true")
    a = p.parse_args()
    generate(a.train, a.workers, a.output, a.slippery)
