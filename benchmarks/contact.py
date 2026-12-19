"""End-to-end evaluation on new three-object layouts, independent of paired traces."""

import argparse
import os

from shifang.paths import MODELS

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from shifang.physics.probe_world import LEVELS
from shifang.probe.experiment import Experiment


def trial(job):
    k, regime, strategy, weights = job
    seed = 9800000 + k
    rng = np.random.default_rng(seed)
    loads = list(
        map(
            int,
            rng.permutation(
                [rng.integers(0, 90), rng.integers(100, 175), rng.integers(245, 481)]
            ),
        )
    )
    mu = (
        rng.uniform(0.52, 0.84, 3)
        if regime == "slippery"
        else rng.uniform(0.85, 1.5, 3)
    )
    c = dict(
        strategy=strategy,
        seed=seed,
        loads=loads,
        friction=mu.tolist(),
        noise=rng.uniform(0.03, 0.20),
        errors=rng.uniform(0.45, 1.35),
        shape=["cup", "box"][k % 2],
    )
    e = Experiment()
    if strategy == "local":
        e.local_weights = weights
        e.command("start", dict(config=c, forget=True))
    elif strategy in ("imitation", "risk"):
        e.local_weights = MODELS / (strategy + ".npz")
        e.command("start", dict(config=dict(c, strategy="local"), forget=True))
    else:
        e.command("start", dict(config=c, forget=True))
    e.tick(5000)
    if e.status == "budget":
        e.command("stop", {})
    return dict(
        regime=regime,
        **c,
        probes=e.count,
        choice=e.result["selected"],
        correct_choice=e.result["selected"] == int(np.argmax(loads)),
        outcome=e.result["outcome"],
        success=e.runs[-1]["evaluation"]["success"],
        actions=[LEVELS.index(r["grip"]) for r in e.samples],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, help="Evaluate one local contact.npz")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    strategies = (
        ("local",) if args.weights else ("imitation", "risk", "learned", "active")
    )
    jobs = [
        (k, r, s, args.weights)
        for r in ("normal", "slippery")
        for s in strategies
        for k in range(60)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(trial, jobs, chunksize=2))
    for r in ("normal", "slippery"):
        for s in strategies:
            g = [v for v in rows if v["regime"] == r and v["strategy"] == s]
            print(
                r,
                s,
                len(g),
                sum(v["correct_choice"] for v in g),
                sum(v["success"] for v in g),
                sum(v["probes"] for v in g),
            )
    Path("data").mkdir(exist_ok=True)
    out = Path(
        "data/closed-loop-local.json" if args.weights else "data/closed-loop.json"
    )
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
