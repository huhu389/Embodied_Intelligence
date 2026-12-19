"""Paired probe evaluation with an unannounced cursor displacement."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from shifang.probe.experiment import Experiment


def trial(job, push_policy="rule"):
    k, condition = job
    seed = 15000000 + k
    rng = np.random.default_rng(seed)
    c = dict(
        strategy="learned",
        items=0 if condition == "scatter" else 8,
        layout_seed=seed,
        seed=seed,
        shape=["cup", "box"][k % 2],
        loads=rng.permutation([40, 140, 360]).tolist(),
        friction=rng.uniform(0.85, 1.50, 3).tolist(),
        noise=0.1,
        errors=1,
    )
    e = Experiment()
    e.command("start", dict(config=dict(c, push_policy=push_policy), forget=True))
    first = e.focus
    if condition == "drag" and first is not None:
        e.tick(8)
        x, y = e.centers[first]
        e.command(
            "drag",
            dict(index=first, xy=[x + (0.08 if x < 0 else -0.08), y], release=True),
        )
    e.tick(5000)
    return dict(
        config=c,
        condition=condition,
        first=first,
        actions=e.count,
        pushes=e.pushes,
        shift_mm=e.interventions[0]["displacement_mm"] if e.interventions else None,
        outcome=e.result["outcome"] if e.result else e.status,
        success=bool(e.runs and e.runs[-1]["evaluation"]["success"]),
    )


if __name__ == "__main__":
    conditions = ["scatter", "clutter", "drag"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(trial, [(k, c) for c in conditions for k in range(40)]))
    for c in conditions:
        group = [r for r in results if r["condition"] == c]
        print(
            c,
            sum(r["success"] for r in group),
            sum(r["actions"] for r in group),
            Counter(r["outcome"] for r in group),
        )
    Path("data").mkdir(exist_ok=True)
    Path("data/autonomous.json").write_text(
        json.dumps(results, indent=2), encoding="utf8"
    )
