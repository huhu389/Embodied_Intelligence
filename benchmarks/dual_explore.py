"""Frozen matched full-controller trials, including physical delivery and abstention."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import comb

import numpy as np

from shifang.dual import exploration
from shifang.dual.exploration import BUDGET, MODES, STRESS_MODES, WEIGHTS
from shifang.dual.policy import example_model
from shifang.dual.task import DualTask

GROUPS = {"near": 64, "absent": 40, "max": 40, "wide": 24, "drag": 16}


def scenario(group, k):
    if group in ("positive", "negative"):
        seed = 890000 + (1000 if group == "negative" else 0) + k
        rng = np.random.default_rng(seed)
        target = int(rng.integers(120, 361))
        top = target + int(rng.integers(0, 10)) - (10 if group == "negative" else 0)
        loads = rng.permutation(
            [rng.integers(0, target - 30), rng.integers(0, target - 30), top]
        )
        return dict(
            seed=seed,
            mu=float(rng.uniform(0.5, 1.3)),
            target=target,
            objective="threshold",
            loads=loads.tolist(),
            shape=("cup", "box")[k % 2],
            friction=rng.uniform(0.52, 0.84, 3).tolist(),
        )
    seed = 810000 + 1000 * list(GROUPS).index(group) + k
    rng = np.random.default_rng(seed)
    light, medium = rng.integers(0, 90), rng.integers(100, 175)
    if group == "max":
        medium = rng.integers(165, 331)
        heavy = medium + rng.integers(1, 13)
    elif group == "absent":
        heavy = rng.integers(175, 200)
    elif group in ("near", "drag"):
        heavy = rng.integers(200, 226)
    else:
        heavy = rng.integers(245, 481)
    return dict(
        seed=seed,
        mu=float(rng.uniform(0.5, 1.3)),
        target=200,
        objective="max" if group == "max" else "threshold",
        loads=rng.permutation([light, medium, heavy]).tolist(),
        shape=("cup", "box")[k % 2],
        friction=rng.uniform(0.85, 1.5, 3).tolist()
        if group == "wide"
        else rng.uniform(0.52, 0.84, 3).tolist(),
    )


def run(job):
    group, k, mode = job
    c = scenario(group, k)
    task = DualTask(dict(c, strategy=mode), example_model(), "example")
    if group == "drag":
        while not task.result and not task.stage.startswith("试提 · 定位"):
            task.tick(1)
        if not task.result:
            task.disturb(dict(index=0, xy=[-0.135, 0.065], release=True))
    task.tick(7000)
    r = task.result
    assert r and len(task.measurements) <= BUDGET
    # A failed grasp must never count as correct rejection.
    rejected = bool(task.decisions and task.decisions[-1]["action"] == "停止")
    success = r["success"]
    return dict(
        group=group,
        mode=mode,
        config=c,
        success=success,
        wrong=bool(r["placed"] and not r["success"]),
        placed=r["placed"],
        rejected=rejected,
        selected=r["selected"],
        reason=r["reason"],
        probes=len(task.measurements),
        edits=len(task.edits),
        measurements=[
            [m["i"], round(m["prediction"]["mass"], 3), round(m["prediction"]["sd"], 3)]
            for m in task.measurements
        ],
        actions=[d["action"] for d in task.decisions],
    )


def summarize(rows):
    result = {}
    stress = any(r["group"] in ("positive", "negative") for r in rows)
    groups = ["positive", "negative"] if stress else list(GROUPS)
    for name in [*groups, "all"]:
        g = [r for r in rows if name == "all" or r["group"] == name]
        if not g:
            continue
        matched = {r["config"]["seed"]: r for r in g if r["mode"] == "explore"}
        result[name] = {}
        for mode in STRESS_MODES if stress else MODES:
            group = [r for r in g if r["mode"] == mode]
            assert len(matched) == len(group)
            win = loss = 0
            for r in group:
                other = matched[r["config"]["seed"]]
                assert r["config"] == other["config"]
                win += int(other["success"] and not r["success"])
                loss += int(r["success"] and not other["success"])
            n = win + loss
            prob = min(1, 2 * sum(comb(n, i) for i in range(min(win, loss) + 1)) / 2**n)
            result[name][mode] = dict(
                n=len(group),
                correct=sum(r["success"] for r in group),
                wrong=sum(r["wrong"] for r in group),
                rejected=sum(r["rejected"] for r in group),
                probes=sum(r["probes"] for r in group),
                rl_wins=win,
                rl_losses=loss,
                paired_p=prob,
            )
    return result


def select_weights(path):
    """Each evaluation process is isolated from the running web application."""
    exploration.WEIGHTS = path
    exploration.published.cache_clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("data/dual-benchmark"))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if args.stress:
        args.output = args.output / "stress"
    args.output.mkdir(exist_ok=True, parents=True)
    rows = []
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=select_weights, initargs=(args.weights,)
    ) as pool:
        sizes = {"positive": 48, "negative": 48} if args.stress else GROUPS
        modes = STRESS_MODES if args.stress else MODES
        for group, count in sizes.items():
            jobs = [(group, k, m) for k in range(count) for m in modes]
            batch = list(pool.map(run, jobs, chunksize=1))
            rows.extend(batch)
            print(group, summarize(batch)[group], flush=True)
            (args.output / f"{group}.json").write_text(
                json.dumps(batch, ensure_ascii=False), encoding="utf8"
            )
    assert digest == hashlib.sha256(args.weights.read_bytes()).hexdigest()
    report = dict(sha256=digest, results=summarize(rows))
    print(report["results"]["all"])
    (args.output / "dual-eval.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
