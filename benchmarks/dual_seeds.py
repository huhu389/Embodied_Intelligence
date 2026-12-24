"""Replicate dual training seeds on the same small set of full physical episodes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from shifang.paths import DATASETS

SEEDS = (17, 23, 42, 73, 101)


def repeat(job):
    from benchmarks.dual_explore import run, select_weights

    seed, weights, group, k = job
    select_weights(weights)
    return dict(training_seed=seed, **run((group, k, "explore")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data/dual-seeds"))
    p.add_argument("--train", action="store_true")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    if args.train:
        from shifang.training.train_dual import train

        for seed in SEEDS:
            train(DATASETS / "dual-probes.npz", args.root / str(seed), seed)
        return
    jobs = []
    report = {}
    for seed in SEEDS:
        path = args.root / str(seed) / "dual-explore.npz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        report[seed] = dict(sha256=digest)
        for group in ("positive", "negative"):
            jobs.extend((seed, path, group, k) for k in range(16))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(repeat, jobs))
    for seed in SEEDS:
        for group in ("positive", "negative"):
            g = [r for r in rows if r["training_seed"] == seed and r["group"] == group]
            report[seed][group] = dict(
                n=len(g),
                correct=sum(r["success"] for r in g),
                wrong=sum(r["wrong"] for r in g),
                probes=sum(r["probes"] for r in g),
            )
    print(report)
    (args.root / "dual-seeds.json").write_text(json.dumps(report, indent=2))
    (args.root / "episodes.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
