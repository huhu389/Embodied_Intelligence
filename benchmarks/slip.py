"""Frozen, paired fixed-station evaluation. No changes to the original harness."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmarks.contact import trial
import numpy as np
from shifang.contact.slip import SLIP, SlipNet
from shifang.paths import DATASETS

STRATEGIES = ("active", "learned", "retry_force", "slip")
# trial uses 9,800,000 + k. Even offsets preserve the cup / box balance.
COHORTS = {"original": (0, 60), "fresh": (2_000_000, 120)}


def summarize(rows):
    groups = {}
    for strategy in STRATEGIES:
        runs = [r for r in rows if r["strategy"] == strategy]
        groups[strategy] = dict(
            n=len(runs),
            success=sum(r["success"] for r in runs),
            wrong=sum(
                r["choice"] is not None and not r["correct_choice"] for r in runs
            ),
            outcomes=dict(Counter(r["outcome"] for r in runs)),
            probes=sum(r["probes"] for r in runs),
            strong=sum(r["actions"].count(3) for r in runs),
        )
    by_seed = {(r["strategy"], r["seed"]): r for r in rows}
    for strategy in STRATEGIES[:-1]:
        wins = losses = 0
        for row in rows:
            if row["strategy"] != strategy:
                continue
            model = by_seed["slip", row["seed"]]
            for field in ("shape", "loads", "friction", "noise", "errors", "regime"):
                if row[field] != model[field]:
                    raise ValueError("Unpaired simulations")
            wins += model["success"] and not row["success"]
            losses += row["success"] and not model["success"]
        groups[strategy].update(slip_wins=wins, slip_losses=losses)
    return groups


def holdout():
    """Raw mass errors on all strongest retries, separate from closed-loop delivery."""
    model = SlipNet()
    stats = {}
    with np.load(DATASETS / "contact.npz", allow_pickle=False) as data:
        meta, traces = data["meta"], data["trace"]
        for regime, split in (("normal", 2), ("slippery", 3)):
            idx = meta[:, 0] == split
            x, y = traces[idx, 3], meta[idx, 4]
            near = np.abs(y - 200) <= 25
            force = (x[:, -6:, 0].mean(-1) * 1000 / 9.81 - 90).clip(0, 480)
            stats[regime] = {}
            for key, estimate in (("slip", model.predict(x)), ("retry_force", force)):
                error = np.abs(estimate - y)
                wrong = (estimate >= 200) != (y >= 200)
                stats[regime][key] = dict(
                    n=len(y),
                    mae_g=float(error.mean()),
                    max_error_g=float(error.max()),
                    wrong=int(wrong.sum()),
                    near_n=int(near.sum()),
                    near_wrong=int((wrong & near).sum()),
                )
    return stats


def evaluate(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    result = dict(weights_sha256=hashlib.sha256(SLIP.read_bytes()).hexdigest())
    result["holdout"] = holdout()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cohort, (offset, n) in COHORTS.items():
            result[cohort] = {}
            for regime in ("normal", "slippery"):
                tasks = [
                    (offset + k, regime, s, None) for k in range(n) for s in STRATEGIES
                ]
                rows = list(pool.map(trial, tasks, chunksize=3))
                name = f"slip-{cohort}-{regime}.json"
                (output / name).write_text(json.dumps(rows), encoding="utf8")
                stats = summarize(rows)
                print(cohort, regime, stats, flush=True)
                result[cohort][regime] = stats
    (output / "slip-eval.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("data/slip-eval"))
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    evaluate(args.output, args.workers)
