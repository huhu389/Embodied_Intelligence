"""Paired simulation. Controller sees only measured forces, depth and prior belief."""

import json
from itertools import permutations
from pathlib import Path

from shifang.probe.experiment import Experiment


def benchmark():
    for n, loads in enumerate(permutations([0, 140, 360])):
        for strategy in ["active", "fixed", "force_only"]:
            e = Experiment()
            for k, case in enumerate(["cold", "repeat", "changed"]):
                config = dict(
                    loads=list(loads if k < 2 else loads[1:] + loads[:1]),
                    strategy=strategy,
                    seed=317 + n * 3 + k,
                    budget=6,
                    friction=[1.15, 1.15, 1.15],
                    noise=0.05,
                )
                e.command("start", dict(config=config))
                e.tick(5000)
                if e.status == "budget":
                    e.command("stop", {})
                row = e.runs[-1]
                yield dict(
                    case=case,
                    permutation=n,
                    config=row["config"],
                    probes=len(e.samples),
                    revisions=sum(b.change is not None for b in e.memory),
                    result=e.result,
                    **row["evaluation"],
                    evidence=[
                        {k: v for k, v in s.items() if k not in ("trace", "beliefs")}
                        for s in e.samples
                    ],
                )


if __name__ == "__main__":
    results = list(benchmark())
    for strategy in ("active", "fixed", "force_only"):
        for case in ("cold", "repeat", "changed"):
            group = [
                r
                for r in results
                if r["case"] == case and r["config"]["strategy"] == strategy
            ]
            print(
                strategy,
                case,
                len(group),
                sum(r["success"] for r in group),
                sum(r["probes"] for r in group),
                sum(r["revisions"] for r in group),
            )
    dest = Path("data/probe-benchmark.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
