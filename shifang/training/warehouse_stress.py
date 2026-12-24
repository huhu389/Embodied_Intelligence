"""Paired stress scenarios with fresh registries and identical phase-triggered knocks."""

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor

from shifang.paths import MODELS
from shifang.duty.equipment import Equipment, READY, DESK

MODES = ("rule_route", "rule_tuned", "rule_height", "learned_staged", "learned")


def job(task):
    seed, strategy, impact = task
    layout = ("close", "scatter", "orbit", "stack")[seed % 4]
    row = dict(seed=seed, mode=strategy, layout=layout, ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        lab = Equipment(tmp)
        lab.command(dict(op="strategy", strategy=strategy))
        if layout in ("scatter", "orbit"):
            lab.scatter([], seed, orbit=layout == "orbit")
        elif layout == "stack":
            for k, code in enumerate(lab.codes[:2]):
                lab.adjust(
                    dict(op="move", code=code, x=-221, y=-160, z=22 * k, yaw=seed % 60)
                )
        lab.challenge(seed, impact)
        start = [c for c, r in lab.assets.items() if r["status"] == DESK]
        for op in ("receive", "issue"):
            lab.command(
                dict(
                    op=op,
                    badge="T071",
                    officer="模拟甲",
                    unit="演练组",
                    counts={k: 1 for k in "ABCD"},
                )
            )
            while lab.job and lab.simulated < 300:
                lab.tick()
            row[op] = dict(lab.snapshot()["timing"], **lab.stats, message=lab.message)
            if lab.failed or lab.job:
                return row
            lab.verify_racks()
            if op == "receive":
                if not all(
                    lab.assets[c]["status"] == READY and not lab.assets[c]["badge"]
                    for c in start
                ):
                    return row
                row["returned"] = True
            elif sum(a["badge"] == "T071" for a in lab.assets.values()) != 4:
                return row
        row["ok"] = True
        row["sim"] = round(row["receive"]["sim"] + row["issue"]["sim"], 2)
    return row


def summary(rows):
    seeds = {r["seed"] for r in rows}
    matched = seeds - {r["seed"] for r in rows if not r["ok"]}
    report = {}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        subset = [r for r in rows if r["mode"] == mode]
        report[mode] = dict(
            n=len(subset),
            ok=sum(r["ok"] for r in subset),
            returned=sum(bool(r.get("returned")) for r in subset),
            common=len(matched),
            seconds=round(
                sum(r["sim"] for r in subset if r["seed"] in matched) / len(matched), 2
            )
            if matched
            else None,
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--scenes", type=int, default=16)
    p.add_argument("--start", type=int)
    p.add_argument("--impact", action="store_true")
    p.add_argument("--output")
    args = p.parse_args()
    modes = ("rule_height", "learned_staged", "learned") if args.impact else MODES
    if args.start is None:
        args.start = 294000 if args.impact else 271000
    if not args.output:
        args.output = MODELS / (
            "gear-impact.json" if args.impact else "gear-stress.json"
        )
    tasks = [
        (seed, m, args.impact)
        for seed in range(args.start, args.start + args.scenes)
        for m in modes
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for row in pool.map(job, tasks):
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    stats = summary(rows)
    print(stats)
    with open(args.output, "w", encoding="utf8") as f:
        json.dump(dict(summary=stats, rows=rows), f, ensure_ascii=False, indent=2)
