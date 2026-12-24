"""Compare warehouse push policies under equal physics budgets, by paired seed."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import json
from time import perf_counter
import numpy as np
from shifang.paths import MODELS
from shifang.duty.separate import select, stroke, passed, gap
from shifang.push.model import PUBLISHED
from .warehouse import scene

POLICIES = ("rule", "legacy", "learned")


def trial(seed):
    w = scene(seed)
    results = {}
    for mode in np.roll(POLICIES, seed % 3):
        start = perf_counter()
        m = select(w, [0, 1], PUBLISHED, mode)
        plan = perf_counter() - start
        result = dict(
            found=bool(m), ms=round(plan * 1000, 2), ok=False, first=False, sim=0.0
        )
        if m:
            test = copy.copy(w)
            test.d = copy.copy(w.d)
            test.pose = w.pose.copy()
            test.yaw = w.yaw.copy()
            try:
                for _ in stroke(test, m):
                    pass
                result["ok"] = passed(w, test, m, [0, 1], gap(w, 0, 1))
            except ValueError:
                pass
            result.update(
                first=m["attempts"] == 1 and result["ok"],
                attempts=m["attempts"],
                sim=round(test.d.time - w.d.time, 3),
            )
        results[str(mode)] = result
    return dict(seed=seed, **results)


def evaluate(n, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(trial, range(73000, 73000 + n), chunksize=2))
    summary = {}
    common = [r for r in rows if all(r[m]["ok"] for m in POLICIES)]
    for m in POLICIES:
        summary[m] = {
            k: sum(int(r[m][k]) for r in rows) for k in ("first", "found", "ok")
        }
        summary[m].update(
            mean_plan_ms=round(float(np.mean([r[m]["ms"] for r in rows])), 2),
            common_seconds=round(float(np.mean([r[m]["sim"] for r in common])), 3)
            if common
            else None,
        )
    report = dict(n=n, common=len(common), workers=workers, summary=summary, rows=rows)
    (MODELS / "gear-eval.json").write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf8"
    )
    print(n, len(common), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--scenes", type=int, default=600)
    args = p.parse_args()
    evaluate(args.scenes, args.workers)
