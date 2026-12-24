"""Paired end-to-end jobs on fresh simulated registries, no writes to user data."""

from concurrent.futures import ProcessPoolExecutor
import tempfile
import json
import argparse
from time import perf_counter
from shifang.duty.equipment import Equipment, READY
from shifang.paths import MODELS

MODES = ("rule", "rule_parallel", "rule_fast", "rule_route", "learned")
LAYOUTS = ("initial", "scatter-81", "orbit-2", "orbit-5")


def batch(args):
    layout, mode = args
    with tempfile.TemporaryDirectory() as root:
        lab = Equipment(root)
        lab.command(dict(op="strategy", strategy=mode))
        if layout != "initial":
            kind, seed = layout.split("-")
            lab.command(
                dict(op="drop", codes=[], seed=int(seed), orbit=kind == "orbit")
            )
        result = dict(mode=mode, layout=layout)
        for op in ("receive", "issue"):
            start = perf_counter()
            lab.command(
                dict(
                    op=op,
                    badge="T071",
                    officer="模拟甲",
                    unit="演练组",
                    counts=dict(A=1, B=1, C=1, D=1),
                )
            )
            for _ in range(2000):
                if not lab.job:
                    break
                lab.tick()
            elapsed = perf_counter() - start
            ready = sum(r["status"] == READY for r in lab.assets.values())
            ok = (
                not lab.job
                and not lab.failed
                and ready == (15 if op == "receive" else 11)
            )
            if op == "issue":
                ok = ok and sum(r["badge"] == "T071" for r in lab.assets.values()) == 4
            if ok:
                lab.verify_racks()
            result[op] = dict(
                lab.snapshot()["timing"],
                ok=ok,
                wall=round(elapsed, 3),
                message=lab.message,
            )
            if not ok:
                break
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    tasks = [(k, mode) for k in LAYOUTS for mode in MODES]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(batch, tasks):
            print(row, flush=True)
            rows.append(row)
    (MODELS / "gear-batches.json").write_text(
        json.dumps(dict(workers=args.workers, rows=rows), ensure_ascii=False, indent=2),
        encoding="utf8",
    )
