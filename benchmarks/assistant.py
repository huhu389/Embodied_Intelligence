"""Paired, scripted visual-feedback ablation and exhaustive slot planning check."""

import json
from itertools import permutations
from pathlib import Path
from random import Random

from shifang.legacy.assistant.lab import Assistant
from shifang.legacy.assistant.planner import plan
from shifang.legacy.assistant.tabletop import NAMES, SLOTS, Table, slot_of


def check_sort():
    identity = tuple(range(6))
    histogram = {}
    for layout in permutations(identity):
        moves = plan(layout, dict(enumerate(identity)))
        state = list(layout)
        for item, dest in moves:
            if dest in state:
                raise AssertionError("Destination occupied")
            state[item] = dest
        if tuple(state) != identity:
            raise AssertionError(layout)
        histogram[len(moves)] = histogram.get(len(moves), 0) + 1
    return histogram


def one_shot(cam, seed, i, disturbed):
    layout = list(range(6))
    if seed:
        Random(seed).shuffle(layout)
    table = Table(layout)
    xy = cam.read(table)[i][:2]
    if disturbed:
        table.relocate(i, 8)
    table.execute(xy, False)
    table.execute(SLOTS[6], True)
    return slot_of(cam.read(table)[i]) == 6


def run():
    results = []
    lab = Assistant()
    try:
        for seed in (0, 7, 19):
            for item, name in enumerate(NAMES):
                for shifted in (False, True):
                    static = one_shot(lab.camera, seed, item, shifted)
                    lab.reset(seed)
                    lab.ask("拿" + name)
                    if shifted:
                        lab.command("disturb", {})
                    while lab.job:
                        lab.tick()
                    row = lab.history[-1]
                    results.append(
                        dict(
                            seed=seed,
                            name=name,
                            disturbed=shifted,
                            open_loop=static,
                            feedback=row["result"] == "done" and lab.slots[item] == 6,
                            replans=row["replans"],
                        )
                    )
    finally:
        lab.camera.close()
    return results


if __name__ == "__main__":
    histogram = check_sort()
    print(histogram, flush=True)
    results = run()
    for shifted in (False, True):
        rows = [r for r in results if r["disturbed"] == shifted]
        print(
            shifted,
            len(rows),
            sum(r["open_loop"] for r in rows),
            sum(r["feedback"] for r in rows),
        )
    dest = Path("data/service-benchmark.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(
        json.dumps(
            dict(
                source="scripted", sort_length_counts=histogram, paired_trials=results
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
