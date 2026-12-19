"""Full action sets and end-to-end delivery. No subsampling for action selection."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmarks.clutter import trial
from shifang.push.model import PUBLISHED
from shifang.push.planner import baseline, rank
from shifang.training.collect_push import rollout, scene


def paired(k):
    seed = 26000000 + k
    e, moves, mu = scene(seed)
    _, values = rank(e.points, e.ids, e.depth, moves, PUBLISHED)
    old = baseline(moves)
    new = moves[int(values.argmax())]
    rule = rollout(e, old)
    return dict(
        seed=seed,
        mu=mu,
        count=len(moves),
        rule=rule,
        network=rule if old is new else rollout(e, new),
        changed=old is not new,
    )


def disturbed(k):
    a = trial((k, "drag"), "network")
    return dict(
        seed=a["config"]["seed"],
        outcome=a["outcome"],
        success=a["success"],
        pushes=a["pushes"],
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=10) as pool:
        table = list(pool.map(paired, range(160)))
        drag = list(pool.map(disturbed, range(40)))
    for key in ["network", "rule"]:
        print(
            key,
            sum(r[key]["success"] for r in table),
            sum(r[key]["reward"] for r in table) / len(table),
        )
    print("delivery", sum(r["success"] for r in drag))
    Path("data").mkdir(exist_ok=True)
    Path("data/push-eval.json").write_text(
        json.dumps(dict(paired=table, drag=drag), indent=2), encoding="utf8"
    )
