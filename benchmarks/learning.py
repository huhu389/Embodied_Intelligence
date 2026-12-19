"""Reproducible scripted smoke experiment. No human ratings or timings."""

import argparse
import json
from math import dist
from pathlib import Path

from shifang.legacy.learning.policy import Policy, evaluate, scripted, threshold
from shifang.physics.sim import Arm, scene

TEST_SEEDS = [*range(10000, 10020), *range(20000, 20020)]


def benchmark(mode, budget=8, base=12):
    labels = scripted(range(4))
    policy = Policy(labels)
    history = []
    used = 0
    for seed in range(100, 116):
        arm = Arm(*scene(seed))
        limit = threshold(mode, base, history)
        changed = False
        for phase in (0, 1):
            target = arm.goal if phase else arm.block()
            point, spread = policy.predict(phase, target)
            # A privileged correction oracle, never available to the learner.
            ask = (mode == "B" and dist(point, target) > 0.015) or (
                mode in "CD" and spread > limit
            )
            correct = ask and used < budget
            if correct:
                used += 1
                point = target
            arm.execute(point, phase)
            ok = arm.success() if phase else arm.lifted()
            if not ok:
                break
            if correct:
                labels.append(
                    dict(
                        phase=phase,
                        obs=target,
                        action=point,
                        seed=seed,
                        source="oracle",
                    )
                )
                changed = True
        history.append(dict(seed=seed, success=bool(phase and ok), limit=limit))
        if changed:
            policy = Policy(labels)
    test = evaluate(policy, TEST_SEEDS)
    return dict(
        mode=mode,
        corrections=used,
        assisted=sum(r["success"] for r in history),
        normal=sum(r["success"] for r in test[:20]),
        edge=sum(r["success"] for r in test[20:]),
        learning=history,
        test=test,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/benchmark.json", type=Path)
    args = parser.parse_args()
    results = []
    for group in "ABCD":
        r = benchmark(group)
        print(
            group, r["corrections"], r["assisted"], r["normal"], r["edge"], flush=True
        )
        results.append(r)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(dict(source="scripted_oracle", results=results), indent=2)
    )
