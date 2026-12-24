"""Learn joint push direction, contact point and duration under unobserved changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
from pathlib import Path
import tempfile

import numpy as np

from shifang.duty.push_policy import features, rule, travel
from shifang.duty.separate import cloud, gap, options, passed, stroke
from shifang.duty.gear_world import GearWorld
from shifang.push.model import PUBLISHED
from shifang.paths import DATASETS, MODELS
from .warehouse import scene
from .train_push import train

DATA = DATASETS / "gear-contact.npz"
DURATIONS = (14, 25, 40)


def clutter(seed):
    rng = np.random.default_rng(seed + 971)
    w = scene(seed)
    objects = [
        dict(o, pose=q.tolist(), mu=rng.uniform(0.16, 1.18))
        for o, q in zip(w.items, w.objects)
    ]
    if seed % 3:
        c = w.objects[:, :2].mean(0)
        a = rng.uniform(-np.pi, np.pi)
        p = c + 0.134 * np.array([np.cos(a), np.sin(a)])
        if (
            min(np.linalg.norm(w.objects[:, :2] - p, axis=1)) > 0.108
            and abs(p[0]) < 0.29
        ):
            objects.append(dict(objects[0], pose=None, x=p[0] * 1000, y=p[1] * 1000))
    return GearWorld(objects, w.places)


def execute(w, m, before, impulse, short=True):
    t = copy.copy(w)
    t.d = copy.copy(w.d)
    t.pose = w.pose.copy()
    t.yaw = w.yaw.copy()
    k = 0
    try:
        for _ in stroke(t, m, short):
            if t.phase == "接触推离":
                k += 1
                if k == 6:
                    j = 12 + 6 * (m["body"] - 3)
                    t.d.qvel[j : j + 2] += impulse
        ok = passed(w, t, m, range(len(w.items)), before)
    except ValueError:
        ok = False
    return int(ok), t.d.time - w.d.time


def collect(seed):
    rng = np.random.default_rng(seed + 17)
    w = clutter(seed)
    before = gap(w, 0, 1)
    if before >= 0.022:
        return
    points = {i: cloud(w, i) for i in range(len(w.items))}
    moves = options(
        w,
        0,
        1,
        points,
        np.vstack(list(points.values())),
        np.repeat(np.arange(3, 3 + len(points)), [len(p) for p in points.values()]),
        PUBLISHED,
    )
    if len(moves) < 3:
        return
    indices = list(
        dict.fromkeys(
            [
                max(range(len(moves)), key=lambda i: rule(moves[i])),
                0,
                *rng.permutation(len(moves)),
            ]
        )
    )[:3]
    impulse = rng.uniform(-0.19, 0.19, 2) if seed % 4 else np.zeros(2)
    x, y = [], []
    for j in indices:
        for duration in DURATIONS:
            m = dict(moves[j], ticks=duration)
            ok, t = execute(w, m, before, impulse)
            cost = t + travel(w, m)
            x.append(features(w, points, m) + [duration, m["length"] / duration])
            y.append([ok - 0.035 * cost, ok, t, 1 - ok])
    return seed, x, y


def fit():
    with tempfile.TemporaryDirectory() as root:
        r = train(root, epochs=110, dataset=DATA)
        (MODELS / "gear-contact.npz").write_bytes(
            (Path(root) / "push.npz").read_bytes()
        )
    with np.load(DATA) as data:
        y = data["y"][: r["groups"][0], :3]
        r["rule_ticks"] = DURATIONS[y[:, :, 0].mean(0).argmax()]
        r["fixed_training_success"] = y[:, :, 1].mean(0).tolist()
    (MODELS / "gear-contact.json").write_text(json.dumps(r, indent=2), encoding="utf8")
    print(r["groups"], r["test"], r["rule_ticks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--scenes", type=int, default=1800)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    if not args.fit_only:
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            for i, r in enumerate(
                pool.map(collect, range(141000, 141000 + args.scenes), chunksize=3)
            ):
                if r:
                    rows.append(r)
                if i % 100 == 0:
                    print(i, len(rows), flush=True)
        ids, x, y = zip(*rows)
        np.savez_compressed(
            DATA, meta=np.column_stack((np.arange(len(ids)), ids)), x=x, y=y
        )
    fit()
