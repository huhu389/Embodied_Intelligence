"""Fit and deploy slip-aware carry profiles on the real warehouse motion stream."""

import json
from functools import lru_cache
from math import dist, atan2, pi
import numpy as np

from shifang.paths import MODELS
from .rotary import around, BASES, clearance

FILE = MODELS / "gear-grip.json"
# Ramp, additional closure, speed fraction, align jaw normal with travel
ACTIONS = (
    (0.10, 0.016, 1.0, False),
    (0.05, 0.019, 1.0, False),
    (0.16, 0.019, 0.70, False),
    (0.10, 0.019, 1.0, True),
    (0.20, 0.019, 0.62, True),
)


def vector(w, i, point, arm):
    q = w.objects[i]
    xy = q[:2]
    goal = np.array(point[:2]) / 1000
    via = [xy, *around(xy, goal, BASES[arm]), goal]
    yaw = 2 * atan2(q[6], q[3])
    dx, dy = goal - xy
    return np.array(
        [float(w.items[i]["family"] == f) for f in "ABCD"]
        + [
            abs(dx),
            abs(dy),
            abs(dx * np.sin(yaw) - dy * np.cos(yaw)),
            abs(np.sin(yaw)),
            sum(dist(a, b) for a, b in zip(via, via[1:])),
            len(via) - 2,
            q[2],
            point[2] / 1000,
            abs(dy) / (dist(xy, goal) + 0.01),
        ]
    )


@lru_cache(maxsize=1)
def weights():
    return json.loads(FILE.read_text(encoding="utf8"))


def choose(w, i, point, arm):
    if hasattr(w, "training_action"):
        return w.training_action
    if w.items[i]["family"] == "cover" or not FILE.exists():
        return 0
    if w.motion in ("rule_tuned", "rule_height"):
        return weights()["best_fixed"]
    if w.motion != "learned":
        return 0
    m = weights()
    z = (vector(w, i, point, arm) - m["mean"]) / m["scale"]
    hidden = np.tanh(z @ m["w"] + m["b"])
    return int(np.argmax(hidden @ m["v"] + m["bias"]))


def altitude(w, i, point, arm):
    """Bound a swept payload cylinder against observed goods, tray and shelf tops."""
    src = w.objects[i, :2]
    goal = np.array(point[:2]) / 1000
    high = max(point[2] / 1000, w.objects[i, 2] - w.items[i]["h"] / 2000)
    top = max(
        high,
        corridor(w, arm, src, goal, max(0.08, w.radius(i) / 1000 + 0.02), ignore=i),
    )
    return min(w.ceiling, max(0.105, top + max(0.027, w.items[i]["h"] / 2000) + 0.035))


def corridor(w, arm, src, goal, radius, ignore=None):
    waypoints = [src, *around(src, goal, BASES[arm]), goal]

    def near(p, r):
        return any(
            clearance(a, b, p) < r + radius for a, b in zip(waypoints, waypoints[1:])
        )

    high = 0.014
    for k, q in enumerate(w.objects):
        if k != ignore and near(q[:2], w.radius(k) / 1000):
            high = max(high, q[2] + w.items[k]["h"] / 2000)
    for f, shift in w.trays.items():
        x, y, _ = w.places[f]
        if near(((x + shift) / 1000, y / 1000), 0.086):
            high = max(high, 0.11)
    return high


def blend_height(w, goal):
    """Overlap vertical motion only inside the free portion of an empty-arm route."""
    from .route import FILE as travel_file, estimate

    a = w.arm
    start = w.pose[a, :2]
    if not travel_file.exists() or dist(start, goal) < 0.05:
        return w.ceiling
    duration = estimate(a, (*start, w.yaw[a]), (*goal, 0.0))
    safe = corridor(w, a, start, goal, 0.085) + 0.049
    return min(w.ceiling, max(0.112, safe, w.ceiling - 0.11 * duration))


def transit(w, x, y):
    a = w.arm
    dx, dy = np.array([x, y]) - w.pose[a, :2]
    angle = (atan2(dy, dx) + pi / 2) % pi - pi / 2
    if ACTIONS[w.action][3] and abs(angle) > 0.25:
        yield from w.move("沿夹持方向转运", 12, x=x, y=y, r=angle)
        yield from w.move("校正放置方向", 8, r=0)
    else:
        yield from w.move("高位转运", 12, x=x, y=y, r=0)
    # In-flight tracking is common to all strategies. Only correct small slip
    # while the load is still between the fingers, never rewrite a body pose.
    q = w.objects[w.load]
    delta = np.array([x, y]) - q[:2]
    if q[2] > w.pose[a, 2] - 0.055 and 0.003 < np.linalg.norm(delta) < 0.038:
        yield from w.move("补偿夹持滑移", 10, x=x + delta[0], y=y + delta[1])
