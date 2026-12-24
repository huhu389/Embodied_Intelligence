"""Predict success of a contact stroke from the observed silhouettes."""

from math import dist, ceil
from .rotary import BASES, around
import numpy as np
from shifang.paths import MODELS
from shifang.push.model import load_model, score

WEIGHTS = MODELS / "gear-push.npz"
CONTACT = MODELS / "gear-contact.npz"


def features(w, points, m):
    i, j = m["body"] - 3, m["target"] - 3
    a, b = w.objects[[i, j], :2]
    d = np.array(m["direction"])
    n = np.array([-d[1], d[0]])
    offset = m["offset"]
    p = points[i][:, :2] - a
    along = p @ d
    side = p @ n
    # Which part of the leading face is hit by the closed jaws?
    width = 0.022 if d[0] else 0.013
    mask = abs(side - offset) < width
    nose = along[mask].min(initial=0)
    edge = side[mask & (along <= nose + 0.006)]
    impact = float(edge.mean()) if len(edge) else 0.04
    span = float(np.ptp(edge)) if len(edge) else 0
    angle = w.objects[i, 3:7]
    angle = 2 * np.arctan2(angle[-1], angle[0]) - np.arctan2(d[1], d[0])
    r = a - b
    arm = int(m["start"][0] > 0)
    return [
        m["forecast"],
        m["length"],
        m["offset"],
        abs(offset),
        m["risk"],
        r @ d,
        r @ n,
        abs(r @ n),
        float(abs(d[0])),
        *np.ptp(p, axis=0),
        points[i][:, 2].max(),
        points[j][:, 2].max(),
        np.ptp(along),
        np.ptp(side),
        nose,
        impact,
        abs(impact),
        span,
        nose - along.min(),
        np.sin(2 * angle),
        np.cos(2 * angle),
        np.ptp(along) / m["length"],
        m["forecast"] / m["length"],
        dist(w.park[arm, :2], m["start"]),
        m["score"],
    ]


def rule(m):
    # Prefer a centered stroke with enough clearance, then penalize excess travel.
    return (
        min(m["forecast"], 0.05)
        - 0.18 * m["length"]
        - abs(m["offset"])
        - 0.02 * m["risk"]
    )


def travel(w, m):
    arm = int(m["start"][0] > 0)

    def ticks(a, b):
        via = [a, *around(a, b, BASES[arm]), b]
        return sum(max(10, ceil(dist(x, y) / 0.01)) for x, y in zip(via, via[1:]))

    return 0.04 * (
        ticks(w.pose[arm, :2], m["start"]) + ticks(m["end"], w.park[arm, :2])
    )


def prioritize(w, points, moves, mode):
    if not moves or mode == "legacy":
        return moves
    times = np.array([travel(w, m) for m in moves])
    if mode == "rule":
        if w.motion in ("rule_tuned", "rule_height"):
            moves = [dict(m, ticks=14) for m in moves]
        values = np.array([rule(m) for m in moves]) - 0.004 * times
        return [moves[k] for k in np.argsort(-values)]
    x = np.array([features(w, points, m) for m in moves])
    legacy = score(x, load_model(WEIGHTS))
    if CONTACT.exists() and w.motion == "learned":
        # Predict joint return for each point, stroke length and duration.
        durations = np.array([14, 25, 40])
        duration = np.tile(durations, len(x))
        z = np.column_stack(
            (np.repeat(x, 3, axis=0), duration, np.repeat(x[:, 1], 3) / duration)
        )
        expected = score(z, load_model(CONTACT)).reshape(-1, 3)
        best = expected.argmax(axis=1)
        moves = [dict(m, ticks=int(durations[t])) for m, t in zip(moves, best)]
        values = 0.55 * expected.max(axis=1) + 0.45 * (
            np.minimum(legacy, 1.0) - 0.055 * times
        )
    else:
        values = np.minimum(legacy, 1.0) - 0.055 * times
    return [dict(moves[k], value=float(values[k])) for k in np.argsort(-values)]
