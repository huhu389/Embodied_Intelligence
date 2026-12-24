"""Loose occluders, wrist visibility and repeatable exogenous perturbations."""

from math import atan2, dist
import numpy as np
import mujoco as mj

from .rotary import reachable


def cover_items(w):
    from .scanner import label_center

    cards = []
    for i, o in enumerate(w.items):
        if not o.get("covered"):
            continue
        p = label_center(w, i)
        q = w.objects[i]
        # Drop onto the highest intersecting surface. Allow multiple loose
        # occluders on a stack. No equipment ID is encoded in the card.
        top = max(
            t[2] + w.items[j]["h"] / 2000
            for j, t in enumerate(w.objects)
            if dist(p, t[:2]) < w.radius(j) / 1000 + 0.021
        )
        for card in cards:
            if dist(p, card["pose"][:2]) < 0.047:
                top = max(top, card["pose"][2] + 0.011)
        a = atan2(q[6], q[3])
        cards.append(
            dict(
                covered=True,
                family="cover",
                shape="box",
                name="cover-" + o["name"],
                x=p[0] * 1000,
                y=p[1] * 1000,
                yaw=np.degrees(2 * a),
                w=36,
                d=21,
                h=22,
                mass=20,
                mu=0.85,
                pose=[*p, top + 0.012, np.cos(a), 0, 0, np.sin(a)],
                solids=[["box", 36, 21, 22, 0, 0, 11, "#efa535", 0]],
            )
        )
    return cards


def above(w, i, shift=0.0):
    """Ray sample across the printed line, excluding the hand and target itself."""
    from .scanner import label_center

    q = w.objects[i]
    a = 2 * atan2(q[6], q[3])
    axis = np.array([np.cos(a), np.sin(a)])
    p = label_center(w, i) + shift * np.array([-axis[1], axis[0]])
    top = q[2] + w.items[i]["h"] / 2000
    hit = np.zeros(1, dtype=np.int32)
    groups = np.array([1, 0, 1, 1, 1, 1], dtype=np.uint8)
    body = w.model.body(f"E{i + 1}").id
    half = min(0.015, w.items[i]["w"] * 0.00031)
    for u in np.linspace(-half, half, 9):
        origin = np.array([*(p + u * axis), top + 0.001])
        depth = mj.mj_ray(
            w.model, w.d, origin, np.array([0.0, 0.0, 1.0]), groups, 1, body, hit
        )
        if 0 <= depth < 0.19:
            return int(w.model.geom_bodyid[hit[0]])
    return None


def buffer(w, i):
    """A free spot off the scan queue, clear of the sliding racks and relays."""
    p = w.objects[i, :2]
    side = 1 if p[0] > 0 else -1
    choices = [
        (x * side, y, 0)
        for x in (900, 760, 620, 430, 230)
        for y in (-274, 274, -145, 145)
    ]
    valid = [
        v
        for v in choices
        if reachable(int(side > 0), np.array(v[:2]) / 1000)
        and all(
            dist(q[:2] * 1000, v[:2]) > w.radius(k) + w.radius(i) + 36
            for k, q in enumerate(w.objects)
        )
    ]
    if not valid:
        raise ValueError("暂存区没有安全空位")
    return min(valid, key=lambda v: dist(p * 1000, v[:2]))


def randomize(w, seed):
    """Change only the physics engine. Object metadata retain nominal friction."""
    rng = np.random.default_rng(seed)
    for i, o in enumerate(w.items):
        if o["family"] == "cover":
            continue
        b = w.model.body(f"E{i + 1}")
        mu = rng.uniform(0.17, 1.12)
        w.model.geom_friction[b.geomadr[0] : b.geomadr[0] + b.geomnum[0], 0] = mu
    w.hidden_friction = True


def disturb(w, i, kind):
    events = getattr(w, "disturbances", {})
    impulse = events.pop((i, kind), None)
    if impulse is not None:
        w.d.qvel[12 + 6 * i : 14 + 6 * i] += impulse
        w.count_event("impulses")
