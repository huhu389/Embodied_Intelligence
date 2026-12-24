"""Rank feasible separating strokes with the project's learned push values."""

from itertools import combinations
from math import dist
import copy

import mujoco as mj
import numpy as np

from shifang.push.clearance import predict
from shifang.push.planner import rank
from .gear_world import STATIONS, SHIFT
from .rotary import BASES, clearance, reachable
from .push_policy import prioritize


def cloud(w, i):
    """5 mm height samples from actual collision pieces, preserving holes."""
    samples = {}
    body = w.model.body(f"E{i + 1}")
    for k in range(body.geomadr[0], body.geomadr[0] + body.geomnum[0]):
        a, b, h = w.model.geom_size[k]
        cyl = w.model.geom_type[k] == mj.mjtGeom.mjGEOM_CYLINDER
        if cyl:
            b, h = a, b
        x, y = np.mgrid[-a : a + 0.001 : 0.005, -b : b + 0.001 : 0.005].reshape(2, -1)
        p = np.column_stack((x, y, np.full_like(x, h)))
        if cyl:
            p = p[x * x + y * y <= a * a]
        for pt in p @ w.d.geom_xmat[k].reshape(3, 3).T + w.d.geom_xpos[k]:
            key = tuple(np.rint(pt[:2] / 0.005))
            if key not in samples or pt[2] > samples[key][2]:
                samples[key] = pt
    return np.array(list(samples.values()))


def gap(w, i, j):
    a, b = w.model.body(f"E{i + 1}"), w.model.body(f"E{j + 1}")
    best = 0.12
    for m in range(a.geomadr[0], a.geomadr[0] + a.geomnum[0]):
        for n in range(b.geomadr[0], b.geomadr[0] + b.geomnum[0]):
            best = min(best, mj.mj_geomDistance(w.model, w.d, m, n, best, None))
            if best <= 0:
                return 0.0
    return float(best)


def blockers(w, ids):
    """A supporting item must wait until its load has been removed."""
    bodies = {w.model.body(f"E{i + 1}").id: i for i in ids}
    pinned = set()
    for contact in w.d.contact:
        i, j = [
            bodies.get(w.model.geom_bodyid[k]) for k in (contact.geom1, contact.geom2)
        ]
        if i is not None and j is not None and abs(contact.frame[2]) > 0.5:
            pinned.add(i if w.objects[i, 2] < w.objects[j, 2] else j)
    return pinned


def on_floor(w, i):
    return w.objects[i, 2] - w.items[i]["h"] / 2000 < 0.005


def neighbours(w, ids):
    return sorted(
        (gap(w, i, j), i, j)
        for i, j in combinations(ids, 2)
        if dist(w.objects[i, :2], w.objects[j, :2]) < 0.13
        and on_floor(w, i)
        and on_floor(w, j)
    )


def no_rack(p, extent):
    return not any(
        np.all(np.abs(p - np.array(STATIONS[f][:2]) / 1000) < [0.061, 0.069] + extent)
        for f in SHIFT
    )


def options(w, i, j, points, allpoints, ids, path):
    moves = []
    for obj, target in [(i, j), (j, i)]:
        pts = points[obj][:, :2]
        mid = w.objects[obj, :2]
        goal = w.objects[target, :2]
        # Long pairs can slide tangentially without opening a finger-width gap.
        # Sample the translated silhouettes before spending a physics rollout.
        relative = (points[target][:, None, :2] - pts).reshape(-1, 2)
        lengths = (0.055, 0.075, 0.095, 0.115, 0.13)
        others = allpoints[ids != obj + 3, :2]
        extent = np.max(abs(pts - mid), axis=0)
        for direction in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            d = np.array(direction)
            if d @ (mid - goal) < -0.025:
                continue
            axis = int(abs(d[1]))
            tip = np.array([0.013, 0.022])
            normal = np.array([-d[1], d[0]])
            forecast = {
                length: np.sqrt(np.min(np.sum((relative - d * length) ** 2, axis=1)))
                for length in lengths
            }
            usable = [length for length in lengths if forecast[length] > 0.022]
            # Approach the exposed side or corner tangentially when two bodies touch.
            for offset in (0.0, -0.009, 0.009):
                contact = mid + normal * offset - d * (extent[axis] + tip[axis])
                start = contact - d * 0.006
                for length in usable:
                    end = contact + d * length
                    final = mid + d * length
                    if dist(final, goal) < dist(mid, goal) + 0.016:
                        continue
                    if np.any(abs(final) > [0.9, 0.48]) or np.any(
                        np.maximum(abs(start), abs(end)) > [0.94, 0.52]
                    ):
                        continue
                    arm = int(start[0] > 0)
                    if (
                        not reachable(arm, start)
                        or not reachable(arm, end)
                        or clearance(start, end, BASES[arm]) < 0.166
                        or min(dist(final, c) for c in BASES) < 0.19
                    ):
                        continue
                    low = np.minimum(start, end) - tip - 0.002
                    high = np.maximum(start, end) + tip + 0.002
                    if np.any(np.all((others > low) & (others < high), axis=1)):
                        continue
                    if not all(no_rack(t, tip) for t in (start, end)) or not no_rack(
                        final, extent
                    ):
                        continue
                    if any(
                        k not in (obj, target) and dist(final, w.objects[k, :2]) < 0.085
                        for k in points
                    ):
                        continue
                    risk = predict(goal, pts + d * length)[0]
                    moves.append(
                        dict(
                            body=obj + 3,
                            target=target + 3,
                            direction=list(direction),
                            before=mid.tolist(),
                            start=start,
                            end=end,
                            length=length,
                            offset=offset,
                            risk=risk,
                            forecast=float(forecast[length]),
                        )
                    )
    if not moves:
        return []
    depth = {k + 3: w.objects[k, :3] for k in points}
    scores = (
        rank(allpoints, ids, depth, moves, path)[1] if path else np.zeros(len(moves))
    )
    return [
        dict(moves[n], score=float(scores[n]), count=len(moves))
        for n in np.argsort(-scores)
    ]


def stroke(w, m, short=False):
    x, y = m["start"]
    a = w.arm = int(x > 0)
    if short:
        w.pose[a] = [x, y, 0.066, 0.007]
        w.d.qpos[:12] = w.d.ctrl[:] = w.control(w.pose, w.yaw)
        w.d.qvel[:12] = 0
        mj.mj_forward(w.model, w.d)
    else:
        yield from w.move("推障对位", 10, x=x, y=y, r=0, g=0.007)
    yield from w.move("闭爪下探", 12, z=0.026)
    yield from w.move("接触推离", m.get("ticks", 40), x=m["end"][0], y=m["end"][1])
    yield from w.move("推后复测", 12, z=0.07 if short else w.ceiling)
    if not short:
        yield from w.move("推后复测", 12, x=w.park[a, 0], y=w.park[a, 1], g=0.053)
    w.arm = None


def select(w, eligible, path, mode="learned"):
    pairs = [p for p in neighbours(w, eligible) if p[0] < 0.022]
    if not pairs:
        return None
    points = {k: cloud(w, k) for k in range(len(w.items))}
    pts = np.vstack(list(points.values()))
    ids = np.concatenate([np.full(len(p), k + 3) for k, p in points.items()])
    for before, i, j in pairs:
        ranked = prioritize(
            w,
            points,
            options(w, i, j, points, pts, ids, None if mode == "rule" else path),
            mode,
        )
        attempts = set()
        for m in ranked:
            key = (m["body"], tuple(m["direction"]), m["length"])
            if key in attempts:
                continue
            if len(attempts) >= 6:
                break
            attempts.add(key)
            if preview(w, m, eligible, before):
                return dict(m, gap=before, attempts=len(attempts))
    return None


def preview(w, m, eligible, before):
    # Preview uses nominal material only, never the hidden friction of the test scene.
    test = copy.copy(w)
    if getattr(w, "hidden_friction", False):
        test.model = copy.copy(w.model)
        for k, o in enumerate(w.items):
            b = test.model.body(f"E{k + 1}")
            test.model.geom_friction[b.geomadr[0] : b.geomadr[0] + b.geomnum[0], 0] = o[
                "mu"
            ]
    test.pose = w.pose.copy()
    test.yaw = w.yaw.copy()
    test.d = copy.copy(w.d)
    try:
        for _ in stroke(test, m, True):
            pass
    except ValueError:
        return False
    return passed(w, test, m, eligible, before)


def passed(w, test, m, eligible, before):
    k = m["body"] - 3
    if gap(test, k, m["target"] - 3) < max(0.024, before + 0.013):
        return False
    if any(
        q[4] ** 2 + q[5] ** 2 > 0.015
        or abs(q[2] - w.objects[n, 2]) > 0.005
        or (n != k and dist(q[:2], w.objects[n, :2]) > 0.004)
        for n, q in enumerate(test.objects)
    ):
        return False
    return not any(n != k and gap(test, k, n) < 0.015 for n in eligible)
