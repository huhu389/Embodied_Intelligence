"""Choose a short closed-finger push from the current segmented depth cloud."""

from math import dist
import numpy as np

from clearance import predict, occupancy, weights
from probe_world import TRAY

# Bounds include a margin for sensor and servo error, in metres.
TIP = np.array([0.018, 0.027])
EDGE = np.array([0.398, 0.298])
OUT = np.array([0.070, 0.045])
MAX_PUSHES = 6


def center(points):
    return (points.min(0) + points.max(0)) / 2


def sweep_clear(points, start, end, margin):
    # Test a swept axis-aligned rectangle against the other visible surfaces.
    low = np.minimum(start, end) - margin
    high = np.maximum(start, end) + margin
    return not np.any(np.all((points >= low) & (points <= high), axis=1))


def plan(pts, ids, depth, targets, history):
    """Enumerate directions, reject occupied sweeps, score predicted new masks.
    targets contains A/B/C indices or -1 for a blocked delivery area.
    """
    if len(history) >= MAX_PUSHES:
        return None
    w, _, _ = weights()
    clouds = {int(j): pts[ids == j, :2] for j in np.unique(ids)}
    best = None
    for i in targets:
        if i != -1 and depth[i] is None:
            continue
        goal = np.asarray(TRAY if i == -1 else depth[i][:2])
        for j, cloud in clouds.items():
            if j == i or len(cloud) < 6:
                continue
            if i == -1:
                contribution = (
                    10 if np.any(np.all(abs(cloud - goal) < OUT, axis=1)) else 0
                )
            else:
                contribution = float(occupancy(goal, cloud) @ w)
            if contribution <= 0:
                continue
            previous = [r for r in history if r["body"] == j and r["target"] == i]
            if len(previous) >= 3:
                continue
            others = pts[ids != j, :2]
            mid = center(cloud)
            extent = (cloud.max(0) - cloud.min(0)) / 2
            for axis in [0, 1]:
                for sign in (-1, 1):
                    direction = np.eye(2)[axis] * sign
                    if any(r["direction"] == direction.tolist() for r in previous):
                        continue
                    if np.dot(direction, mid - goal) < -0.009:
                        continue
                    # Place the closed fingers just behind the object. Avoid
                    # inserting them between touching bodies.
                    contact = mid - direction * (extent[axis] + TIP[axis] - 0.005)
                    for offset in [0.0, -0.014, 0.014, -0.024, 0.024]:
                        if abs(offset) > extent[1 - axis] * 0.6 + 0.01:
                            continue
                        side = np.eye(2)[1 - axis] * offset
                        start = contact - direction * 0.012 + side
                        if np.any(abs(start) > EDGE):
                            continue
                        for length in (0.055, 0.085, 0.115, 0.145):
                            shift = direction * length
                            finish = contact + shift + side
                            if np.any(abs(mid + shift) + extent > EDGE):
                                break
                            if (
                                max(dist(start, (0, 0.4)), dist(finish, (0, 0.4)))
                                > 0.752
                            ):
                                break
                            if not sweep_clear(others, start, finish, TIP):
                                break
                            # Permit touching objects to separate. Ignore neighbours
                            # behind the rear face during the outward sweep.
                            front = others[(others - mid) @ direction > 0]
                            if not sweep_clear(front, mid, mid + shift, extent + 0.003):
                                break
                            moved = cloud + shift
                            if np.any(np.all(abs(moved - TRAY) < OUT + 0.008, axis=1)):
                                continue
                            if i != -1:
                                if np.any(
                                    np.all(abs(moved - goal) < [0.076, 0.041], axis=1)
                                ):
                                    continue
                                risk, _ = predict(
                                    goal,
                                    np.vstack(
                                        [pts[(ids != j) & (ids != i), :2], moved]
                                    ),
                                )
                            else:
                                risk = 0.0
                            if any(
                                k != i
                                and k != j
                                and p
                                and np.any(
                                    np.all(abs(moved - p[:2]) < [0.072, 0.032], axis=1)
                                )
                                for k, p in enumerate(depth)
                            ):
                                continue
                            score = (
                                4 * (1 - risk)
                                + min(4, contribution)
                                - length * 10
                                - abs(offset) * 55
                                - 2 * len(previous)
                            )
                            # Prefer clearing clutter over moving another sample.
                            if j < 3:
                                score -= 6
                            if best is None or score > best["score"]:
                                best = dict(
                                    body=j,
                                    target=i,
                                    score=float(score),
                                    direction=direction.tolist(),
                                    start=start.tolist(),
                                    end=finish.tolist(),
                                    before=mid.tolist(),
                                )
                            break
    return best
