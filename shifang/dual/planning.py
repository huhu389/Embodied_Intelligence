"""Compute feasible grasp poses and rank pushes without advancing the simulation."""

import numpy as np

from shifang.physics.clutter import PROPS, observe
from shifang.push.clearance import predict as collision
from shifang.push.model import PUBLISHED
from shifang.push.planner import candidates, rank


def scan(world, shape):
    # Tagged simulator poses for grasp alignment, visible point cloud for risk.
    depth, points, ids = observe(world)
    safe = {}
    blocked = []
    for i, q in enumerate(world.objects[:3]):
        if (
            depth[i] is None
            or not (0.018 < q[2] < 0.032)
            or 1 - 2 * (q[4] ** 2 + q[5] ** 2) < 0.95
        ):
            continue
        xy = q[:2].copy()
        if np.any(abs(xy) > [0.365, 0.26]):
            continue
        angle = 2 * np.arctan2(q[6], q[3]) if shape == "box" else 0
        # Plan in the gripper's local coordinate system.
        choices = [(angle + np.pi / 2) % np.pi - np.pi / 2]
        if shape == "cup":
            choices.extend([np.pi / 2, np.pi / 4, -np.pi / 4])
        for yaw in choices:
            c, s = np.cos(yaw), np.sin(yaw)
            cloud = (points[ids != i, :2] - xy) @ np.array([[c, -s], [s, c]])
            if not collision(np.zeros(2), cloud)[1]:
                safe[i] = (*xy, yaw)
                break
        else:
            blocked.append(i)
    return safe, blocked, depth, points, ids


def select_push(targets, depth, points, ids, previous):
    moves = [
        m
        for m in candidates(points, ids, depth, targets, previous)
        if m["body"] >= 3
        and max(abs(m["start"][0]), abs(m["end"][0])) < 0.37
        and max(abs(m["start"][1]), abs(m["end"][1])) < 0.26
    ]
    if not moves:
        return None
    _, scores = rank(points, ids, depth, moves, PUBLISHED)
    return moves[int(scores.argmax())]


def item_pose(world, i):
    # Align the closing axis to the short side of the current object.
    x, y, z, w, qx, qy, qz = world.objects[i]
    if abs(x) > 0.375 or abs(y) > 0.265 or z < 0 or 1 - 2 * (qx * qx + qy * qy) < 0.95:
        return None
    _, kind, (width, depth, _), _ = PROPS[i - 3]
    yaw = 0.0
    if kind == "box":
        yaw = 2 * np.arctan2(qz, w) + (np.pi / 2 if width > depth else 0)
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    return x, y, yaw
