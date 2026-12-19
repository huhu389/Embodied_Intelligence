"""Dynamic tabletop, segmented depth sensor and bounded planar mouse force."""

from math import cos, dist, hypot, pi, sin
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

# Name, primitive, full dimensions in metres, mass in kg. Order matches rig.js.
PROPS = (
    ("笔记本", "box", (0.123, 0.085, 0.017), 0.215),
    ("胶带", "cylinder", (0.067, 0.067, 0.031), 0.115),
    ("收纳盒", "box", (0.087, 0.058, 0.043), 0.170),
    ("记号笔", "box", (0.123, 0.019, 0.018), 0.042),
    ("便签", "box", (0.068, 0.068, 0.021), 0.091),
    ("密封罐", "cylinder", (0.057, 0.057, 0.081), 0.202),
    ("橡皮", "box", (0.048, 0.028, 0.018), 0.058),
    ("样品罐", "cylinder", (0.049, 0.049, 0.040), 0.120),
)


def insert_props(world, count):
    for i, (_, kind, (w, d, h), mass) in enumerate(PROPS[:count]):
        body = ET.SubElement(world, "body", name=f"prop{i}")
        ET.SubElement(body, "freejoint")
        sizes = (w / 2, h / 2) if kind == "cylinder" else (w / 2, d / 2, h / 2)
        ET.SubElement(
            body,
            "geom",
            type=kind,
            size=" ".join(map(str, sizes)),
            mass=str(mass),
            friction=".81 .003 .001",
            priority="1",
            condim="6",
        )


def arrangement(seed, count):
    rng = np.random.default_rng(seed)
    placed = []
    for i in range(3 + count):
        if i < 3:
            radius, h = 0.039, 0.05
        else:
            _, kind, (w, d, h), _ = PROPS[i - 3]
            radius = w / 2 if kind == "cylinder" else hypot(w, d) / 2
        for _ in range(2000):
            xy = rng.uniform(
                [-0.393 + radius, -0.29 + radius], [0.393 - radius, 0.27 - radius]
            )
            if dist(xy, (0, -0.205)) < 0.095 + radius:
                continue
            if i < 3 and (abs(xy[0]) > 0.309 or abs(xy[1]) > 0.191):
                continue
            if all(
                dist(xy, other) > radius + r + (0.028 if j < 3 else 0.004)
                for j, (other, r) in enumerate(placed)
            ):
                break
        else:
            raise ValueError("布置空间不足，请更换布局种子")
        placed.append((xy, radius))
        a = rng.uniform(-pi, pi) if i >= 3 else rng.uniform(-0.095, 0.095)
        yield [*xy, h / 2, cos(a / 2), 0, 0, sin(a / 2)]


def camera_grid():
    x, y = np.meshgrid(np.arange(-94, 95) * 0.005, np.arange(-72, 73) * 0.005)
    ray = np.stack([x, y, -np.ones_like(x)], axis=-1).reshape(-1, 3)
    return ray / np.linalg.norm(ray, axis=1, keepdims=True)


RAYS = camera_grid()


def observe(rig):
    # Synthetic instance masks from visible ray hits, with known A/B/C tags.
    # No object centre, mass or friction is read from the state vector.
    origin = np.array([0.0, 0.0, 1.0])
    ids = np.empty(len(RAYS), np.int32)
    depths = np.empty(len(RAYS))
    mj.mj_multiRay(
        rig.model,
        rig.d,
        origin,
        RAYS.ravel(),
        np.array([1, 0, 0, 0, 0, 0], np.uint8),
        True,
        -1,
        ids,
        depths,
        len(ids),
        2.0,
    )
    keep = (ids >= 0) & (depths > 0)
    pts = origin + RAYS[keep] * depths[keep, None]
    obj = rig.model.geom_bodyid[ids[keep]] - rig.first_body
    valid = (obj >= 0) & (pts[:, 2] > 0.006)
    pts = pts[valid]
    obj = obj[valid]
    pts[:, :2] += rig.offset
    seen = []
    for i in range(3):
        surface = pts[obj == i]
        if len(surface) < 28:
            seen.append(None)
            continue
        top = np.percentile(surface[:, 2], 90)
        face = surface[surface[:, 2] > top - 0.0025]
        if len(face) < 25:
            seen.append(None)
            continue
        xy = face[:, :2].mean(axis=0) + rig.instrument.normal(0, 0.0005 * rig.errors, 2)
        seen.append((*map(float, xy), rig.depth(float(top))))
    return seen, pts, obj


def pull(rig, i, xy, release, offset=6):
    """Damped, speed-limited XY handle near the base of the object."""
    body = rig.first_body + i
    m = rig.model.body_mass[body]
    pos = rig.d.qpos[offset + 7 * i : offset + 2 + 7 * i]
    vel = rig.d.qvel[offset + 6 * i : offset + 2 + 6 * i]
    wrench = rig.d.xfrc_applied[body]
    f = wrench[:2]
    # Coulomb friction is resolved by the solver. Limit force and speed even
    # for a very distant cursor or an immovable neighbour.
    try:
        for _ in range(min(1020, 65 + int(dist(pos, xy) / 0.00064)) if release else 44):
            delta = np.asarray(xy) - pos
            desired = delta * min(60, 0.38 / max(1e-8, np.linalg.norm(delta)))
            acc = 160 * (desired - vel)
            f[:] = m * acc * min(1, 19 / max(1e-8, np.linalg.norm(acc)))
            lever = min(0.030, max(0, rig.d.qpos[offset + 2 + 7 * i] - 0.009))
            wrench[3:5] = (lever * f[1], -lever * f[0])
            # A soft grasp around the sides damps tipping without resetting rotation.
            rot = rig.d.xmat[body].reshape(3, 3)
            omega = rot @ rig.d.qvel[offset + 3 + 6 * i : offset + 6 + 6 * i]
            if rot[2, 2] > 0.72:
                wrench[3:5] += m * (
                    np.array([rot[1, 2], -rot[0, 2]]) * 1.8 - 0.042 * omega[:2]
                )
            mj.mj_step(rig.model, rig.d)
    finally:
        wrench[:] = 0
    if release:
        mj.mj_step(rig.model, rig.d, nstep=70)
