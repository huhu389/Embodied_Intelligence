"""Contact dynamics in SI units. One frame advances 40 ms of simulation."""

from pathlib import Path
from math import atan2, acos, dist
import mujoco as mj
import numpy as np

MODEL = mj.MjModel.from_xml_string(Path(__file__).with_name("arm.xml").read_text())
HOME = [0.0, 0.135]
HIGH, LOW, OPEN, SHUT = 0.155, 0.028, 0.054, 0.019


def scene(seed):
    rng = np.random.default_rng(seed)
    if seed >= 20000:
        return [
            [
                sign * rng.uniform(0.28, 0.305),
                rng.choice([-1, 1]) * rng.uniform(0.185, 0.205),
            ]
            for sign in (-1, 1)
        ]
    return [
        [sign * rng.uniform(0.085, 0.275), rng.uniform(-0.18, 0.18)] for sign in (-1, 1)
    ]


def ik(x, y, z, grip):
    dy = y - 0.4
    angle = acos(np.clip((x * x + dy * dy) / (2 * 0.39**2) - 1, -1, 1))
    shoulder = atan2(dy, x) - angle / 2
    return [shoulder, angle, -shoulder - angle, z - 0.38, grip, grip]


class Arm:
    model = MODEL

    def __init__(self, block, goal):
        self.goal = goal
        self.d = mj.MjData(self.model)
        self.pose = np.array([*HOME, HIGH, OPEN])
        self.d.qpos[:6] = self.d.ctrl[:] = ik(*self.pose)
        self.d.qpos[6:8] = block
        mj.mj_forward(self.model, self.d)
        mj.mj_step(self.model, self.d, nstep=100)

    def frame(self):
        return self.d.qpos.round(6).tolist()

    def block(self):
        return self.d.qpos[6:8].tolist()

    def lifted(self):
        return bool(self.d.qpos[8] > 0.09)

    def success(self):
        return bool(
            dist(self.goal, self.block()) <= 0.038
            and 0.018 < self.d.qpos[8] < 0.037
            and np.linalg.norm(self.d.qvel[6:9]) < 0.05
        )

    def segment(self, target, frames):
        start = self.pose.copy()
        delta = np.asarray(target) - start
        for i in range(1, frames + 1):
            t = i / frames
            self.pose = start + delta * t * t * (3 - 2 * t)
            self.d.ctrl[:] = ik(*self.pose)
            mj.mj_step(self.model, self.d, nstep=20)
            yield self.frame()

    def approach(self, xy):
        length = dist(xy, self.pose[:2])
        yield from self.segment([*xy, HIGH, self.pose[3]], max(12, int(length * 68)))
        yield from self.segment(self.pose, 5)

    def interact(self, place):
        xy = self.pose[:2].tolist()
        z = LOW + (0.007 if place else 0)
        grip = OPEN if place else SHUT
        yield from self.segment([*xy, z, self.pose[3]], 16)
        yield from self.segment([*xy, z, grip], 10)
        yield from self.segment([*xy, z, grip], 5)
        yield from self.segment([*xy, HIGH, grip], 18)
        yield from self.segment(self.pose, 6)

    def execute(self, xy, place):
        return [*self.approach(xy), *self.interact(place)]
