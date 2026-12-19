"""MuJoCo test fixture. The controller receives sensors, never a model handle."""

from math import dist
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from shifang.paths import ARM_XML
from shifang.physics.clutter import arrangement, insert_props
from shifang.physics.sim import HIGH, OPEN, Arm, ik

STATIONS = ((-0.215, 0.006), (0.0, 0.006), (0.215, 0.006))
TRAY = (0.0, -0.205)
TARE = 90
GRIPS = (0.0275, 0.012, 0.024, 0.019)
LEVELS = (0, 2, 3, 1)  # ordered from lightest to strongest; keep legacy indices
LIFT = 0.022


def fixture(loads, friction, shape, items=-1):
    root = ET.fromstring(ARM_XML.read_text())
    world = root.find("worldbody")
    world.remove(world.find("body[@name='block']"))
    for geom in world.find("body[@name='upper']").iter("geom"):
        geom.set("group", "1")
    for i, (payload, mu) in enumerate(zip(loads, friction)):
        body = ET.SubElement(world, "body", name=f"sample{i}")
        ET.SubElement(body, "freejoint")
        cup = shape == "cup"
        ET.SubElement(
            body,
            "geom",
            type="cylinder" if cup else "box",
            size=".025 .025" if cup else ".025 .028 .025",
            priority="1",
            mass=str((TARE + payload) / 1000),
            condim="6",
            friction=f"{mu} .012 .003",
        )
    if items > 0:
        insert_props(world, items)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class Rig(Arm):
    def __init__(
        self,
        loads,
        friction,
        shape,
        seed,
        noise,
        errors=0,
        items=-1,
        layout_seed=42,
        staged=None,
    ):
        self.model = fixture(loads, friction, shape, items)
        self.first_body = self.model.body("sample0").id
        self.d = mj.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.errors = errors
        self.instrument = np.random.default_rng(seed + 5000000)
        u = self.instrument.uniform
        self.offset = u(-0.0025, 0.0025, 2) * errors
        self.gain = 1 + u(-0.035, 0.035) * errors
        self.bias = u(-0.12, 0.12) * errors
        self.drift = u(-0.012, 0.012) * errors
        self.depth_bias = u(-0.001, 0.001) * errors
        self.gap_error = u(-0.0008, 0.0008) * errors
        self.pose = np.array([0.0, 0.147, HIGH, OPEN])
        self.d.qpos[:6] = self.d.ctrl[:] = ik(*self.pose)
        if staged is not None:
            self.d.qpos[6:] = staged
        elif items >= 0:
            for i, pose in enumerate(arrangement(layout_seed, items)):
                self.d.qpos[6 + 7 * i : 13 + 7 * i] = pose
        else:
            for i, xy in enumerate(STATIONS):
                self.d.qpos[6 + 7 * i : 13 + 7 * i] = [*xy, 0.025, 1.0, 0, 0, 0]
        mj.mj_step(self.model, self.d, nstep=120)
        self.tare = 0.0

    def scan(self, center):
        # 49 x 49 local depth image, a pinhole at z=1 m. Robot links masked.
        grid = np.arange(-24, 25) * 0.0019
        xx, yy = np.meshgrid(grid, -grid)
        dirs = np.stack((xx, yy, -np.ones_like(xx)), axis=-1).reshape(-1, 3)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        depth = np.empty(len(dirs))
        origin = np.array([*center, 1.0])
        mj.mj_multiRay(
            self.model,
            self.d,
            origin,
            dirs.ravel(),
            np.array([1, 0, 0, 0, 0, 0], np.uint8),
            True,
            -1,
            np.empty(len(dirs), np.int32),
            depth,
            len(dirs),
            2.0,
        )
        pts = origin + depth[:, None] * dirs
        surface = pts[(depth > 0) & (pts[:, 2] > 0.012)]
        if len(surface) < 60:
            return None
        x, y = np.mean(surface[:, :2], axis=0)
        if self.errors:
            x, y = (
                np.array([x, y])
                + self.offset
                + self.instrument.normal(0, 0.0005 * self.errors, 2)
            )
        return float(x), float(y), self.depth(float(np.median(surface[:, 2])))

    def depth(self, z):
        if not self.errors:
            return z
        step = 0.001 * self.errors
        return (
            round((z + self.depth_bias + self.instrument.normal(0, step * 0.8)) / step)
            * step
        )

    def height(self, xy):
        length = mj.mj_ray(
            self.model,
            self.d,
            np.array([*xy, 1.0]),
            np.array([0.0, 0.0, -1.0]),
            np.array([1, 0, 0, 0, 0, 0], np.uint8),
            True,
            -1,
            np.empty(1, np.int32),
        )
        return self.depth(1 - length) if length > 0 else 0.0

    def move(self, xy, z, gap, n):
        start = self.pose.copy()
        delta = np.array([*xy, z, gap]) - start
        # Interpolate the servo target at 100 Hz; log at 25 Hz.
        for k in range(1, n * 4 + 1):
            t = k / (n * 4)
            self.pose = start + delta * t * t * (3 - 2 * t)
            self.d.ctrl[:] = ik(*self.pose)
            self.d.ctrl[4:6] += self.gap_error
            mj.mj_step(self.model, self.d, nstep=5)
            if k % 4 == 0:
                yield float(
                    self.d.actuator_force[3] * self.gain
                    + self.bias
                    + self.drift * self.d.time
                    + self.rng.normal(0, self.noise)
                )

    def travel(self, xy):
        yield from self.move(
            xy, HIGH, self.pose[3], max(26, int(dist(self.pose[:2], xy) * 130))
        )
        yield from self.move(xy, HIGH, self.pose[3], 8)

    def verify_delivery(self):
        top = self.scan(TRAY)
        return (
            top is not None
            and dist(top[:2], TRAY) < 0.032
            and abs(top[2] - 0.05) < 0.006
        )

    def delivered_id(self):
        # Evaluation only; this information is not available to the policy.
        return next(
            (
                i
                for i in range(3)
                if dist(self.d.qpos[6 + 7 * i : 8 + 7 * i], TRAY) < 0.032
            ),
            None,
        )
