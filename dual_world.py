"""Two independently actuated SCARAs on one MuJoCo table (SI units)."""

from copy import deepcopy
from math import dist
from pathlib import Path
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from clutter import PROPS, insert_props
from sim import ik

BASE = 0.26
DT = 0.04
HOME = np.array([[-0.087, -0.015, 0.14, 0.007], [0.087, -0.015, 0.14, 0.007]])
BLOCKERS = [4, 10]  # tape, small jar
PROTECTED = [i for i in range(11) if i not in BLOCKERS]
RADIUS = 0.128
LOWER = np.array([-0.375, -0.265, 0.026, 0.007])
UPPER = np.array([0.375, 0.265, 0.18, 0.053])


def build_model(mu):
    root = ET.fromstring(Path(__file__).with_name("arm.xml").read_text())
    world = root.find("worldbody")
    world.remove(world.find("body[@name='block']"))
    arm = world.find("body")
    world.remove(arm)
    actuators = root.find("actuator")
    motors = list(actuators)
    actuators.clear()
    for name, sign, bit, other in [("L", -1, 2, 4), ("R", 1, 4, 2)]:
        branch = deepcopy(arm)
        branch.set("pos", f"{sign * BASE} .4 .32")
        for node in branch.iter():
            if node.get("name"):
                node.set("name", name + node.get("name"))
            if node.tag == "geom":
                # Arm links collide with the opposite arm. Fingers also touch
                # the table and all free bodies. Exclude the arm's own links.
                finger = node.get("name", "").startswith(name + "finger")
                node.set("contype", str(bit))
                node.set("conaffinity", str(other + int(finger)))
        world.append(branch)
        for a in motors:
            motor = deepcopy(a)
            motor.set("joint", name + a.get("joint"))
            actuators.append(motor)
    for i in range(3):
        body = ET.SubElement(world, "body", name=f"cup{i}")
        ET.SubElement(body, "freejoint")
        ET.SubElement(
            body, "geom", type="cylinder", size=".025 .025", mass=".19", condim="6"
        )
    insert_props(world, 8)
    for index in BLOCKERS:
        world.find(f"body[@name='prop{index - 3}']/geom").set(
            "friction", f"{mu} .003 .001"
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def control(pose):
    q = np.array(
        [ik(x - sign * BASE, y, z, g) for sign, (x, y, z, g) in zip((-1, 1), pose)]
    )
    # Choose opposite elbow branches so the upper arms fold outwards.
    q[1, 0] += q[1, 1]
    q[1, 1] *= -1
    q[1, 2] = -q[1, 0] - q[1, 1]
    return q.ravel()


class DualWorld:
    def __init__(self, seed, mu):
        if (
            type(seed) is not int
            or not 0 <= seed <= 999999
            or type(mu) not in (int, float)
            or not 0.35 <= mu <= 1.5
        ):
            raise ValueError("请检查场景编号和摩擦系数")
        self.seed = seed
        self.mu = mu
        self.model = build_model(mu)
        self.d = mj.MjData(self.model)
        self.pose = HOME.copy()
        self.d.qpos[:12] = self.d.ctrl[:] = control(self.pose)
        rng = np.random.default_rng(seed)
        shifts = (
            rng.uniform([-0.035, -0.045], [0.035, 0.045], (2, 2))
            if seed
            else np.zeros((2, 2))
        )
        anchors = np.array([[-0.18, -0.015], [0.18, -0.015]]) + shifts
        places = [
            anchors[0] + [0, 0.085],
            anchors[1] + [0, 0.085],
            [0, 0.165],
            [-0.281, 0.216],
            anchors[0],
            [0.29, 0.216],
            [-0.255, -0.213],
            [0.245, -0.215],
            [0.357, -0.128],
            [-0.364, -0.105],
            anchors[1],
        ]
        for i, xy in enumerate(places):
            h = 0.05 if i < 3 else PROPS[i - 3][2][2]
            self.objects[i] = [*xy, h / 2, 1, 0, 0, 0]
        mj.mj_step(self.model, self.d, nstep=100)
        self.initial = self.objects.copy()
        self.anchors = self.initial[BLOCKERS, :2].copy()
        self.hands = [self.model.body(name + "hand").id for name in "LR"]
        self.fingers = [
            {self.model.geom(name + "finger" + side).id for side in "LR"}
            for name in "LR"
        ]
        self.samples = []
        self.damage = False
        self.record()

    @property
    def objects(self):
        return self.d.qpos[12:].reshape(-1, 7)

    def measured(self):
        return np.column_stack(
            (self.d.xpos[self.hands], self.d.qpos[:12].reshape(2, 6)[:, 4:6].mean(1))
        )

    def record(self):
        contacts = [False, False]
        for contact in self.d.contact:
            for i, fingers in enumerate(self.fingers):
                if contact.geom1 in fingers or contact.geom2 in fingers:
                    contacts[i] = True
        self.samples.append(
            dict(
                t=round(len(self.samples) * DT, 3),
                command=self.pose.round(6).tolist(),
                hands=self.measured().round(6).tolist(),
                contact=contacts,
                frame=self.d.qpos.round(6).tolist(),
            )
        )
        q = self.objects
        if (
            np.any(abs(q[:, :2]) > [0.398, 0.30])
            or np.any(q[:, 2] < 0)
            or np.any(1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2) < 0.85)
            or np.max(
                np.linalg.norm(q[PROTECTED, :2] - self.initial[PROTECTED, :2], axis=1)
            )
            > 0.012
        ):
            self.damage = True

    def step(self, target):
        target = np.asarray(target, dtype=float)
        if target.shape != (2, 4) or not np.isfinite(target).all():
            raise ValueError("双臂目标必须为两组有限的 X、Y、Z 和夹爪开度")
        target = np.clip(target, LOWER, UPPER)
        delta = target - self.pose
        delta[:, :2] *= np.minimum(
            1, 0.008 / np.linalg.norm(delta[:, :2], axis=1).clip(1e-9)
        )[:, None]
        delta[:, 2:] = np.clip(delta[:, 2:], [-0.006, -0.003], [0.006, 0.003])
        new = self.pose + delta
        limited = False
        # Reserve space for both wrist housings even at different heights.
        if new[1, 0] - new[0, 0] < 0.14 or any(
            dist(p[:2], (sign * BASE, 0.4)) > 0.754 for p, sign in zip(new, (-1, 1))
        ):
            new[:, :2] = self.pose[:, :2]
            limited = True
        for f in (0.25, 0.5, 0.75, 1):
            self.d.ctrl[:] = control(self.pose + (new - self.pose) * f)
            mj.mj_step(self.model, self.d, nstep=5)
        self.pose = new
        self.record()
        return limited

    def result(self):
        q = self.objects
        zones = self.initial[:2, :2]
        # Both objects must vacate both zones and rest on the table.
        gap = np.linalg.norm(q[BLOCKERS, None, :2] - zones[None, :, :], axis=2).min(0)
        clear = gap >= RADIUS
        settled = bool(
            np.all(abs(q[BLOCKERS, 2] - self.initial[BLOCKERS, 2]) < 0.003)
            and np.max(abs(self.d.qvel[12:].reshape(-1, 6)[BLOCKERS, :3])) < 0.018
        )
        return dict(
            clear=clear.tolist(),
            distances_mm=(gap * 1000).round(1).tolist(),
            damage=bool(self.damage),
            settled=settled,
            success=bool(np.all(clear) and settled and not self.damage),
        )
