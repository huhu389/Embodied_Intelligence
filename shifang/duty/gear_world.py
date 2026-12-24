"""Equipment-specific compound solids and motorized two-level storage."""

from math import sin, cos, pi, dist
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from shifang.dual.world import arm_tree
from .world import mm
from . import grip, tactile
from .obstacles import disturb
from .rotary import BASES, TABLE, RotaryWorld
from .motion import PROFILES, profile_for, trapezoid

STATIONS = {
    f + suffix: (x, y, 14)
    for suffix, y in (("", 435), ("2", -435))
    for f, x in zip("ABCD", (-720, -300, 300, 720))
}
UPPER = 110
SHIFT = {f: (170 if x < 0 else -170) for f, (x, _, _) in STATIONS.items()}
# Keep both delivery positions clear during lower shelf access.
SHIFT.update(B2=-170, C2=170)
STATIONS["OUT"] = (0, -435, 0)


def rack(family, cell):
    return family if cell < 2 else family + "2"


TYPES = {
    "A": ("手铐", "双环手铐", "银白", 48, 98, 20, 265),
    "B": ("催泪喷射器", "辣椒水", "朱红", 43, 43, 70, 130),
    "C": ("U 盘密钥", "身份密钥", "湖蓝", 28, 60, 16, 55),
    "D": ("执法记录仪", "记录仪", "深灰", 51, 74, 43, 170),
}


def solids(family):
    """Both render and contact use these parts. z is measured from the bottom in mm."""
    out = []

    def box(w, d, h, x, y, z, color, angle=0):
        out.append(["box", w, d, h, x, y, z, color, angle])

    def disc(d, h, x, y, z, color):
        out.append(["cylinder", d, d, h, x, y, z, color, 0])

    metal, slate, black = "#bccbd5", "#445362", "#172532"
    if family == "A":
        # Two open centres. Flat lock faces at the inner ends take the grip load.
        for s in (-1, 1):
            for k in range(16):
                a = k * pi / 8
                bottom = 0 if (s, k) in ((1, 4), (-1, 12)) else 1
                box(
                    7.4,
                    8.3,
                    12 - bottom,
                    20 * cos(a),
                    s * 25 + 20 * sin(a),
                    6 + bottom / 2,
                    metal,
                    a,
                )
            for side in (-1, 1):
                box(10, 18, 17, side * 19, s * 13, 9.5, slate)
                disc(4, 1, side * 19, s * 13, 18.5, black)
            box(31, 7, 14, 0, s * 5, 8, metal)
        box(26, 13, 20, 0, 0, 10, slate)
    elif family == "C":
        box(28, 39, 16, 0, -6.5, 8, "#2188b1")
        box(22, 5, 14, 0, -28.5, 7, slate)
        box(16, 16, 7, 0, 21, 8, metal)
        for s in (-1, 1):
            box(3.5, 5, 1, s * 4, 23, 11.6, black)
        disc(6, 1, 0, -19, 16.4, "#5fe1d6")
    elif family == "B":
        disc(43, 54, 0, 0, 27, "#d24f30")
        for z in [4, 43, 49]:
            disc(43.3, 2, 0, 0, z, black)
        disc(34, 6, 0, 0, 57, metal)
        disc(38, 10, 0, 0, 65, black)
        box(12, 10, 7, 0, 15, 66, "#cb4135")
    else:
        box(51, 61, 35, 0, 0, 17.5, black)
        box(42, 74, 32, 0, 0, 16, slate)
        box(44, 64, 3, 0, 0, 36, slate)
        disc(31, 4, 0, 14, 39, black)
        disc(25, 1, 0, 14, 41.5, metal)
        disc(21, 1, 0, 14, 42.5, "#1c3b55")
        disc(5, 1, -4, 17, 43, "#65b1db")
        disc(6, 2, 17, 26, 38, "#ed5c42")
        for k in range(-2, 3):
            box(2, 7, 1, k * 5, -25, 38, black)
    return out


def build(items, places):
    root, world = arm_tree()
    world.find("geom[@name='table']").set(
        "size", mm([1000 * TABLE[0], 1000 * TABLE[1], 20])
    )
    for name, (x, y) in zip("LR", BASES):
        world.find(f"body[@name='{name}upper']").set("pos", f"{x} {y} .32")
        ET.SubElement(
            world,
            "geom",
            name=name + "post",
            type="cylinder",
            size=".085 .143",
            pos=f"{x} {y} .143",
        )

    root.find("option").set("iterations", "15")
    for f in SHIFT:
        x, y, h = places[f]
        ET.SubElement(
            world,
            "geom",
            name="lower" + f,
            type="box",
            size=mm([56, 64, h / 2]),
            pos=mm([x, y, h / 2]),
        )
    for i, o in enumerate(items):
        body = ET.SubElement(world, "body", name=f"E{i + 1}")
        ET.SubElement(body, "freejoint")
        pieces = o["solids"]
        vol = sum(
            a * b * c * (pi / 4 if kind == "cylinder" else 1)
            for kind, a, b, c, *_ in pieces
        )
        for kind, w, d, h, x, y, z, _, angle in pieces:
            cyl = kind == "cylinder"
            size = [w / 2, h / 2] if cyl else [w / 2, d / 2, h / 2]
            ET.SubElement(
                body,
                "geom",
                type=kind,
                size=mm(size),
                pos=mm([x, y, z - o["h"] / 2]),
                euler=f"0 0 {angle}",
                mass=str(o["mass"] * w * d * h * (pi / 4 if cyl else 1) / vol / 1000),
                priority="1",
                condim="6",
                friction=f"{o['mu']} .012 .003",
            )
    for f in SHIFT:
        x, y, _ = places[f]
        tray = ET.SubElement(world, "body", name="rack" + f, pos=mm([x, y, UPPER - 3]))
        ET.SubElement(
            tray, "joint", type="slide", axis="1 0 0", damping="150", frictionloss="8"
        )
        ET.SubElement(
            tray, "geom", name="upper" + f, type="box", size=mm([56, 64, 3]), mass="12"
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class GearWorld(RotaryWorld):
    build_model = staticmethod(build)
    motion = "standard"
    active_profile = 0

    def carry(self, i, point, arm, *, park_after=True):
        self.load = i
        self.return_to_park = park_after
        self.cruise = self.ceiling
        self.action = grip.choose(self, i, point, arm)
        if self.motion in ("learned", "rule_height") and not hasattr(
            self, "training_action"
        ):
            # Shorten the loaded part of the path when the model predicts a
            # direct transfer. Keep full clearance for the turning profiles.
            if not grip.ACTIONS[self.action][3]:
                self.cruise = grip.altitude(self, i, point, arm)
        self.active_profile = (
            4
            if self.items[i]["family"] == "cover"
            or self.motion in ("rule_tuned", "rule_height")
            else profile_for(self.motion, self.items[i]["family"])
        )
        self.adaptive = self.motion in (
            "learned",
            "rule_tuned",
            "rule_height",
        ) or hasattr(self, "training_action")
        self.squeeze = (
            grip.ACTIONS[self.action][1]
            if self.adaptive
            else PROFILES[self.active_profile][1]
        )
        try:
            for attempt in range(3):
                try:
                    yield from super().carry(i, point, arm, park_after=park_after)
                    break
                except ValueError as exc:
                    if (
                        attempt == 2
                        or hasattr(self, "training_action")
                        or not str(exc).startswith(
                            ("试提失败", "转运时滑脱", "重新定位", "落点或姿态")
                        )
                    ):
                        raise
                    self.count_event("regrip")
                    yield from self.move("松爪重定位", 12, g=0.053)
                    yield from self.move("重抓安全回撤", 12, z=self.ceiling)
                    self.action = 2
                    self.adaptive = True
                    self.squeeze = 0.019
        finally:
            self.active_profile = 0
            self.adaptive = False
            self.squeeze = 0.008

    def move(self, phase, n, **axes):
        if phase == "垂直提取":
            axes["z"] = self.cruise
        if phase == "对准物体":
            disturb(self, self.load, "grip")
        blend = self.motion == "learned" and getattr(self, "plan_empty_moves", False)
        if blend:
            a = self.arm
            if (
                phase in ("定位条码", "对准物体", "推障对位")
                and self.pose[a, 2] > 0.239
            ):
                axes["z"] = grip.blend_height(self, (axes["x"], axes["y"]))
            if phase == "收回夹爪" and self.return_to_park:
                axes["z"] = grip.blend_height(self, self.park[a, :2])
            if phase == "回到待机位":
                axes["z"] = self.ceiling
                self.safe_transit = True
                try:
                    yield from super().move(phase, n, **axes)
                finally:
                    self.safe_transit = False
                return
        yield from super().move(phase, n, **axes)

    def count_event(self, key):
        if hasattr(self, "stats"):
            self.stats[key] = self.stats.get(key, 0) + 1

    def transit(self, y, dstx, dsty):
        tactile.replan(self, dstx, dsty)
        disturb(self, self.load, "air")
        if isinstance(self.motion, int):
            yield from super().transit(y, dstx, dsty)
        else:
            self.safe_transit = True
            try:
                yield from grip.transit(self, dstx, dsty)
            finally:
                self.safe_transit = False

    def fractions(self, phase, n, delta):
        ramp, _ = PROFILES[self.active_profile]
        if getattr(self, "adaptive", False):
            ramp, _, speed, _ = grip.ACTIONS[self.action]
            if phase in ("高位转运", "沿夹持方向转运", "绕开立柱", "校正放置方向"):
                delta = delta / speed
            if (
                phase in ("释放", "收回夹爪", "回到待机位")
                and self.motion == "learned"
                and getattr(self, "plan_empty_moves", False)
            ):
                ramp = 0.05
        if ramp:
            yield from trapezoid(phase, n, delta, ramp)
        else:
            yield from super().fractions(phase, n, delta)

    @property
    def objects(self):
        return self.d.qpos[12 : -len(SHIFT)].reshape(-1, 7)

    @property
    def trays(self):
        return dict(zip(SHIFT, (self.d.qpos[-len(SHIFT) :] * 1000).round(2).tolist()))

    def support(self, x, y):
        for f in SHIFT:
            a, b, h = self.places[f]
            if abs(x - a) < 56 and abs(y - b) < 64:
                return h
        return 0

    def shelf(self, f, opened):
        yield from self.shelves([f], opened)

    def shelves(self, stations, opened):
        """Disjoint slides run on one clock. Friction carries each upper item."""
        if not stations:
            return
        if len({STATIONS[f][0] > 0 for f in stations}) != len(stations):
            raise ValueError("同侧托盘须依次移开")
        k = [list(SHIFT).index(f) - len(SHIFT) for f in stations]
        src = self.d.qpos[k]
        dst = np.array([SHIFT[f] / 1000 if opened else 0 for f in stations])
        self.phase = (
            "、".join(stations) + " 架 · " + ("移开上层" if opened else "上层复位")
        )
        if np.max(abs(src - dst)) > 0.0001:
            for t in range(515):
                u = (t + 1) / 515
                delta = src + (dst - src) * u * u * (3 - 2 * u) - self.d.qpos[k]
                self.d.qvel[k] = delta / self.model.opt.timestep
                mj.mj_step(self.model, self.d)
                if t % 20 == 19:
                    yield
            self.d.qvel[k] = 0
            mj.mj_step(self.model, self.d, nstep=60)
        if np.max(abs(self.d.qpos[k] - dst)) > 0.002:
            raise ValueError("滑台未到位，停止下探")
        if opened:
            for f in stations:
                self.check_access(f)

    def check_access(self, f):
        # Half tray width 56 mm, wrist housing radius 71 mm including yaw.
        if abs(self.trays[f]) < 56 + 71 + 5:
            raise ValueError("上层隔板尚未移开，下层通道被遮挡")

    def vacant(self, i, points):
        for p in points:
            if all(
                j == i
                or dist(q[:2] * 1000, p[:2]) > self.radius(i) + self.radius(j) + 5
                for j, q in enumerate(self.objects)
            ):
                return p
        raise ValueError("目标工位或中转点仍有占用")

    def radius(self, i):
        o = self.items[i]
        return o["w"] / 2 if o["family"] == "B" else np.hypot(o["w"], o["d"]) / 2

    def transfer(self, i, zone, *, slot=None):
        if zone == "OUT":
            x, y, z = self.places[zone]
            dst = self.vacant(i, [(x + 90 * (slot or 0), y, z)])
            yield from self.transport(i, dst)
            return
        x, y, z = self.places[zone]
        if slot == 1:
            z = UPPER
        else:
            self.check_access(zone)
        for j, q in enumerate(self.objects):
            if (
                j != i
                and dist(q[:2] * 1000, (x, y)) < 70
                and q[2] * 1000 + self.items[j]["h"] / 2 > z + 2
            ):
                raise ValueError("目标层已被占用")
        # Reuse the cross-arm handoff, with the actual storage height.
        yield from self.transport(i, (x, y, z))

    def within(self, i, f, level):
        x, y, z = STATIONS[rack(f, level)]
        q = self.objects[i]
        return (
            dist(q[:2] * 1000, (x, y)) < 17
            and abs(q[2] * 1000 - self.items[i]["h"] / 2 - (UPPER if level % 2 else z))
            < 4
            and sum(q[4:6] ** 2) < 0.025
        )
