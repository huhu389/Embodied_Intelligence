"""SCARA motion primitives for raised stations. All object motion comes from contact."""

from math import atan2, ceil, cos, dist, pi, sin
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np

from shifang.dual.world import DualWorld, arm_tree
from .scene import PLACES, surface

PARK = np.array([[-0.368, 0.037, 0.18, 0.053, 0], [0.368, 0.037, 0.18, 0.053, 0]])


def mm(values):
    return " ".join(str(v / 1000) for v in values)


def model(items, places):
    root, world = arm_tree()
    for key, (x, y, h) in places.items():
        if h:
            ET.SubElement(
                world,
                "geom",
                name=f"station_{key}",
                type="box",
                size=mm([123, 76, h / 2]),
                pos=mm([x, y, h / 2]),
            )
    for i, o in enumerate(items):
        body = ET.SubElement(world, "body", name=f"E{i + 1}")
        ET.SubElement(body, "freejoint")
        volume = sum(w * d * h for x, y, z, w, d, h in o["parts"])
        for x, y, z, w, d, h in o["parts"]:
            cyl = o["shape"] == "cylinder"
            size = [w / 2, h / 2] if cyl else [w / 2, d / 2, h / 2]
            ET.SubElement(
                body,
                "geom",
                type="cylinder" if cyl else "box",
                pos=mm([x, y, z]),
                size=mm(size),
                mass=str(o["mass"] * w * d * h / volume / 1000),
                condim="6",
                priority="1",
                friction=f"{o['mu']} .012 .003",
            )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class DutyWorld(DualWorld):
    ceiling = 0.18
    park = PARK
    travel_step = 0.005
    build_model = staticmethod(model)

    def __init__(self, items, places=PLACES):
        self.places = places
        self.items = items
        self.model = self.build_model(items, places)
        self.d = mj.MjData(self.model)
        self.pose = self.park[:, :4].copy()
        self.pose[:, 2] = self.ceiling
        self.yaw = np.zeros(2)
        self.task = True
        self.d.qpos[:12] = self.d.ctrl[:] = self.control(self.pose)
        for q, o in zip(self.objects, items):
            x, y = o["x"], o["y"]
            theta = o["yaw"] * pi / 360
            q[:] = [
                x / 1000,
                y / 1000,
                (self.support(x, y) + o["h"] / 2 + 0.3) / 1000,
                cos(theta),
                0,
                0,
                sin(theta),
            ]
            if o.get("pose") is not None:
                q[:] = o["pose"]
        mj.mj_step(self.model, self.d, nstep=100)
        self.phase = "就绪"
        self.arm = None

    def support(self, x, y):
        for cx, cy, height in self.places.values():
            if abs(x - cx) <= 123 and abs(y - cy) <= 76:
                return height
        return 0

    def scale_force(self):
        """Sum vertical reaction on the H platform, including any extra contact."""
        scale = self.model.geom("station_H").id
        wrench = np.zeros(6)
        load = 0.0
        for k, contact in enumerate(self.d.contact):
            if scale in (contact.geom1, contact.geom2):
                mj.mj_contactForce(self.model, self.d, k, wrench)
                direction = 1 if contact.geom1 == scale else -1
                load += direction * (wrench[:3] @ contact.frame.reshape(3, 3)[:, 2])
        return float(load)

    def record(self):
        # The caller samples current qpos directly, including the variable-size tail.
        pass

    def layout(self):
        return [
            dict(
                o,
                x=round(x * 1000),
                y=round(y * 1000),
                yaw=round((360 * atan2(c, a) / pi + 180) % 360 - 180),
            )
            for o, (x, y, z, a, _, __, c) in zip(self.items, self.objects)
        ]

    def move(self, phase, n, **axes):
        self.phase = phase
        arm = self.arm
        start = np.column_stack((self.pose, self.yaw))
        end = start.copy()
        for key, value in axes.items():
            end[arm, "xyzgr".index(key)] = value
        delta = end[arm] - start[arm]
        for fraction in self.fractions(phase, n, delta):
            if self.step(start + (end - start) * fraction):
                raise ValueError("到达机械臂行程边界，请调整位置")
            yield

    squeeze = 0.008

    def fractions(self, phase, n, delta):
        n = max(
            n,
            ceil(np.linalg.norm(delta[:2]) / self.travel_step),
            ceil(abs(delta[2]) / 0.0038),
            ceil(abs(delta[4]) / 0.054),
        )
        for t in range(1, n + 1):
            f = t / n
            yield f * f * (3 - 2 * f)

    def carry(self, i, point, arm, *, park_after=True):
        self.arm = arm
        x, y, z, a, b, c, d = self.objects[i]
        if z < 0 or b * b + c * c > 0.02:
            raise ValueError("物体已倾倒或越界，请重新布置")
        o = self.items[i]
        w, depth = o["w"], o["d"]
        angle = (
            0
            if o["shape"] == "cylinder"
            else 2 * atan2(d, a) + (pi / 2 if w > depth else 0)
        )
        angle = (angle + pi / 2) % pi - pi / 2
        offset = max(0.027, o["h"] / 2000)
        dstx, dsty, top = np.array(point) / 1000
        go = self.move
        # Leave clearance for the finger pads without hitting a raised shelf
        # beside the parcel. Pre-shape above the shelf, before descending.
        opening = min(0.053, min(w, depth) / 2000 + 0.015)
        yield from go("对准物体", 12, x=x, y=y, r=angle, g=opening)
        if hasattr(self, "count_event") and dist(self.objects[i, :2], (x, y)) > 0.004:
            raise ValueError("重新定位抓取点")
        yield from go("沿 Z 轴下降", 12, z=max(0.026, z - o["h"] / 2000 + offset))
        if hasattr(self, "count_event") and dist(self.objects[i, :2], (x, y)) > 0.005:
            raise ValueError("重新定位抓取点")
        grip = max(0.007, min(w, depth) / 2000 - self.squeeze)
        yield from go("闭合夹爪", 20, g=grip)
        yield from go("垂直提取", 15, z=self.ceiling)
        if self.objects[i, 2] < z + 0.022:
            raise ValueError("试提失败，请检查夹持面、摩擦和载荷")
        yield from self.transit(y, dstx, dsty)
        if dist(self.objects[i, :2], [dstx, dsty]) > 0.03:
            raise ValueError("转运时滑脱，未到达工位")
        yield from go("按台高放置", 12, z=top + offset + 0.005)
        yield from go("释放", 17, g=opening)
        yield from go("收回夹爪", 12, z=self.ceiling)
        if park_after:
            yield from go(
                "回到待机位", 10, x=self.park[arm, 0], y=self.park[arm, 1], r=0, g=0.053
            )
        q = self.objects[i]
        if (
            dist(q[:2], [dstx, dsty]) > 0.025
            or abs(q[2] - top - o["h"] / 2000) > 0.005
            or sum(q[4:6] ** 2) > 0.02
        ):
            raise ValueError("落点或姿态超出容差，请检查物体")

    def transit(self, y, dstx, dsty):
        go = self.move
        if y > 0.12:
            yield from go("退出工位", 8, y=0.042)
        yield from go("转运", 12, x=dstx, y=min(0.042, dsty), r=0)
        if dsty > 0.042:
            yield from go("进入工位", 8, y=dsty)

    def vacant(self, i, points):
        for point in points:
            if all(
                dist(q[:2] * 1000, point[:2]) > 115
                for j, q in enumerate(self.objects)
                if j != i
            ):
                return point
        raise ValueError("目标工位或双臂中转区被占用")

    def transfer(self, i, zone, *, slot=None):
        x, y, z = self.places[zone]
        offsets = (-61, 61) if slot is None else (slot * 61,)
        dst = self.vacant(i, [(x + dx, y, z) for dx in offsets])
        yield from self.transport(i, dst)

    def transport(self, i, dst):
        origin = self.objects[i, 0] * 1000
        arm = int((origin + dst[0]) > 0)
        if max(origin, dst[0]) > 210:
            arm = 1
        if min(origin, dst[0]) < -210:
            arm = 0
            if max(origin, dst[0]) > 210:
                # The centre aisle can be blocked by clutter. Search the entire
                # shared reach, keeping the delivery slots available to later steps.
                candidates = [
                    (a, b, 0)
                    for a in range(-200, 201, 10)
                    for b in range(-230, 71, 10)
                    if surface(a, b)[0] == "T"
                    and not self.support(a, b)
                    and max(dist((a, b), (base, 400)) for base in (-260, 260)) < 745
                ]
                candidates.sort(key=lambda p: dist(p[:2], (0, 0)))
                mid = self.vacant(i, candidates)
                arm = int(origin > 0)
                yield from self.carry(i, mid, arm)
                arm = 1 - arm
        yield from self.carry(i, dst, arm)
        self.arm = None
