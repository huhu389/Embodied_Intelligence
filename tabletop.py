"""Multi-object contact simulation and calibrated overhead RGB-D sensing."""

from math import dist, tan, radians
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from sim import Arm, HOME, HIGH, OPEN, ik

NAMES = ("水杯", "牛奶", "面包", "饼干", "纸巾", "书本")
ZONES = (
    "饮品一号",
    "饮品二号",
    "食品一号",
    "食品二号",
    "日用一号",
    "日用二号",
    "左取物位",
    "右取物位",
    "左暂存位",
    "右暂存位",
)
SLOTS = [(x, y) for x in (-0.265, 0, 0.265) for y in (0.17, 0.02)] + [
    (-0.078, -0.184),
    (0.078, -0.184),
    (-0.273, -0.184),
    (0.273, -0.184),
]
# RGB fiducial classes in the simulated sensor, unrelated to MuJoCo body IDs.
COLORS = [(0, 0, 1), (0, 1, 1), (1, 1, 0), (1, 0, 0), (0, 1, 0), (1, 0, 1)]
HEIGHT, WIDTH, FOV = 360, 480, 42
CAM_Z = 1.0


def build():
    root = ET.fromstring(Path(__file__).with_name("arm.xml").read_text())
    world = root.find("worldbody")
    world.remove(world.find("body[@name='block']"))
    for geom in world.find("body[@name='upper']").iter("geom"):
        geom.set("group", "1")
    ET.SubElement(world, "camera", name="overhead", pos="0 0 1", fovy=str(FOV))
    for i, color in enumerate(COLORS):
        node = ET.SubElement(world, "body", name=f"item{i}")
        ET.SubElement(node, "freejoint")
        ET.SubElement(
            node,
            "geom",
            type="cylinder" if i == 0 else "box",
            size=".025 .025" if i == 0 else ".025 .028 .025",
            rgba=" ".join(map(str, (*color, 1))),
            mass=".09",
            condim="6",
            friction="1.3 .012 .002",
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


TABLE = build()


class Table(Arm):
    model = TABLE

    def approach(self, xy):
        length = dist(self.pose[:2], xy)
        yield from self.segment([*xy, HIGH, self.pose[3]], max(20, int(length * 98)))
        yield from self.segment(self.pose, 6)

    def __init__(self, layout):
        self.d = mj.MjData(self.model)
        self.pose = np.array([*HOME, HIGH, OPEN])
        self.d.qpos[:6] = self.d.ctrl[:] = ik(*self.pose)
        for i, slot in enumerate(layout):
            self.relocate(i, slot)
        mj.mj_step(self.model, self.d, nstep=100)

    def relocate(self, i, slot):
        # Used only for initial layouts or explicit human perturbations.
        self.d.qpos[6 + 7 * i : 13 + 7 * i] = [*SLOTS[slot], 0.025, 1, 0, 0, 0]
        self.d.qvel[6 + 6 * i : 12 + 6 * i] = 0
        mj.mj_forward(self.model, self.d)


class Camera:
    def __init__(self):
        self.renderer = mj.Renderer(TABLE, HEIGHT, WIDTH)
        self.options = mj.MjvOption()
        self.options.geomgroup[1] = 0  # robot self-mask
        self.count = 0

    def read(self, table):
        r = self.renderer
        r.update_scene(table.d, camera="overhead", scene_option=self.options)
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        self.count += 1
        return locate(rgb, depth)

    def close(self):
        self.renderer.close()


def locate(rgb, depth):
    # Back-project the top face, excluding table and partially covered edge pixels.
    rows, cols = np.where((depth < 0.96) & (depth > 0.65))
    color = rgb[rows, cols].astype(float)
    code = color > np.maximum(36, color.max(axis=1, keepdims=True) * 0.62)
    scale = 2 * tan(radians(FOV / 2)) / HEIGHT
    points = {}
    for i, c in enumerate(COLORS):
        ok = (code == c).all(axis=1)
        if ok.sum() < 50:
            continue
        z = float(np.median(depth[rows[ok], cols[ok]]))
        x = float(np.mean(cols[ok]) + 0.5 - WIDTH / 2) * scale * z
        y = float(HEIGHT / 2 - np.mean(rows[ok]) - 0.5) * scale * z
        points[i] = (x, y, round(CAM_Z - z, 4))
    return points


def slot_of(point):
    i = min(range(len(SLOTS)), key=lambda s: dist(SLOTS[s], point[:2]))
    if dist(SLOTS[i], point[:2]) > 0.043 or abs(point[2] - 0.05) > 0.012:
        return None
    return i
