"""Simulated wrist reader. The display and the scan line share one EAN-8 label."""

from math import atan2, pi
import numpy as np
from .obstacles import above, disturb


LEFT = (
    "0001101",
    "0011001",
    "0010011",
    "0111101",
    "0100011",
    "0110001",
    "0101111",
    "0111011",
    "0110111",
    "0001011",
)
RIGHT = tuple(x.translate(str.maketrans("01", "10")) for x in LEFT)


def tag(prefix):
    if len(prefix) != 7 or not prefix.isascii() or not prefix.isdigit():
        raise ValueError("条码前缀须为七位数字")
    return prefix + str(
        -sum(int(n) * (1 if i % 2 else 3) for i, n in enumerate(prefix)) % 10
    )


def encode(code):
    if len(code) != 8 or tag(code[:-1]) != code:
        raise ValueError("条码校验失败")
    return (
        "101"
        + "".join(LEFT[int(c)] for c in code[:4])
        + "01010"
        + "".join(RIGHT[int(c)] for c in code[4:])
        + "101"
    )


def decode(samples):
    # Five grayscale samples per module, dark bars on a white background.
    signal = np.asarray(samples, dtype=float)
    if signal.shape != (335,) or not np.isfinite(signal).all():
        return None
    bits = "".join(
        "1" if n < 128 else "0" for n in np.median(signal.reshape(67, 5), axis=1)
    )
    for line in (bits, bits[::-1]):
        if line[:3] != line[-3:] or line[:3] != "101" or line[31:36] != "01010":
            continue
        try:
            result = "".join(
                str(table.index(line[i : i + 7]))
                for offset, table in [(3, LEFT), (36, RIGHT)]
                for i in range(offset, offset + 28, 7)
            )
            if result == tag(result[:-1]):
                return result
        except ValueError:
            continue
    return None


def label_center(world, i):
    q = world.objects[i]
    yaw = 2 * atan2(q[6], q[3])
    offset = world.items[i]["label_y"]
    return q[:2] + offset * np.array([-np.sin(yaw), np.cos(yaw)])


def read(world, i, shift=0.0):
    """Only sample a face-up label inside the measured optical footprint."""
    arm = world.arm
    q = world.objects[i]
    obj = world.items[i]
    xyz = world.d.xpos[world.model.body("LR"[arm] + "hand").id]
    angle = world.d.qpos[arm * 6 : arm * 6 + 3].sum() - 2 * atan2(q[6], q[3])
    if (
        np.linalg.norm(xyz[:2] - label_center(world, i)) > 0.009
        or abs(np.sin(angle)) > 0.12
        or not 0.033 < xyz[2] - q[2] - obj["h"] / 2000 < 0.058
        or q[4] ** 2 + q[5] ** 2 > 0.012
    ):
        return None
    stripe = np.repeat([20 if v == "1" else 235 for v in obj["bars"]], 5)
    if above(world, i, shift) is not None:
        stripe[85:190] = 235
    if np.cos(angle) < 0:
        stripe = stripe[::-1]
    noise = np.random.default_rng(int(world.d.time * 1000)).normal(0, 10, len(stripe))
    return decode(stripe + noise)


def scan(world, i, *, return_home=True, follow=False):
    arm = world.arm = int(label_center(world, i)[0] > 0)
    old = world.active_profile
    if world.motion in ("learned", "rule_tuned", "rule_height"):
        world.active_profile = 4
    try:
        for attempt, shift in enumerate((0.0, 0.0018, -0.0018)):
            if attempt:
                world.count_event("rescans")
            _, _, z, a, _, __, b = world.objects[i]
            yaw = 2 * atan2(b, a)
            angle = (yaw + pi / 2) % pi - pi / 2
            x, y = label_center(world, i) + shift * np.array(
                [-np.sin(yaw), np.cos(yaw)]
            )
            yield from world.move(
                "定位条码" if not attempt else "跟踪复扫", 10, x=x, y=y, r=angle
            )
            disturb(world, i, "scan")
            yield from world.move(
                "对准读头",
                8,
                z=min(world.ceiling, z + world.items[i]["h"] / 2000 + 0.046),
            )
            yield from world.move("扫描条码", 10)
            result = read(world, i, shift)
            if not (result is not None and follow):
                yield from world.move("读头回撤", 8, z=world.ceiling)
            if result is not None:
                break
        if return_home:
            yield from world.move(
                "读头回撤", 8, x=world.park[arm, 0], y=world.park[arm, 1], r=0
            )
        return result
    finally:
        world.active_profile = old
        world.arm = None
