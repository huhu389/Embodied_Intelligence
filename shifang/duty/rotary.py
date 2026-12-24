"""Continuous-angle SCARA control and routing around the physical columns."""

from math import atan2, acos, sin, cos, pi, dist, ceil
import numpy as np

from .world import DutyWorld

BASES = ((-0.48, 0.0), (0.48, 0.0))
TABLE = (0.98, 0.56)
CLEAR = 0.16
REACH = 0.754


def clearance(a, b, c):
    v = np.subtract(b, a)
    t = min(1.0, max(0.0, np.dot(np.subtract(c, a), v) / max(np.dot(v, v), 1e-12)))
    return dist(a + t * v, c)


def reachable(arm, point):
    return CLEAR <= dist(BASES[arm], point) <= REACH


def around(start, end, base):
    """Route along short chords outside the wrist/column keepout cylinder."""
    if clearance(start, end, base) >= CLEAR:
        return
    u, v = np.subtract(start, base), np.subtract(end, base)
    a = atan2(u[1], u[0])
    delta = (atan2(v[1], v[0]) - a + pi) % (2 * pi) - pi
    steps = max(1, ceil(abs(delta) / 0.84))
    for angle in np.linspace(a, a + delta, steps + 1):
        yield base[0] + 0.206 * cos(angle), base[1] + 0.206 * sin(angle)


class RotaryWorld(DutyWorld):
    ceiling = 0.242
    travel_limit = 0.016

    @property
    def travel_step(self):
        return 0.010 if self.pose[self.arm, 2] > 0.23 else 0.005

    park = np.array([[-0.795, -0.205, 0.242, 0.053], [0.795, -0.205, 0.242, 0.053]])
    upper_limit = np.array([0.96, 0.54, 0.242, 0.053])
    lower_limit = np.array([-0.96, -0.54, 0.026, 0.007])

    def control(self, pose, yaw=0):
        # Keep wrist orientation fixed through the atan2 branch cut, even over
        # multiple revolutions. Both shoulder motors have continuous joints.
        q = np.zeros((2, 6))
        for i, (x, y, z, g) in enumerate(pose):
            dx, dy = x - BASES[i][0], y - BASES[i][1]
            elbow = (1 - 2 * i) * acos(
                min(1, max(-1, (dx * dx + dy * dy) / (2 * 0.39**2) - 1))
            )
            a = atan2(dy, dx) - elbow / 2
            a += 2 * pi * round((self.d.ctrl[6 * i] - a) / (2 * pi))
            q[i] = [a, elbow, -a - elbow, z - 0.38, g, g]
        q[:, 2] += yaw
        return q.ravel()

    def reachable(self, poses):
        return dist(poses[0, :2], poses[1, :2]) > 0.145 and all(
            reachable(i, p[:2]) for i, p in enumerate(poses)
        )

    def move(self, phase, n, **axes):
        a = self.arm
        start = self.pose[a, :2].copy()
        dst = (axes.get("x", start[0]), axes.get("y", start[1]))
        if not reachable(a, dst):
            raise ValueError("超出当前机械臂的有效半径")
        for x, y in around(start, dst, BASES[a]):
            if self.pose[a, 2] < 0.23 and not getattr(self, "safe_transit", False):
                raise ValueError("推行动作与立柱干涉")
            yield from super().move("绕开立柱", 8, x=x, y=y)
        yield from super().move(phase, n, **axes)

    def transit(self, y, dstx, dsty):
        yield from self.move("高位转运", 12, x=dstx, y=dsty, r=0)

    def transport(self, i, dst):
        src = self.objects[i, :2].copy()
        target = np.asarray(dst[:2]) / 1000
        arm = int(src[0] > 0)
        other = int(target[0] > 0)
        if reachable(arm, target):
            yield from self.carry(i, dst, arm)
        elif reachable(other, src):
            yield from self.carry(i, dst, other)
        elif getattr(self, "handoff", None):
            yield from self.handoff(i, dst)
        else:
            points = [
                (x, y, 0) for x in range(-130, 131, 26) for y in range(-300, 301, 30)
            ]
            mid = self.vacant(i, sorted(points, key=lambda p: p[0] ** 2 + p[1] ** 2))
            yield from self.carry(i, mid, arm)
            yield from self.carry(i, dst, other)
        self.arm = None
