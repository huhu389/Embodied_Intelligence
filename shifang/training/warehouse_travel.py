"""Fit motion time on high-altitude movements, separate from contact training."""

import json
import numpy as np
import mujoco as mj
from shifang.duty.gear_world import GearWorld, STATIONS
from shifang.duty.rotary import BASES
from shifang.duty.route import vector, FILE


def train():
    world = GearWorld([], STATIONS)
    rng = np.random.default_rng(57411)
    samples = []
    for i in range(800):
        arm = world.arm = i % 2
        sign = 2 * arm - 1

        def point():
            while True:
                x, y = rng.uniform(0.02, 0.91) * sign, rng.uniform(-0.49, 0.49)
                if np.linalg.norm(np.array([x, y]) - BASES[arm]) > 0.18:
                    return x, y, rng.uniform(-1.57, 1.57)

        p = point() if i % 3 else (*world.park[arm, :2], 0.0)
        q = point()
        world.pose[:] = world.park
        world.pose[arm, :2] = p[:2]
        world.yaw[:] = 0
        world.yaw[arm] = p[2]
        world.d.qpos[:12] = world.d.ctrl[:] = world.control(world.pose, world.yaw)
        world.d.qvel[:] = 0
        mj.mj_forward(world.model, world.d)
        start = world.d.time
        for _ in world.move("定位条码", 10, x=q[0], y=q[1], r=q[2]):
            pass
        samples.append([*vector(arm, p, q), world.d.time - start])
    table = np.asarray(samples)
    x, y = table[:, :-1], table[:, -1]
    beta = np.linalg.lstsq(x[:640], y[:640], rcond=None)[0]
    mae = float(abs(x[640:] @ beta - y[640:]).mean())
    report = dict(weights=beta.tolist(), train=640, test=160, mae_seconds=mae)
    FILE.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    train()
