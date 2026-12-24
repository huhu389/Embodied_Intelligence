"""Two controller streams, one MuJoCo clock. Only the coordinator may advance time."""

import copy
from math import dist
import numpy as np

from .gear_world import STATIONS, rack
from .scanner import label_center
from .route import exchange_cost, FILE


def waves(lab, indices, kind):
    """Independent lanes stay in disjoint half-spaces, including approach and retreat."""
    pending = list(indices)

    def lane(i):
        w = lab.world
        asset = lab.assets[lab.codes[i]] if kind == "store" else None
        x = w.objects[i, 0]
        if kind == "scan":
            x = label_center(w, i)[0]
        if abs(x) < 0.082:
            return None
        if (
            kind == "store"
            and x * STATIONS[rack(asset["family"], asset["cell"])][0] < 0
        ):
            return None
        return int(x > 0)

    while pending:
        i = pending.pop(0)
        side = lane(i)
        if lab.parallel and side is not None:
            j = next((k for k in pending if lane(k) == 1 - side), None)
            if j is not None:
                pending.remove(j)
                yield [i, j] if side == 0 else [j, i]
                continue
        yield [i]


def duet(lab, indices, jobs):
    """Each generator emits one Cartesian command per tick. Both observe the same contacts."""
    w = lab.world

    def code(i):
        return lab.codes[i] if i < len(lab.codes) else w.items[i]["name"][6:]

    if len(indices) == 1:
        lab.target = code(indices[0])
        return [(yield from jobs[0](w))]
    lanes = [copy.copy(w), copy.copy(w)]
    results = [None, None]
    commands = [None, None]
    for a, ctrl in enumerate(lanes):

        def command(q, a=a, ctrl=ctrl):
            if ctrl.arm != a or commands[a] is not None:
                raise ValueError("双臂任务分配与实际动作不符")
            commands[a] = q[a].copy()
            return False

        ctrl.step = command
    streams = [job(lane) for job, lane in zip(jobs, lanes)]
    lab.target = code(indices[0])
    lab.pairs += 1
    try:
        while any(streams):
            commands[:] = [None, None]
            for a, stream in enumerate(streams):
                if stream is None:
                    continue
                lanes[a].pose = w.pose
                lanes[a].yaw = w.yaw
                try:
                    next(stream)
                except StopIteration as stop:
                    results[a] = stop.value
                    streams[a] = None
            active = [a for a, c in enumerate(commands) if c is not None]
            if not active:
                if any(streams):
                    raise ValueError("并行指令缺少动作")
                break
            target = np.column_stack((w.pose, w.yaw))
            for a in active:
                target[a] = commands[a]
            if dist(*target[:, :2]) < 0.15 or w.step(target):
                raise ValueError("双臂轨迹进入干涉区")
            separation = round(
                1000 * dist(*(w.d.xpos[w.model.body(c + "hand").id] for c in "LR")), 1
            )
            lab.min_distance = min(lab.min_distance or separation, separation)
            if separation < 145:
                raise ValueError("双臂腕部实测间距不足")
            # Count actual shared control intervals, not the number of queued requests.
            if len(active) == 2:
                lab.overlap += 0.04
            w.arm = None
            w.phase = "双臂协同"
            lab.lanes = [
                dict(arm=a, code=code(indices[a]), phase=lanes[a].phase) for a in active
            ]
            yield
        return results
    finally:
        lab.lanes = []
        w.arm = None


def exchange(lab, i, dst):
    """Approach a common handoff point concurrently, then exchange lane ownership."""
    w = lab.world
    src = int(w.objects[i, 0] > 0)
    choices = [(0, y, 0) for t in range(0, 301, 30) for y in (t, -t)]
    if lab.strategy == "learned" and FILE.exists():
        choices.sort(key=lambda p: exchange_cost(w, i, dst, p))
    mid = w.vacant(i, choices)

    def offer(lane):
        yield from lane.carry(i, mid, src, park_after=False)
        yield from lane.move("让出交接位", 12, x=0.19 if src else -0.19)

    def meet(lane):
        lane.arm = 1 - src
        yield from lane.move(
            "接力预定位", 12, x=-0.19 if src else 0.19, y=mid[1] / 1000
        )

    def retreat(lane):
        lane.arm = src
        yield from lane.move(
            "交接后回撤", 12, x=w.park[src, 0], y=w.park[src, 1], r=0, g=0.053
        )

    def deliver(lane):
        yield from lane.carry(i, dst, 1 - src)

    for actions in ([offer, meet], [retreat, deliver]):
        yield from duet(lab, [i, i], actions[::-1] if src else actions)
