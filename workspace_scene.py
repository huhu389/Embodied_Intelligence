"""Interaction between tabletop sensing, human intervention and the task runner."""

from math import dist, isfinite
import numpy as np
from clearance import predict
from clutter import PROPS, observe, pull
from inference import LETTERS
from probe_world import TRAY
from sim import OPEN, HIGH, LOW


class WorkspaceScene:
    def inspect_table(self):
        self.depth, pts, ids = observe(self.rig)
        self.centers = {}
        self.blocked = {}
        self.risks = [None] * 3
        for i, p in enumerate(self.depth):
            if not p or abs(p[2] - 0.05) > 0.009:
                self.blocked[i] = "标签丢失或姿态异常"
                continue
            xy = p[:2]
            risk, unsafe = predict(xy, pts[ids != i])
            self.risks[i] = round(risk, 4)
            if unsafe:
                self.blocked[i] = f"夹爪碰撞风险 {risk:.0%}"
            elif dist(xy, (0, 0.4)) > 0.755:
                self.blocked[i] = "超出臂展"
            else:
                self.centers[i] = xy
        self.tray_busy = bool(
            np.any((np.abs(pts[:, 0]) < 0.070) & (np.abs(pts[:, 1] - TRAY[1]) < 0.045))
        )
        for i in self.blocked:
            if self.memory[i].fresh:
                self.memory[i].decay()

    def check_access(self, action):
        if self.c["items"] < 0:
            return False
        if action == "deliver" and self.tray_busy:
            why = "交付区被占用，请移开 OUT 附近的物体。"
        elif action == "stop" and self.blocked:
            why = (
                "、".join(LETTERS[i] + " " + v for i, v in self.blocked.items())
                + "。请拖开障碍，再复扫。"
            )
        else:
            return False
        self.status = "blocked"
        self.stage = "等待清障"
        self.log("清障", why)
        return True

    def recover(self):
        x, y, z, gap = self.rig.pose
        if gap < OPEN - 0.001:
            if z > LOW + 0.003:
                yield from self.move("放回", (x, y), LOW, gap, 12)
            yield from self.move("松开", (x, y), LOW, OPEN, 10)
        if z < HIGH - 0.001 or gap < OPEN - 0.001:
            yield from self.move("撤回", (x, y), HIGH, OPEN, 15)
        yield from self.routine()

    def disturb(self, args):
        i = args["index"]
        point = args["xy"]
        release = args["release"]
        if (
            self.status == "finished"
            or self.c["items"] < 0
            or type(i) is not int
            or not 0 <= i < 3 + self.c["items"]
            or type(release) is not bool
            or not isinstance(point, list)
            or len(point) != 2
            or not all(type(x) in (int, float) and isfinite(x) for x in point)
        ):
            raise ValueError("请在自由布局中拖动桌面物品")
        if self.carrying:
            raise ValueError("交付夹持期间暂时锁定桌面，请在探索或接近阶段干预")
        if self.drag and self.drag["index"] != i:
            raise ValueError("请先松开当前物品")
        coord = self.rig.d.qpos[6 + 7 * i : 8 + 7 * i]
        if not self.drag:
            if self.rig.d.qpos[8 + 7 * i] > 0.055:
                raise ValueError("只能移动桌上的物体")
            self.drag = dict(
                index=i,
                stage=self.stage,
                t=round(self.rig.d.time, 3),
                start=coord.tolist(),
                path=[],
                before=self.depth,
            )
        radius = 0.042 if i < 3 else 0.004 + np.linalg.norm(PROPS[i - 3][2][:2]) / 2
        limit = np.array([0.404, 0.298]) - radius
        xy = np.clip(point, -limit, limit)
        self.drag["path"].append(xy.round(5).tolist())
        pull(self.rig, i, xy, release)
        if not release:
            return
        event = self.drag
        self.drag = None
        self.scan()
        changed = []
        for j, (old, new) in enumerate(zip(event["before"], self.depth)):
            if (old is None) != (new is None) or (
                old and new and dist(old[:2], new[:2]) > 0.008
            ):
                self.memory[j].decay()
                changed.append(LETTERS[j])
                if self.policy.retry == j:
                    self.policy.retry = None
        mm = round(dist(coord, event["start"]) * 1000)
        event.update(
            end=coord.tolist(),
            after=self.depth,
            displacement_mm=mm,
            invalidated=changed,
            risks=self.risks,
        )
        self.interventions.append(event)
        name = LETTERS[i] if i < 3 else PROPS[i - 3][0]
        self.log(
            "干预",
            f"{name} 位移 {mm} mm。"
            + (
                "、".join(changed) + " 位置变化，需重新验证。"
                if changed
                else "已复扫桌面。"
            ),
        )
        if self.status == "ready":
            self.staged = self.rig.d.qpos[6:].copy()
        elif self.status in ("running", "paused"):
            if self.focus is not None and self.stage in (
                "下降",
                "夹持",
                "试提",
                "稳态测量",
                "空载校准",
            ):
                self.memory[self.focus].decay()
                self.policy.retry = None
            self.trace = []
            self.runner = self.recover()
            self.log("重规划", "放弃原路径，重新评估可达样本。已发起的试探计入预算。")
        elif self.status == "blocked":
            self.log("复扫", "清理完成后点击「复扫继续」。")
