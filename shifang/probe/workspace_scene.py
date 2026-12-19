"""Interaction between tabletop sensing, human intervention and the task runner."""

from math import dist, isfinite

import numpy as np

from shifang.contact.inference import LETTERS
from shifang.physics.clutter import PROPS, observe, pull
from shifang.physics.probe_world import TRAY
from shifang.physics.sim import HIGH, LOW, OPEN
from shifang.push.clearance import predict
from shifang.push.planner import center, plan


class WorkspaceScene:
    def inspect_table(self):
        self.depth, pts, ids = observe(self.rig)
        self.points, self.ids = pts, ids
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

    def clearance_plan(self, action):
        if self.c["items"] < 0 or not (self.blocked or self.tray_busy):
            return None
        targets = [-1] if self.tray_busy else []
        if action != "deliver":
            targets += [
                i
                for i in self.blocked
                if self.risks[i] is not None and self.memory[i].failures < 2
            ]
        if not targets:
            return None
        return plan(
            self.points, self.ids, self.depth, targets, self.pushes, self.push_path
        )

    def clear_path(self, move):
        i, j = move["target"], move["body"]
        source = LETTERS[j] + " 样本" if j < 3 else PROPS[j - 3][0]
        zone = LETTERS[i] + " 夹持区" if i >= 0 else "交付区"
        self.focus = i if i >= 0 else self.focus
        self.clearing = True
        move.update(time=round(self.rig.d.time, 3), risks_before=self.risks)
        self.pushes.append(move)
        decision = "几何规则"
        if "policy" in move:
            name = "本机" if move["policy"] == "local" else "预训练"
            direction = ["右", "左", "上", "下"][
                [[1, 0], [-1, 0], [0, 1], [0, -1]].index(move["direction"])
            ]
            decision = f"{name}网络从 {move['candidates']} 个动作中选出向{direction}推 {move['length'] * 1000:.0f} mm，预测回报 {move['score']:.2f}"
        self.log("清障", f"{zone}受阻，推开{source}。{decision}。")
        before = self.depth
        start, end = move["start"], move["end"]
        closed = 0.007
        yield from self.motion("清障 · 定位", self.rig.travel(start), start)
        yield from self.move("清障 · 合爪", start, HIGH, closed, 10)
        yield from self.move("清障 · 下降", start, LOW, closed, 22)
        yield from self.move(
            "清障 · 推移", end, LOW, closed, max(18, round(dist(start, end) / 0.0035))
        )
        yield from self.move("清障 · 撤回", end, HIGH, closed, 18)
        yield from self.move("清障 · 复扫", end, HIGH, OPEN, 10)
        self.scan()
        self.clearing = False
        visible = self.points[self.ids == j, :2]
        after = center(visible).tolist() if len(visible) else None
        displacement = round(dist(move["before"], after) * 1000) if after else None
        changed = self.invalidate_moved(before)
        free = i in self.centers if i >= 0 else not self.tray_busy
        move.update(
            after=after,
            displacement_mm=displacement,
            risks_after=self.risks,
            cleared=free,
            invalidated=changed,
        )
        observed = f"位移 {displacement} mm" if after else "离开视野"
        result = "已恢复通行" if free else "仍受阻，重新选择方向"
        self.log("复扫", f"{source}{observed}，{zone}{result}。")

    def invalidate_moved(self, before):
        changed = []
        for j, (old, new) in enumerate(zip(before, self.depth)):
            if (old is None) != (new is None) or (
                old and new and dist(old[:2], new[:2]) > 0.008
            ):
                self.memory[j].decay()
                changed.append(LETTERS[j])
                if self.policy.retry == j:
                    self.policy.retry = None
        return changed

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
        if self.clearing:
            raise ValueError("正在自主清障，请等待复扫")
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
        changed = self.invalidate_moved(event["before"])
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
