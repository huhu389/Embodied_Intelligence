"""Interruptible dual-arm table service. Each yield advances one physical frame."""

from math import dist, ceil
from pathlib import Path
import json
import numpy as np
import mujoco as mj

from clutter import PROPS, pull, observe
from contact_model import BUNDLED
from dual_policy import fit, predict
from dual_world import DualWorld, BLOCKERS, RADIUS
from inference import Belief, LETTERS
from learned_policy import LearnedExplorer, force_gate
from probe_world import GRIPS, LIFT, TRAY
from push_planner import candidates, rank
from push_model import PUBLISHED
from clearance import predict as collision
from sim import HIGH, LOW

PARK = np.array([[-0.29, 0.08, HIGH, 0.053, 0], [0.29, 0.08, HIGH, 0.053, 0]])
MASK = np.array([1, 0, 0, 0, 0, 0], np.uint8)
ITEMS = {prop[0]: i for i, prop in enumerate(PROPS, 3)}


def example_model():
    # The published, explicitly identified browser test is never a user label.
    data = json.loads((Path(__file__).parent / "datasets/dual-smoke.json").read_text())
    return fit(
        [
            dict(
                anchors=[[-0.18, -0.015], [0.18, -0.015]],
                samples=[dict(command=c) for c in data["commands"]],
            )
        ]
    )[0]


def configuration(args):
    if args.get("only_clear"):
        return None
    if "item" in args:
        name = args["item"]
        if not isinstance(name, str) or name not in ITEMS:
            raise ValueError("桌面上没有这个物品")
        return dict(
            shape="cup",
            objective="fetch",
            item=name,
            index=ITEMS[name],
            loads=[40, 360, 140],
            friction=[1.25, 1.15, 1.1],
        )
    c = dict(
        shape=args.get("shape", "cup"),
        objective=args.get("objective", "max"),
        target=args.get("target", 200),
        loads=args.get("loads", [40, 360, 140]),
        friction=args.get("friction", [1.25, 1.15, 1.1]),
    )
    if (
        c["shape"] not in ("cup", "box")
        or c["objective"] not in ("max", "threshold")
        or type(c["target"]) is not int
        or not 10 <= c["target"] <= 470
    ):
        raise ValueError("请检查任务目标与容器类型")
    for key, lo, hi in [("loads", 0, 480), ("friction", 0.5, 1.5)]:
        v = c[key]
        if (
            not isinstance(v, list)
            or len(v) != 3
            or not all(type(x) in (int, float) and lo <= x <= hi for x in v)
        ):
            raise ValueError("请检查三个样本的净载荷和摩擦系数")
    if args.get("random"):
        rng = np.random.default_rng()
        c["loads"] = rng.permutation([40, 140, 360]).tolist()
        c["friction"] = rng.uniform(0.85, 1.4, 3).round(3).tolist()
    return c


class DualTask:
    def __init__(self, args, model, version, weights=BUNDLED):
        self.config = configuration(args)
        self.e = DualWorld(args["seed"], args["mu"], self.config)
        self.model = model
        self.version = version
        self.weights = weights
        self.memory = [Belief() for _ in LETTERS]
        self.measurements = []
        self.events = []
        self.edits = []
        self.pushes = []
        self.drag = None
        self.locked = set()
        self.carry = None
        self.focus = []
        self.stage = "双臂准备"
        self.result = None
        self.replans = 0
        self.grasping = {}
        self.tries = 0
        self.signal = {}
        self.rng = np.random.default_rng(self.e.seed + 127)
        self.item = self.config.get("item") if self.config else None
        if self.item:
            self.focus = [self.config["index"]]
            self.log(f"已定位{self.item}，准备抓取并送至 OUT")
        else:
            self.log(
                "清障使用"
                + (
                    "内置测试轨迹拟合模型"
                    if version == "example"
                    else "本机双臂示范模型"
                )
            )
        self.runner = self.routine()

    def log(self, msg):
        self.events.append(dict(t=self.e.samples[-1]["t"], message=msg))

    def state(self):
        return dict(
            stage=self.stage,
            version=self.version,
            focus=self.focus,
            locked=sorted(self.locked),
            dragging=self.drag is not None,
            edits=len(self.edits),
            replans=self.replans,
            resume=dict(index=self.drag["index"], xy=self.drag["path"][-1])
            if self.drag
            else None,
            memory=[
                dict(mean=b.mean, fresh=b.fresh, failures=b.failures)
                for b in self.memory
            ],
            signal=self.signal,
            events=self.events[-8:],
            result=self.result,
            config={
                k: v
                for k, v in (self.config or {}).items()
                if k not in ("loads", "friction")
            },
        )

    def finish(self, reason, selected=None, placed=False):
        self.log(reason)
        self.stage = "已结束"
        self.locked.clear()
        if self.item:
            self.result = dict(
                reason=reason,
                item=self.item,
                selected=selected,
                placed=bool(placed),
                success=bool(placed and selected == self.config["index"]),
            )
        elif self.config:
            loads = self.config["loads"]
            threshold = (
                max(loads)
                if self.config["objective"] == "max"
                else self.config["target"]
            )
            self.result = dict(
                reason=reason,
                selected=selected,
                placed=bool(placed),
                success=bool(
                    placed and selected is not None and loads[selected] >= threshold
                ),
                loads=loads,
                friction=self.config["friction"],
            )
        else:
            self.result = dict(self.e.result(), reason=reason)

    def tick(self, n=2):
        for _ in range(n):
            if self.result or self.drag:
                return
            if self.replans > 30 or len(self.e.samples) > 6500:
                self.finish("干预或动作次数已达本轮上限")
                return
            try:
                next(self.runner)
            except StopIteration:
                if not self.result:
                    self.finish("未完成交付")
                return
            except RuntimeError as exc:
                self.finish(str(exc))
                return

    def command(self):
        return np.column_stack((self.e.pose, self.e.yaw))

    def move(self, stage, to, n=0):
        self.stage = stage
        start = self.command()
        delta = to - start
        n = max(
            n,
            ceil(np.linalg.norm(delta[:, :2], axis=1).max() / 0.0053),
            ceil(abs(delta[:, 4]).max() / 0.059),
            ceil(abs(delta[:, 2]).max() / 0.004),
            1,
        )
        for j in range(1, n + 1):
            f = j / n
            if self.e.step(start + delta * (f * f * (3 - 2 * f))):
                raise RuntimeError("目标超出当前双臂协同工作区，已停止")
            yield

    def retract(self):
        p = self.command()
        if self.locked:
            p[list(self.grasping), 2] = LOW
            yield from self.move("重规划 · 放回样本", p, 12)
            p[:, 3] = 0.053
            yield from self.move("重规划 · 松爪", p, 10)
            self.locked.clear()
            self.grasping = {}
        p[:, 2] = HIGH
        yield from self.move("重规划 · 抬升", p, 12)
        yield from self.move("重规划 · 重新定位", PARK)
        self.signal = {}

    def clear(self):
        e = self.e
        zones = e.objects[:2, :2].copy()
        anchors = e.objects[BLOCKERS, :2].copy()
        active = np.linalg.norm(anchors - zones, axis=1) < RADIUS
        # Do not repeat a trained stroke on a blocker that has already moved.
        active &= abs(anchors[:, 0] - zones[:, 0]) < 0.103
        active &= anchors[:, 1] < zones[:, 1] - 0.048
        if not active.any():
            return
        commands = predict(self.model, anchors)
        commands[:, ~active] = PARK[~active]
        start = commands[0].copy()
        start[:, 2] = 0.14
        yield from self.move("清障 · 对齐", start)
        self.stage = "清障 · 轨迹迁移"
        for target in commands:
            if e.step(target):
                self.log("原轨迹受限，结束当前推移并复扫")
                break
            yield
        p = self.command()
        p[:, 2] = HIGH
        yield from self.move("清障 · 复扫", p, 14)

    def scan(self):
        # Tagged simulator poses for grasp alignment, visible point cloud for risk.
        depth, points, ids = observe(self.e)
        safe = {}
        blocked = []
        for i, q in enumerate(self.e.objects[:3]):
            if (
                depth[i] is None
                or not (0.018 < q[2] < 0.032)
                or 1 - 2 * (q[4] ** 2 + q[5] ** 2) < 0.95
            ):
                continue
            xy = q[:2].copy()
            if np.any(abs(xy) > [0.365, 0.26]):
                continue
            angle = 2 * np.arctan2(q[6], q[3]) if self.config["shape"] == "box" else 0
            # Plan in the gripper's local coordinate system.
            choices = [(angle + np.pi / 2) % np.pi - np.pi / 2]
            if self.config["shape"] == "cup":
                choices.extend([np.pi / 2, np.pi / 4, -np.pi / 4])
            for yaw in choices:
                c, s = np.cos(yaw), np.sin(yaw)
                cloud = (points[ids != i, :2] - xy) @ np.array([[c, -s], [s, c]])
                if not collision(np.zeros(2), cloud)[1]:
                    safe[i] = (*xy, yaw)
                    break
            else:
                blocked.append(i)
        return safe, blocked, depth, points, ids

    def extra_push(self, targets, depth, points, ids):
        moves = [
            m
            for m in candidates(points, ids, depth, targets, self.pushes)
            if m["body"] >= 3
            and max(abs(m["start"][0]), abs(m["end"][0])) < 0.37
            and max(abs(m["start"][1]), abs(m["end"][1])) < 0.26
        ]
        if not moves:
            return False
        _, scores = rank(points, ids, depth, moves, PUBLISHED)
        m = moves[int(scores.argmax())]
        self.pushes.append(m)
        arm = int(m["start"][0] + m["end"][0] > 0)
        p = PARK.copy()
        p[arm] = [*m["start"], HIGH, 0.007, 0]
        self.log("复扫发现新障碍，推障网络重新选择接触方向")
        yield from self.move("避障 · 接近", p)
        p[arm, 2] = LOW
        yield from self.move("避障 · 下降", p, 22)
        p[arm, :2] = m["end"]
        yield from self.move("避障 · 推移", p, round(m["length"] / 0.0035))
        p[arm, 2] = HIGH
        yield from self.move("避障 · 抬升", p)
        return True

    def height(self, xy):
        d = mj.mj_ray(
            self.e.model,
            self.e.d,
            np.array([*xy, 1.0]),
            np.array([0.0, 0.0, -1.0]),
            MASK,
            True,
            -1,
            np.empty(1, np.int32),
        )
        return (1 - d - 0.05) * 1000 if d > 0 else -50.0

    def force(self, arm):
        return float(self.e.d.actuator_force[6 * arm + 3] + self.rng.normal(0, 0.035))

    def probe(self, jobs, safe):
        self.focus = list(jobs.values())
        self.tries += 1
        names = "、".join(LETTERS[i] for i in self.focus)
        self.log("试提 " + names + "，采集两轴净力与深度")
        p = PARK.copy()
        levels = {}
        brains = {}
        for arm, i in jobs.items():
            x, y, angle = safe[i]
            p[arm] = [x, y, HIGH, 0.053, angle]
            levels[i] = getattr(self.memory[i], "next_level", 0)
            brains[i] = LearnedExplorer(
                self.memory,
                self.config["objective"],
                self.config["target"],
                self.weights,
            )
            brains[i].force_limit = force_gate(self.weights)
        yield from self.move("试提 · 定位 " + names, p)
        p[list(jobs), 2] = LOW + LIFT
        yield from self.move("试提 · 空载校准", p, 18)
        zeros = {a: [] for a in jobs}
        for _ in self.move("试提 · 空载校准", p, 10):
            for a in jobs:
                zeros[a].append(self.force(a))
            yield
        tare = {a: float(np.mean(v[-6:])) for a, v in zeros.items()}
        traces = {i: [] for i in jobs.values()}
        for stage, n in [("下降", 10), ("夹持", 12), ("试提", 18), ("稳态测量", 12)]:
            if stage == "下降":
                p[list(jobs), 2] = LOW
            if stage == "夹持":
                self.locked = set(jobs.values())
                self.grasping = jobs.copy()
                for a, i in jobs.items():
                    p[a, 3] = GRIPS[levels[i]]
            if stage == "试提":
                p[list(jobs), 2] = LOW + LIFT
            for _ in self.move(stage + " · " + names, p, n):
                for a, i in jobs.items():
                    f = self.force(a) - tare[a]
                    h = self.height(p[a, :2])
                    traces[i].append([self.e.samples[-1]["t"], f, h])
                    self.signal[i] = [round(f, 2), round(h, 1)]
                yield
        for a, i in jobs.items():
            brain = brains[i]
            ok, reason = brain.observe(i, levels[i], traces[i])
            b = self.memory[i]
            if brain.retry == i:
                b.next_level = brain.next_grip
            if ok:
                reason = f"估计净载荷 {b.mean:.1f} g"
            self.measurements.append(
                dict(
                    i=i,
                    arm=a,
                    level=levels[i],
                    trace=traces[i],
                    prediction=brain.prediction,
                    accepted=ok,
                    reason=reason,
                )
            )
            self.log(LETTERS[i] + " · " + reason)
        p[list(jobs), 2] = LOW
        yield from self.move("试提 · 放回", p, 16)
        p[:, 3] = 0.053
        yield from self.move("试提 · 松爪", p, 10)
        self.locked.clear()
        self.grasping = {}
        p[:, 2] = HIGH
        yield from self.move("试提 · 抬升", p)

    def tray(self, i):
        other = np.delete(self.e.objects[:, :2], i, axis=0)
        for x in (0.0, -0.115, 0.115):
            dest = (x, TRAY[1])
            if np.linalg.norm(other - dest, axis=1).min() > 0.115:
                return dest
        return None

    def transfer(self):
        a, i = self.carry
        dest = self.tray(i)
        if dest is None:
            self.finish("交付区与备选落点均被占用，暂停在高位")
            return
        name = self.item or LETTERS[i]
        self.log(f"交付 {name}，落点 X {dest[0] * 1000:.0f} mm")
        p = self.command()
        p[a, :2] = dest
        yield from self.move("搬运至交付区", p, 72)
        if dist(self.e.objects[i, :2], dest) > 0.025 or self.e.objects[i, 2] < 0.085:
            self.finish("搬运中发生滑落，未交付")
            return
        half_height = PROPS[i - 3][2][2] / 2 if self.item else 0.025
        p[a, 2] = max(0.035, half_height + 0.009)
        yield from self.move("交付 · 下降", p, 32)
        self.carry = None
        p[a, 3] = 0.053
        yield from self.move("交付 · 释放", p, 12)
        self.locked.clear()
        self.grasping = {}
        p[a, 2] = HIGH
        yield from self.move("交付 · 撤回", p)
        q = self.e.objects[i]
        ok = (
            dist(dest, q[:2]) < 0.032
            and abs(q[2] - half_height) < 0.006
            and 1 - 2 * (q[4] ** 2 + q[5] ** 2) > 0.95
        )
        self.finish(name + (" 已放入交付区" if ok else " 未稳定落入交付区"), i, ok)

    def deliver(self, i, safe):
        x, y, angle = safe[i]
        a = int(x > 0)
        self.focus = [i]
        self.log(("右" if a else "左") + "臂抓取 " + (self.item or LETTERS[i]))
        height, grip = LOW, GRIPS[1]
        if self.item:
            w, d, h = PROPS[i - 3][2]
            height = max(0.026, h / 2)
            grip = max(0.007, min(w, d) / 2 + 0.006 - 0.012)
        p = PARK.copy()
        p[a] = [x, y, HIGH, 0.053, angle]
        yield from self.move("抓取 · 对齐", p)
        p[a, 2] = height
        yield from self.move("抓取 · 下降", p, 24)
        self.locked = {i}
        self.grasping = {a: i}
        p[a, 3] = grip
        yield from self.move("抓取 · 夹紧", p, 14)
        p[a, 2] = HIGH
        yield from self.move("抓取 · 提升", p, 34)
        if (
            self.e.objects[i, 2] < 0.085
            or dist(self.e.objects[i, :2], p[a, :2]) > 0.025
        ):
            self.finish("抓取检查未通过，样本已滑脱")
            return
        self.carry = (a, i)
        yield from self.transfer()

    def routine(self):
        if self.replans:
            if self.carry:
                p = self.command()
                p[self.carry[0], 2] = HIGH
                yield from self.move("重规划 · 保持夹持", p, 8)
                yield from self.transfer()
                return
            yield from self.retract()
        if self.item:
            # Align the closing axis to the short side of the current object.
            i = self.config["index"]
            x, y, z, w, qx, qy, qz = self.e.objects[i]
            if (
                abs(x) > 0.375
                or abs(y) > 0.265
                or z < 0
                or 1 - 2 * (qx * qx + qy * qy) < 0.95
            ):
                self.finish(f"{self.item}已倾倒或超出工作区")
                return
            _, kind, (width, depth, _), _ = PROPS[i - 3]
            yaw = 0.0
            if kind == "box":
                yaw = 2 * np.arctan2(qz, w) + (np.pi / 2 if width > depth else 0)
                yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
            self.log(f"{self.item} · 夹爪旋转至 {np.rad2deg(yaw):.0f}°，沿短边夹持")
            yield from self.deliver(i, {i: (x, y, yaw)})
            return
        yield from self.clear()
        if not self.config:
            self.finish("清障成功" if self.e.result()["success"] else "清障未通过")
            return
        while self.tries < 9:
            safe, blocked, depth, points, ids = self.scan()
            if blocked and (yield from self.extra_push(blocked, depth, points, ids)):
                continue
            brain = LearnedExplorer(
                self.memory,
                self.config["objective"],
                self.config["target"],
                self.weights,
            )
            action, i, _, reason = brain.decide({i: 0 for i in safe})
            if action == "deliver" and i in safe:
                yield from self.deliver(i, safe)
                return
            if action != "probe":
                self.finish("目标仍受阻或估重证据不足" if blocked else reason)
                return
            jobs = {}
            for k in [i] + [j for j in safe if j != i]:
                x = safe[k][0]
                a = int(x > 0)
                if self.memory[k].fresh or self.memory[k].failures >= 2 or a in jobs:
                    continue
                if jobs and abs(x - safe[next(iter(jobs.values()))][0]) < 0.15:
                    continue
                jobs[a] = k
            yield from self.probe(jobs, safe)
        self.finish("达到复测上限，停止交付")

    def disturb(self, args):
        i, xy, release = args["index"], args["xy"], args["release"]
        if (
            type(i) is not int
            or not 0 <= i < 11
            or type(release) is not bool
            or not isinstance(xy, list)
            or len(xy) != 2
            or not all(type(v) in (int, float) and np.isfinite(v) for v in xy)
        ):
            raise ValueError("无效的桌面干预")
        if i in self.locked or (not self.drag and self.e.objects[i, 2] > 0.055):
            raise ValueError("该物体已被夹持，请拖动其他桌面物体")
        if not self.drag:
            self.drag = dict(
                index=i,
                stage=self.stage,
                before=self.e.objects[:, :2].tolist(),
                path=[],
            )
        if self.drag["index"] != i:
            raise ValueError("请先松开当前物体")
        xy = np.clip(xy, [-0.35, -0.25], [0.35, 0.25])
        self.drag["path"].append(xy.tolist())
        pull(self.e, i, xy, release, offset=12)
        self.e.record()
        if not release:
            # Abort a stale descent immediately while the operator is dragging.
            # Keep a secured load closed, otherwise track the moving tag at height.
            self.stage = "干预中 · 避让与跟踪"
            p = self.command()
            for a in range(2):
                if a not in self.grasping or self.carry:
                    p[a, 2] = HIGH
            if i in self.focus and not self.locked and self.e.pose[:, 2].min() > 0.105:
                a = int(self.e.objects[i, 0] > 0)
                p[a, :2] = self.e.objects[i, :2]
            self.e.step(p)
            return
        event = self.drag
        self.drag = None
        moved = np.linalg.norm(self.e.objects[:, :2] - event["before"], axis=1)
        event.update(
            displacement_mm=(1000 * moved).round(1).tolist(),
            after=self.e.objects[:, :2].tolist(),
        )
        self.edits.append(event)
        for j in range(3):
            if moved[j] > 0.004:
                self.memory[j] = Belief()
                self.signal.pop(j, None)
        self.replans += 1
        self.log(
            f"干预 {self.replans} · 位移 {moved[i] * 1000:.0f} mm，重新扫描并调整路径"
        )
        self.stage = "复扫与重规划"
        self.runner = self.routine()
