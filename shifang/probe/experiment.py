"""Blind manipulation experiment. Only the experiment harness holds the answer key."""

import hashlib
import random
from copy import deepcopy
from math import dist
from statistics import mean, pstdev

from shifang.contact.inference import LETTERS, Belief, Explorer
from shifang.contact.learned_policy import LearnedExplorer, force_gate
from shifang.contact.model import BUNDLED
from shifang.contact.slip import SLIP, SlipNet
from shifang.physics.probe_world import GRIPS, LIFT, STATIONS, TRAY, Rig
from shifang.physics.sim import HIGH, LOW, OPEN
from shifang.probe.workspace_scene import WorkspaceScene
from shifang.push.model import PUBLISHED

DEFAULT = dict(
    push_policy="network",
    items=-1,
    layout_seed=42,
    errors=0,
    loads=[0, 140, 360],
    friction=[1.25, 1.15, 1.1],
    noise=0.035,
    budget=6,
    shape="cup",
    target=200,
    objective="threshold",
    strategy="active",
    seed=42,
)


def validate(config):
    c = {**DEFAULT, **config}
    for key, lo, hi in [("loads", 0, 480), ("friction", 0.5, 1.5)]:
        if (
            not isinstance(c[key], list)
            or len(c[key]) != 3
            or not all(lo <= x <= hi for x in c[key])
        ):
            raise ValueError("三个工位的参数超出范围")
    if not (
        0 <= c["noise"] <= 0.3
        and 0 <= c["errors"] <= 2
        and 10 <= c["target"] <= 470
        and type(c["budget"]) is int
        and 1 <= c["budget"] <= 12
        and type(c["items"]) is int
        and c["items"] in (-1, 0, 4, 8)
        and type(c["layout_seed"]) is int
        and 0 <= c["layout_seed"] <= 2**32 - 1
        and type(c["seed"]) is int
        and 0 <= c["seed"] <= 2**32 - 1
    ):
        raise ValueError("检查载荷目标、噪声、随机种子和预算")
    if (
        c["shape"] not in ("cup", "box")
        or c["push_policy"] not in ("network", "rule", "local")
        or c["objective"] not in ("threshold", "max")
        or c["strategy"]
        not in (
            "active",
            "fixed",
            "force_only",
            "learned",
            "local",
            "slip",
            "retry_force",
        )
    ):
        raise ValueError("实验配置无效")
    if c["strategy"] in ("slip", "retry_force") and c["items"] != -1:
        raise ValueError("滑移估重与复测力对照仅适用于固定工位")
    return {k: c[k] for k in DEFAULT}


class Experiment(WorkspaceScene):
    def __init__(self):
        self.local_push = None
        self.local_weights = None
        self.banks = {}
        self.runs = []
        self.prepare(DEFAULT, False)

    def prepare(self, config, forget, staged=None):
        config = validate(config)
        path_push = {"network": PUBLISHED, "rule": None, "local": self.local_push}[
            config["push_policy"]
        ]
        if config["push_policy"] == "local" and (
            not path_push or not path_push.exists()
        ):
            raise ValueError("请先在推障训练页训练本机模型")
        self.push_path = path_push
        path = BUNDLED if config["strategy"] == "learned" else self.local_weights
        if config["strategy"] in ("learned", "local") and (
            not path or not path.exists()
        ):
            raise ValueError("未找到模型权重，请先完成训练")
        self.bank = (
            config["strategy"],
            config["shape"],
            config["items"],
            path if config["strategy"] == "local" else None,
        )
        self.c = config
        self.rig = Rig(
            config["loads"],
            config["friction"],
            config["shape"],
            config["seed"],
            config["noise"],
            config["errors"],
            config["items"],
            config["layout_seed"],
            staged,
        )
        self.staged = staged
        self.carrying = False
        self.clearing = False
        self.pushes = []
        self.drag = None
        self.interventions = []
        self.initial_pose = self.rig.d.qpos[6:].tolist()
        self.blocked = {}
        self.tray_busy = False
        self.risks = [None] * 3
        self.memory = (
            deepcopy(self.banks[self.bank])
            if not forget and self.bank in self.banks
            else [Belief() for _ in STATIONS]
        )
        for b in self.memory:
            b.decay()
        self.learned = config["strategy"] in ("learned", "local")
        self.weight_id = (
            hashlib.sha256(path.read_bytes()).hexdigest() if self.learned else None
        )
        self.slip = SlipNet() if config["strategy"] == "slip" else None
        if self.slip:
            self.weight_id = hashlib.sha256(SLIP.read_bytes()).hexdigest()
        if self.learned:
            self.policy = LearnedExplorer(
                self.memory, config["objective"], config["target"], path
            )
            if config["items"] >= 0:
                self.policy.force_limit = force_gate(path)
        else:
            mode = config["strategy"]
            self.policy = Explorer(
                self.memory,
                config["objective"],
                config["target"],
                "active" if mode in ("slip", "retry_force") else mode,
            )
        self.prior = self.policy.snapshot()
        self.samples = []
        self.events = []
        self.trace = []
        self.count = 0
        self.stage = "待机"
        self.focus = None
        self.result = None
        self.status = "ready"
        self.visible = False
        self.current = None
        self.scan()
        self.log(
            "标定",
            f"深度相机发现 {sum(p is not None for p in self.depth)} 个样本，当前可接近 {len(self.centers)} 个。",
        )

    def scan(self):
        if self.c["items"] >= 0:
            return self.inspect_table()
        self.centers = {}
        self.depth = []
        for i, station in enumerate(STATIONS):
            p = self.rig.scan(station)
            self.depth.append(p)
            if p is not None and abs(p[2] - 0.05) < 0.009:
                self.centers[i] = p[:2]

    def log(self, tag, message):
        self.events.append(dict(t=round(self.rig.d.time, 2), tag=tag, message=message))

    def motion(self, stage, sequence, xy, record=False):
        self.stage = stage
        values = []
        for force in sequence:
            values.append(force)
            lift = (self.rig.height(xy) - 0.05) * 1000
            self.current = [
                round(self.rig.d.time, 3),
                round(force - self.rig.tare, 4),
                round(lift, 2),
            ]
            if record:
                self.trace.append(self.current)
            yield
        return values

    def move(self, stage, xy, z, grip, n, record=False):
        return (
            yield from self.motion(stage, self.rig.move(xy, z, grip, n), xy, record)
        )

    def probe(self, i, level):
        xy = self.centers[i]
        grip = GRIPS[level]
        self.count += 1
        self.trace = []
        self.log(
            "动作",
            f"{LETTERS[i]} · "
            + ("轻夹", "增强夹持", "二档夹持", "三档夹持")[level]
            + "，试提 22 mm。",
        )
        yield from self.motion("接近目标", self.rig.travel(xy), xy)
        yield from self.move("空载校准", xy, LOW + LIFT, OPEN, 18)
        zero = yield from self.move("空载校准", xy, LOW + LIFT, OPEN, 10)
        self.rig.tare = mean(zero[-6:])
        yield from self.move("下降", xy, LOW, OPEN, 10, True)
        yield from self.move("夹持", xy, LOW, grip, 12, True)
        yield from self.move("试提", xy, LOW + LIFT, grip, 18, True)
        hold = yield from self.move("稳态测量", xy, LOW + LIFT, grip, 12, True)
        force = mean(hold[-6:]) - self.rig.tare
        lift = mean(row[2] for row in self.trace[-6:])
        scatter = pstdev(hold[-6:])
        prediction = None
        if self.learned:
            accepted, reason = self.policy.observe(i, level, self.trace)
            prediction = self.policy.prediction
        elif level == 1 and self.c["strategy"] in ("slip", "retry_force"):
            # Same first probe, retry and transfer as active. Only the estimator changes.
            self.policy.retry = None
            if self.slip:
                grams = float(self.slip.predict([row[1:] for row in self.trace]))
                sd = float(self.slip.params["residual_sd"])
                prediction = dict(estimator="slip", mass=grams, sd=sd)
                label = "滑移网络估重"
            else:
                grams = force * 1000 / 9.81 - 90
                sd = max(3.0, self.c["noise"] * 1000 / 9.81 * (2 / 6) ** 0.5)
                label = "复测末段测力估重"
            accepted, reason = self.policy.fuse(i, level, grams, sd)
            reason = label + "，" + reason
        else:
            accepted, reason = self.policy.update(
                i, level, force, lift, scatter, self.c["noise"]
            )
        b = self.memory[i]
        msg = f"{LETTERS[i]} · {lift:.1f} mm / {force:.2f} N。{reason}".replace(
            "-0.0 mm", "0.0 mm"
        )
        if accepted:
            msg += f"，净载荷 {b.mean:.1f} g。"
        self.log(
            "修正" if b.change is not None else "更新" if accepted else "拒收", msg
        )
        self.samples.append(
            dict(
                i=i,
                grip=level,
                force=force,
                lift=lift,
                variation=scatter,
                accepted=accepted,
                prediction=prediction,
                scores=self.policy.scores.copy()
                if self.policy.strategy == "active"
                else {},
                estimate=b.mean if accepted else None,
                reason=reason,
                trace=self.trace,
                beliefs=self.policy.snapshot(),
            )
        )
        yield from self.move("放回", xy, LOW, grip, 16)
        yield from self.move("松开", xy, LOW, OPEN, 10)
        yield from self.move("撤回", xy, HIGH, OPEN, 18)

    def deliver(self, i):
        xy = self.centers[i]
        grip = GRIPS[1]
        yield from self.motion("接近目标", self.rig.travel(xy), xy)
        self.carrying = True
        yield from self.move("下降", xy, LOW, OPEN, 20)
        yield from self.move("夹持", xy, LOW, grip, 12)
        yield from self.move("搬运前检查", xy, HIGH, grip, 28)
        if self.rig.height(xy) < 0.12:
            yield from self.move("松开", xy, HIGH, OPEN, 8)
            return False
        yield from self.motion("转移至交付区", self.rig.travel(TRAY), TRAY)
        yield from self.move("放置", TRAY, 0.035, grip, 26)
        yield from self.move("释放", TRAY, 0.035, OPEN, 12)
        yield from self.move("撤回", TRAY, HIGH, OPEN, 20)
        return self.rig.verify_delivery()

    def routine(self):
        while True:
            self.scan()
            distances = {
                i: dist(self.rig.pose[:2], xy) for i, xy in self.centers.items()
            }
            action, i, grip, why = self.policy.decide(distances)
            self.focus = i
            plan = self.clearance_plan(action)
            if plan:
                yield from self.clear_path(plan)
                continue
            if (action == "deliver" and self.tray_busy) or (
                action == "stop" and self.blocked
            ):
                self.end("abstain", "未找到可行的清障路径或已达到清障上限，本轮停止。")
                return
            if action == "probe" and self.count >= self.c["budget"]:
                self.status = "budget"
                self.stage = "等待授权"
                self.log("请求", "预算已用完。可以追加一次试探，或结束本轮。")
                yield
                continue
            self.log("决策", why)
            if action == "stop":
                self.end("abstain", why)
                return
            if action == "deliver":
                ok = yield from self.deliver(i)
                self.end(
                    "delivered" if ok else "failed",
                    f"{LETTERS[i]} 已进入交付区。"
                    if ok
                    else "交付区未检测到直立样本。",
                )
                return
            yield from self.probe(i, grip)

    def end(self, outcome, reason):
        self.log("结束", reason)
        self.status = "finished"
        self.clearing = False
        self.carrying = False
        self.stage = "已结束"
        self.scan()
        self.banks[self.bank] = deepcopy(self.memory)
        self.result = dict(
            outcome=outcome,
            reason=reason,
            selected=self.focus if outcome in ("delivered", "failed") else None,
        )
        # Keep hidden evaluation fields out of the controller and unrevealed HTTP responses.
        self.runs.append(
            dict(
                config=deepcopy(self.c),
                weights_sha256=self.weight_id,
                push_sha256=hashlib.sha256(self.push_path.read_bytes()).hexdigest()
                if self.push_path
                else None,
                initial_pose=self.initial_pose,
                interventions=self.interventions,
                pushes=self.pushes,
                result=self.result,
                prior=self.prior,
                posterior=self.policy.snapshot(),
                events=self.events,
                samples=self.samples,
                evaluation=self.evaluate(),
            )
        )

    def evaluate(self):
        idx = self.rig.delivered_id()
        loads = self.c["loads"]
        needed = max(loads) if self.c["objective"] == "max" else self.c["target"]
        success = (
            self.result["outcome"] == "delivered"
            and idx is not None
            and loads[idx] >= needed
        )
        return dict(delivered=idx, success=success, has_target=max(loads) >= needed)

    def tick(self, n=4):
        for _ in range(n):
            if self.status != "running":
                break
            next(self.runner, None)

    def command(self, op, args):
        if self.drag and op not in ("state", "drag"):
            self.disturb(
                dict(index=self.drag["index"], xy=self.drag["path"][-1], release=True)
            )
        if op == "start" and self.status in ("ready", "finished"):
            c = validate(args.get("config", {}))
            if args.get("random"):
                rand = random.SystemRandom()
                c.update(
                    loads=rand.sample([0, 80, 160, 240, 320, 400, 480], 3),
                    friction=[round(rand.uniform(1.0, 1.45), 2) for _ in STATIONS],
                    seed=rand.randrange(2**31),
                )
            same = all(c[k] == self.c[k] for k in ("items", "layout_seed", "shape"))
            edits = self.interventions if same and self.status == "ready" else []
            self.prepare(c, args.get("forget", False), self.staged if same else None)
            self.interventions = edits
            if self.blocked:
                self.log(
                    "避让",
                    "、".join(LETTERS[i] for i in self.blocked)
                    + " 区域受阻，评估自主清障路径。",
                )
            self.runner = self.routine()
            self.status = "running"
            self.tick(1)
        elif op == "scene" and self.status in ("ready", "finished"):
            self.prepare(
                dict(
                    items=args["items"],
                    layout_seed=args["layout_seed"],
                    shape=args["shape"],
                ),
                True,
            )
        elif op == "drag":
            self.disturb(args)
        elif op == "tick":
            self.tick()
        elif op == "pause" and self.status in ("paused", "running"):
            self.status = "paused" if self.status == "running" else "running"
        elif op == "extend" and self.status == "budget" and self.c["budget"] < 12:
            self.c["budget"] += 1
            self.status = "running"
            self.log("授权", "实验员追加 1 次试探。")
        elif op == "stop" and self.status in ("budget", "running", "paused"):
            self.end("stopped", "实验员终止本轮。")
        elif op == "reveal" and self.status == "finished":
            self.visible = True
        elif op == "export" and self.status == "finished" and self.visible:
            return dict(version=1, runs=self.runs)
        elif op != "state":
            raise ValueError("当前状态不支持该操作")
        return self.state()

    def state(self):
        public = {
            k: v for k, v in self.c.items() if k not in ("loads", "friction", "seed")
        }
        return dict(
            config=public,
            status=self.status,
            stage=self.stage,
            events=self.events,
            run=len(self.runs) + int(self.status != "finished"),
            frame=self.rig.frame(),
            sim_time=round(self.rig.d.time, 3),
            blocked=self.blocked,
            risks=self.risks,
            tray_busy=self.tray_busy,
            interventions=len(self.interventions),
            carrying=self.carrying,
            clearing=self.clearing,
            push_count=len(self.pushes),
            focus=self.focus,
            count=self.count,
            depth=self.depth,
            reading=self.current,
            memory=self.policy.snapshot(),
            prior=self.prior,
            result=self.result,
            trace=self.trace,
            samples=[
                {k: v for k, v in s.items() if k != "beliefs"} for s in self.samples
            ],
            reveal=self.runs[-1]["evaluation"]
            | {"loads": self.c["loads"], "friction": self.c["friction"]}
            if self.visible
            else None,
        )
