"""Single-user experiment state. Policies never receive the support/demo label."""

import json
import time
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import numpy as np

from shifang.legacy.learning.policy import Policy, evaluate, scripted, threshold
from shifang.physics.sim import Arm, scene


def read_lines(path):
    return (
        [json.loads(row) for row in path.read_text(encoding="utf8").splitlines()]
        if path.exists()
        else []
    )


def append(path, item):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(item) + "\n")


class Lab:
    def __init__(self, root, example=False):
        self.root = Path(root)
        self.example = example
        self.folder = self.root / ("example" if example else "human")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.log = self.folder / "episodes.jsonl"
        self.models = {}
        self.episodes = read_lines(self.log)
        self.metrics = read_lines(self.folder / "metrics.jsonl")
        self.training = read_lines(self.folder / "training.jsonl")
        if example and not self.training:
            self.train("A")
        self.reset(42)

    def samples(self, mode, end=None):
        base = scripted(range(4)) if self.example else []
        return base + [
            label
            for row in self.episodes[:end]
            if row["mode"] in ("demo", mode)
            for label in row["samples"]
        ]

    def version(self, mode):
        return next((t for t in reversed(self.training) if t["mode"] == mode), None)

    def model(self, mode):
        # Until individually updated B/C/D start with the same frozen A.
        ver = self.version(mode) or self.version("A")
        if not ver:
            raise ValueError("请先示范并训练基础模型")
        key = ver["version"]
        if key not in self.models:
            self.models[key] = Policy(self.samples(ver["mode"], ver["end"]))
        return self.models[key], key

    def train(self, mode):
        if mode not in ("A", "B", "C", "D"):
            raise ValueError("策略不存在")
        samples = self.samples(mode)
        policy = Policy(samples)
        row = dict(
            version=len(self.training) + 1,
            mode=mode,
            end=len(self.episodes),
            count=len(samples),
        )
        self.models[row["version"]] = policy
        self.training.append(row)
        append(self.folder / "training.jsonl", row)

    def evaluate(self, mode):
        policy, version = self.model(mode)
        rows = evaluate(policy, [*range(10000, 10020), *range(20000, 20020)])
        result = dict(
            version=version,
            mode=mode,
            rows=rows,
            successes=sum(r["success"] for r in rows),
            lifts=sum(r["lift"] for r in rows),
        )
        self.metrics.append(result)
        append(self.folder / "metrics.jsonl", result)

    def reset(self, seed):
        if not 4 <= seed <= 9999:
            raise ValueError("场景编号应为 4 至 9999")
        self.seed = seed
        self.arm = Arm(*scene(seed))
        self.frames = [self.arm.frame()]
        self.status = "ready"
        self.mode = "demo"
        self.phase = self.asks = self.takes = 0
        self.version_id = self.spread = self.limit = None
        self.labels, self.events = [], []
        self.aim = self.arm.pose[:2].tolist()
        self.motion = None
        self.human_start = None
        self.human_time = 0.0
        self.human = False

    def start(self, mode, base):
        if mode not in ("demo", "A", "B", "C", "D") or not 0.1 <= base <= 150:
            raise ValueError("参数有误")
        if mode != "demo":
            self.net, self.version_id = self.model(mode)
        self.mode = mode
        self.limit = threshold(
            mode, base, [r for r in self.episodes if r["mode"] == mode]
        )
        self.started = time.monotonic()
        self.plan()

    def plan(self):
        self.obs = self.arm.goal if self.phase else self.arm.block()
        self.human = self.mode == "demo"
        if self.human:
            self.manual()
            return
        self.aim, self.spread = self.net.predict(self.phase, self.obs)
        ask = self.mode in ("C", "D") and self.spread > self.limit
        # Log-only counterfactual. Never expose the outcome to the policy or gate.
        branch = deepcopy(self.arm)
        branch.execute(self.aim, self.phase)
        would_fail = not (branch.success() if self.phase else branch.lifted())
        self.events.append(
            dict(
                frame=len(self.frames) - 1,
                phase=self.phase,
                kind="plan",
                point=self.aim,
                spread=self.spread,
                ask=ask,
                would_fail=would_fail,
            )
        )
        if ask:
            self.asks += 1
            self.status = "ask"
        else:
            self.go()

    def manual(self):
        if not self.human:
            self.takes += 1
        self.human = True
        self.human_start = time.monotonic()
        self.status = "manual"
        self.motion = None
        self.events.append(
            dict(frame=len(self.frames) - 1, kind="manual", phase=self.phase)
        )

    def go(self):
        if self.human:
            self.human_time += time.monotonic() - self.human_start
        self.motion = self.arm.approach(self.aim)
        self.status = "approach"

    def tick(self):
        for _ in range(2):
            frame = next(self.motion, None)
            if frame is not None:
                self.frames.append(frame)
                continue
            if self.status == "approach":
                self.status = "contact"
                self.motion = self.arm.interact(self.phase)
                return
            ok = self.arm.success() if self.phase else self.arm.lifted()
            if ok and self.human:
                self.labels.append(
                    dict(
                        obs=self.obs,
                        action=self.aim,
                        phase=self.phase,
                        seed=self.seed,
                        source="demo" if self.mode == "demo" else "correction",
                    )
                )
            if not ok or self.phase:
                self.finish(ok)
            else:
                self.phase = 1
                self.plan()
            return

    def finish(self, success):
        self.status = "won" if success else "lost"
        uid = uuid4().hex
        record = dict(
            id=uid,
            seed=self.seed,
            mode=self.mode,
            version=self.version_id,
            success=success,
            lifted=bool(self.phase),
            asks=self.asks,
            takes=self.takes,
            limit=self.limit,
            human_s=round(self.human_time, 2),
            elapsed_s=round(time.monotonic() - self.started, 2),
            samples=self.labels,
            events=self.events,
        )
        (self.folder / (uid + ".json")).write_text(json.dumps(self.frames))
        append(self.log, record)
        self.episodes.append(record)

    def command(self, op, args):
        idle = self.status in ("ready", "won", "lost")
        if op == "replay":
            row = next((r for r in self.episodes if r["id"] == args["id"]), None)
            if row is None:
                raise ValueError("找不到回放记录")
            frames = json.loads((self.folder / (row["id"] + ".json")).read_text())
            return dict(frames=frames, goal=scene(row["seed"])[1], row=row)
        if op == "reset":
            self.reset(int(args["seed"]))
        elif op == "start" and idle:
            self.reset(self.seed)
            self.start(args["mode"], float(args["base"]))
        elif op == "train" and idle:
            self.train(args["mode"])
        elif op == "eval" and idle and args["mode"] in ("A", "B", "C", "D"):
            self.evaluate(args["mode"])
        elif (
            op == "take"
            and self.status in ("approach", "ask")
            and not self.human
            and self.mode != "A"
        ):
            self.manual()
        elif op == "skip" and self.status == "ask":
            self.go()
        elif op == "confirm" and self.status == "manual":
            point = np.asarray(args["point"], dtype=float)
            if point.shape != (2,) or not np.isfinite(point).all():
                raise ValueError("坐标无效")
            self.aim = np.clip(point, [-0.31, -0.21], [0.31, 0.21]).tolist()
            self.events.append(
                dict(
                    frame=len(self.frames) - 1,
                    kind="confirm",
                    phase=self.phase,
                    point=self.aim,
                )
            )
            self.go()
        elif op == "tick" and self.status in ("approach", "contact"):
            self.tick()
        elif op != "state":
            raise ValueError("当前状态无法执行该操作")
        return self.state()

    def state(self):
        data = dict(
            q=self.frames[-1],
            goal=self.arm.goal,
            seed=self.seed,
            mode=self.mode,
            phase=self.phase,
            status=self.status,
            aim=self.aim,
            spread=self.spread,
            limit=self.limit,
            human=self.human,
            asks=self.asks,
            takes=self.takes,
            example=self.example,
        )
        if self.status in ("won", "lost", "ready"):
            data.update(
                history=self.episodes,
                metrics=self.metrics,
                training=self.training,
                count=len(self.samples("A")),
                latest=[len(self.samples(m)) for m in "ABCD"],
            )
        return data
