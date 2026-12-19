"""Single-user dialogue and closed-loop tabletop controller."""

import random
from math import dist

from shifang.legacy.assistant.intent import Dialogue
from shifang.legacy.assistant.planner import plan, targets
from shifang.legacy.assistant.tabletop import (
    NAMES,
    SLOTS,
    ZONES,
    Camera,
    Table,
    slot_of,
)


class Assistant:
    def __init__(self):
        self.camera = Camera()
        self.dialogue = Dialogue()
        self.messages = []
        self.history = []
        self.job = None
        self.pending = None
        self.reset(0)
        self.say("想喝水、吃点东西，还是收拾桌面？告诉我就好。")

    def reset(self, seed):
        layout = list(range(6))
        if seed:
            random.Random(seed).shuffle(layout)
        self.table = Table(layout)
        self.fresh = True
        self.stage = "idle"
        self.motion = None
        self.paused = False
        self.dialogue.pending = ()
        self.dialogue.last = ()
        self.error = None
        self.path = []
        self.seed = seed
        self.observe()

    def observe(self):
        self.points = self.camera.read(self.table)
        self.slots = tuple(
            slot_of(self.points[i]) if i in self.points else None for i in range(6)
        )
        return None not in self.slots and len(set(self.slots)) == 6

    def say(self, text, choices=(), user=False):
        self.messages.append(dict(text=text, choices=choices, user=user))

    def ask(self, text):
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 100:
            raise ValueError("请输入 1 到 100 个字。")
        self.say(text, user=True)
        request = self.dialogue.parse(text)
        if request.kind == "say":
            self.say(request.message, request.choices)
            return
        if self.job:
            if self.stage == "approach":
                self.finish("changed", "已停止靠近原目标。")
            else:
                self.pending = (request, text)
                self.paused = False
                self.say(
                    "会先放稳手里的物品，再停止原任务。"
                    if request.kind == "cancel"
                    else "我会先放稳当前物品，再按新要求执行。"
                )
                return
        if request.kind == "cancel":
            self.say("已取消，不再继续取物。")
        else:
            self.begin(request, text)

    def begin(self, request, text):
        if not self.observe():
            self.say("有物品偏离可识别位置，请点「复位」后再试。")
            return
        self.goals = targets(request, self.slots)
        self.fresh = False
        self.job = dict(
            text=text,
            scene=self.seed,
            kind=request.kind,
            goals=self.goals,
            start=self.slots,
            steps=[],
            replans=0,
            disturbances=0,
            scans=self.camera.count,
        )
        self.paused = False
        self.error = None
        self.path = plan(self.slots, self.goals)
        if self.path:
            names = "、".join(NAMES[i] for i in request.items)
            if request.kind == "serve":
                self.say("我来把" + names + "送到你面前的取物区。")
            else:
                self.say(
                    "我来按饮品、食品和日用品分区整理。"
                    if len(request.items) > 2
                    else "我来把" + names + "放回原位。"
                )
        self.next_move()

    def next_move(self):
        if not self.path:
            msg = (
                "物品已经归位。"
                if self.job["kind"] == "home"
                else "，".join(f"{NAMES[i]}在{ZONES[s]}" for i, s in self.goals.items())
                + "。"
            )
            self.finish("done", msg)
            return
        self.item, self.dest = self.path[0]
        self.pick = self.points[self.item][:2]
        self.stage = "approach"
        self.motion = self.table.approach(self.pick)

    def finish(self, result, msg):
        self.job.update(
            result=result, scans=self.camera.count - self.job["scans"], end=self.slots
        )
        self.history.append(self.job)
        self.job = None
        self.stage = "idle"
        self.motion = None
        self.path = []
        self.paused = False
        self.say(msg)
        if self.pending:
            request, text = self.pending
            self.pending = None
            if request.kind != "cancel" and result != "failed":
                self.begin(request, text)

    def retry(self, reason):
        self.job["replans"] += 1
        if self.job["replans"] > 2 or not self.observe():
            self.error = reason
            self.finish("failed", reason + "。已停止，请复位后重试。")
            return
        self.say(reason + "，已重新定位并调整计划。")
        self.path = plan(self.slots, self.goals)
        self.next_move()

    def advance(self):
        if self.stage == "approach":
            if (
                not self.observe()
                or dist(self.points[self.item][:2], self.pick) > 0.012
            ):
                self.retry("检测到目标位置变化")
                return
            self.stage = "grip"
            self.motion = self.table.interact(False)
        elif self.stage == "grip":
            held = self.camera.read(self.table).get(self.item)
            if not held or held[2] < 0.12 or dist(held[:2], self.pick) > 0.036:
                self.stage = "release"
                self.motion = self.table.interact(True)
                return
            self.stage = "carry"
            self.motion = self.table.approach(SLOTS[self.dest])
        elif self.stage == "carry":
            self.stage = "place"
            self.motion = self.table.interact(True)
        elif self.stage == "release":
            self.retry("夹取没有成功")
        elif self.stage == "place":
            if not self.observe() or self.slots[self.item] != self.dest:
                self.retry("放置位置有偏差")
                return
            self.job["steps"].append((self.item, self.dest))
            if self.pending:
                self.finish("changed", "已放稳，原计划结束。")
                return
            self.path = plan(self.slots, self.goals)
            self.next_move()

    def tick(self):
        if not self.job or self.paused:
            return
        for _ in range(4):
            if next(self.motion, None) is None:
                self.advance()
                return

    def command(self, op, args):
        if op == "send":
            self.ask(args["text"])
        elif op == "tick":
            self.tick()
        elif op == "pause" and self.job:
            self.paused = not self.paused
        elif op == "disturb" and self.stage == "approach":
            # Move only in response to an explicit user action. Keep the old plan
            # so the next observation must detect the displacement independently.
            current = self.camera.read(self.table)
            occupied = [slot_of(p) for p in current.values()]
            slot = next(s for s in (8, 9, *range(6)) if s not in occupied)
            self.table.relocate(self.item, slot)
            self.job["disturbances"] += 1
            self.say("已把" + NAMES[self.item] + "挪到" + ZONES[slot] + "。", user=True)
        elif op == "layout" and not self.job:
            self.reset(int(args["seed"]))
            self.say("桌面已重新布置。" if self.seed else "六件物品已复位。")
        elif op != "state":
            raise ValueError("当前阶段无法执行此操作。")
        return self.state()

    def state(self):
        return dict(
            q=self.table.frame(),
            names=NAMES,
            coords=SLOTS,
            zones=ZONES,
            fresh=self.fresh,
            slots=self.slots,
            stage=self.stage,
            paused=self.paused,
            seed=self.seed,
            scans=self.camera.count,
            plan=self.path,
            job=self.job,
            history=self.history,
            messages=self.messages,
            defaults=self.dialogue.defaults,
            error=self.error,
            points=self.points,
        )
