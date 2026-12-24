"""Single-user duty desk. Inference runs outside the simulation lock."""

from pathlib import Path
from queue import Queue, Empty
from threading import Thread
import json

from . import language
from .scene import COLORS, SCENES, check, item, preset, scatter, surface, zones
from .world import DutyWorld


class DutyLab:
    def __init__(self, root="data"):
        self.save_path = Path(root) / "duty-layout.json"
        self.pending = None
        self.model = ""
        self.job = None
        self.log = []
        self.load("trace", preset("trace"))

    def load(self, scene, items):
        if len(items) > 14:
            raise ValueError("最多 14 件")
        for i, o in enumerate(items):
            check(o, items[:i])
        self.world = DutyWorld(items)
        self.scene = scene
        self.places = zones(scene)
        self.history = None
        self.plan = []
        self.current = 0
        self.paused = False
        self.message = "场景已就绪"
        self.failed = False

    def ask(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 240:
            raise ValueError("请输入 1 至 240 字指令")
        if not self.world.items:
            raise ValueError("请先添加物体")
        objects = {
            f"E{i + 1}": [
                o["name"],
                o["desc"],
                o["color"],
                o["x"],
                o["y"],
                surface(o["x"], o["y"])[0],
                {"box": "长方体", "grid": "异形", "cylinder": "圆柱体"}[o["shape"]],
            ]
            for i, o in enumerate(self.world.layout())
        }
        args = (SCENES[self.scene][0], objects, self.places, self.history, text)
        self.pending = queue = Queue()
        self.prompt = text
        self.message = "本机模型正在理解指令，首次载入可能需要一两分钟"
        self.plan = []
        self.current = 0

        def worker():
            try:
                queue.put(language.infer(*args))
            except Exception as e:
                queue.put(str(e) or "模型不可用")

        Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            result = self.pending.get_nowait()
        except Empty:
            return
        self.pending = None
        if isinstance(result, str):
            self.message = result
            return
        self.model, reply = result
        if reply["question"] or not reply["steps"]:
            self.message = reply["question"][:240] or "请补充要移动的物品及目标工位"
            self.history = [self.prompt, self.message]
            return
        try:
            self.start(reply["steps"])
        except (ValueError, TypeError, KeyError) as exc:
            self.message = str(exc)
            return
        self.history = [self.prompt, self.plan]

    def start(self, steps):
        if not 1 <= len(steps) <= 8:
            raise ValueError("每次可执行 1 至 8 步取放")
        items = self.world.layout()
        locations = {
            f"E{i + 1}": surface(o["x"], o["y"])[0] for i, o in enumerate(items)
        }
        plan = []
        for action in steps:
            key, zone = action["item"], action["to"]
            if key not in locations or zone not in self.places:
                raise ValueError("未知物体或目的地")
            i = int(key[1:]) - 1
            locations[key] = zone
            if list(locations.values()).count(zone) > 2:
                raise ValueError(self.places[zone]["name"] + "最多放两件，请先腾出位置")
            plan.append(
                dict(
                    i=i,
                    to=zone,
                    label=items[i]["name"] + " → " + self.places[zone]["name"],
                )
            )
        self.plan = plan
        self.message = "正在执行"
        self.current = 0
        self.job = self.execute()
        self.paused = False

    def execute(self):
        for step in self.plan:
            yield from self.world.transfer(step["i"], step["to"])
            self.current += 1
            self.log.insert(0, step["label"] + " · 已核验")
            self.log = self.log[:16]

    def tick(self):
        if self.pending:
            self.poll()
        if self.job and not self.paused:
            try:
                for _ in range(6):
                    next(self.job)
            except StopIteration:
                self.job = None
                self.world.phase = "就绪"
                self.message = "已核验全部落点与姿态"
            except ValueError as exc:
                self.failed = True
                self.message = str(exc)
                self.world.phase = "执行中止"
                self.job = None
                self.history = None

    def snapshot(self):
        return dict(
            scene=self.scene,
            scenes={k: v[0] for k, v in SCENES.items()},
            colors=COLORS,
            items=self.world.items,
            places=self.places,
            frame=self.world.d.qpos.round(6).tolist(),
            phase=self.world.phase,
            arm=self.world.arm,
            message=self.message,
            plan=self.plan,
            current=self.current,
            running=self.job is not None,
            thinking=self.pending is not None,
            paused=self.paused,
            failed=self.failed,
            model=self.model,
            log=self.log,
            saved=self.save_path.exists(),
        )

    def command(self, args):
        op = args["op"]
        if op == "tick":
            self.tick()
        elif op == "state":
            pass
        elif op == "pause" and self.job:
            self.paused = not self.paused
        elif op == "reset" and not self.pending:
            self.job = None
            self.load(self.scene, self.world.items)
        elif self.job or self.pending:
            raise ValueError("任务进行中，请等待或复位")
        elif op == "preset":
            scene = args["scene"]
            self.load(scene, preset(scene))
            self.log = []
        elif op == "restore":
            saved = json.loads(self.save_path.read_text(encoding="utf8"))
            self.load(saved["scene"], [item(o) for o in saved["items"]])
            self.log = []
        elif self.failed and op != "shuffle":
            raise ValueError("请复位或重新打散后继续")
        elif op == "ask":
            self.ask(args["text"])
        elif op == "manual":
            self.start([args])
            self.history = None
        elif op == "save":
            layout = dict(scene=self.scene, items=self.world.layout())
            self.save_path.parent.mkdir(exist_ok=True, parents=True)
            temp = self.save_path.with_suffix(".tmp")
            temp.write_text(json.dumps(layout, ensure_ascii=False), encoding="utf8")
            temp.replace(self.save_path)
            self.message = "已在本机保存当前布局"
        else:
            items = self.world.layout()
            if op == "add":
                items.append(item(args["value"]))
            elif op == "shuffle":
                items = scatter(items)
            elif op in ("edit", "remove", "move"):
                i = args["i"]
                if type(i) is not int or not 0 <= i < len(items):
                    raise ValueError("无效物体")
                if op == "remove":
                    items.pop(i)
                elif op == "move":
                    items[i] = item(dict(items[i], x=args["x"], y=args["y"]))
                else:
                    items[i] = item(args["value"])
            else:
                raise ValueError("未知操作")
            self.load(self.scene, items)
        return self.snapshot()
