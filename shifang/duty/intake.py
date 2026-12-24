"""Fictional sealed-property intake. One active exercise, one local journal per batch."""

from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import json
import random
import uuid

import numpy as np

from . import language
from .scene import PLACES, COLORS, item, number
from .world import DutyWorld

STATIONS = {**PLACES, "B": (260, -205, 32)}
NAMES = {"L": "A 库位", "H": "复核秤", "R": "异常暂存", "D": "退回区", "B": "B 库位"}
LIMIT = 5
SCENARIOS = ("normal", "weight", "seal", "wrong", "missing", "blind")
PACKS = [
    ("移动硬盘", "商铺监控录像", 186, 54, 77, 40),
    ("移动硬盘", "停车场录像", 163, 54, 77, 40),
    ("钥匙串", "门禁钥匙及卡片", 92, 61, 47, 33),
]


def field(value, label, limit=24):
    if (
        not isinstance(value, str)
        or not 1 <= len(value.strip()) <= limit
        or not value.isprintable()
    ):
        raise ValueError(f"请填写{label}，最多 {limit} 字")
    return value.strip()


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def prepare(scenario, seed):
    if scenario not in SCENARIOS or type(seed) is not int or not 0 <= seed <= 999999:
        raise ValueError("请检查批次参数")
    rng = random.Random(seed)
    if scenario == "blind":
        scenario = rng.choice(SCENARIOS[:-1])
    anomaly = rng.randrange(3)
    packages = []
    rows = []
    positions = [(-253, 9), (1, -49), (232, 28)]
    rng.shuffle(positions)
    for i, (kind, desc, mass, w, d, h) in enumerate(PACKS):
        issue = scenario if i == anomaly else "normal"
        code = f"WP-{seed % 1000:03}-{i + 1:02}"
        seal = f"F{rng.randrange(10000, 99999)}"
        while any(r["seal"] == seal for r in rows):
            seal = f"F{rng.randrange(10000, 99999)}"
        declared = mass + rng.randint(-8, 8)
        rows.append(
            dict(
                code=code,
                kind=kind,
                desc=desc,
                seal=seal,
                declared=declared,
                status="待核对",
                location="待接收",
                weight=None,
                reason="",
            )
        )
        if issue == "missing":
            continue
        x, y = positions[i]
        observed = code if issue != "wrong" else f"WP-{(seed + 1) % 1000:03}-{i + 1:02}"
        actual = declared + (
            rng.choice([-24, 32]) if issue == "weight" else rng.randint(-2, 2)
        )
        obj = item(
            dict(
                name=observed,
                desc=desc,
                color="银白",
                shape="box",
                w=w,
                d=d,
                h=h,
                mass=actual,
                mu=round(rng.uniform(0.58, 1.04), 2),
                x=x + rng.randint(-18, 18),
                y=y + rng.randint(-14, 14),
                yaw=rng.randint(-60, 60),
            )
        )
        packages.append(dict(obj, seal=seal, broken=issue == "seal"))
    rng.shuffle(packages)
    return rows, packages


def imported(data, seed):
    """Parse separately authored manifest and sealed parcels; never infer mass from the list."""
    if not isinstance(data, dict) or type(seed) is not int or not 0 <= seed <= 999999:
        raise ValueError("请检查文件及场景编号")
    for key in ("manifest", "parcels"):
        entries = data.get(key)
        if (
            not isinstance(entries, list)
            or not 1 <= len(entries) <= 4
            or not all(isinstance(a, dict) for a in entries)
        ):
            raise ValueError("清单和实物各需 1 至 4 条记录")
        for prop in ("code", "seal"):
            if len({field(a.get(prop), "编号与封签号", 16) for a in entries}) != len(
                entries
            ):
                raise ValueError("同一列表内编号和封签号不可重复")
    rows = [
        dict(
            code=a["code"].strip(),
            seal=a["seal"].strip(),
            kind=field(a.get("kind"), "品名"),
            desc=field(a.get("desc"), "特征", 40),
            declared=number(a.get("declared"), 25, 400),
            status="待核对",
            location="待接收",
            weight=None,
            reason="",
        )
        for a in data["manifest"]
    ]
    rng = random.Random(seed)
    slots = [(-270, -40), (-92, 35), (90, -38), (268, 35)]
    rng.shuffle(slots)
    packages = []
    for a, (x, y) in zip(data["parcels"], slots):
        seal = a["seal"].strip()
        if type(a.get("broken", False)) is not bool:
            raise ValueError("broken 须为 true 或 false")
        if not any(r["seal"] == seal for r in rows):
            rows.append(
                dict(
                    code=a["code"].strip(),
                    seal=seal,
                    kind="单外物品",
                    desc="封签未登记",
                    declared=None,
                    status="待核对",
                    location="待接收",
                    weight=None,
                    reason="",
                )
            )
        obj = item(
            dict(
                name=a["code"].strip(),
                color="银白",
                shape="box",
                w=a.get("w", 54),
                d=a.get("d", 72),
                h=a.get("h", 40),
                mass=a.get("mass"),
                mu=a.get("mu", 0.81),
                x=x,
                y=y,
                yaw=rng.randint(-55, 55),
            )
        )
        packages.append(dict(obj, seal=seal, broken=a.get("broken", False)))
    return rows, packages


class Intake:
    def __init__(self, root):
        self.root = Path(root) / "intake"
        self.pending = None
        self.job = None
        self.new("weight", 27)

    def new(self, scenario, seed, data=None):
        self.rows, packages = (
            imported(data, seed) if scenario == "custom" else prepare(scenario, seed)
        )
        self.world = DutyWorld(packages, STATIONS)
        self.seed = seed
        self.scenario = scenario
        self.order = list(range(len(self.rows)))
        self.stage = "draft"
        self.events = []
        self.header = {}
        self.batch = ""
        self.focus = None
        self.paused = False
        self.message = "对照交接清单，填写交出人和接收人代号。"
        self.readings = []
        self.history = None
        self.model = ""
        self.sensor = random.Random(seed + 100)

    def event(self, action, detail, actor="双臂工作站", **data):
        self.events.append(
            dict(at=now(), actor=actor, action=action, detail=detail, **data)
        )
        self.persist()

    def report(self):
        return dict(
            batch=self.batch,
            stage=self.stage,
            header=self.header,
            seed=self.seed,
            scenario=self.scenario,
            tolerance_g=LIMIT,
            rows=self.rows,
            events=self.events,
            model=self.model,
            expected=sum(row["declared"] is not None for row in self.rows),
            received=sum(row["status"] == "已入位" for row in self.rows),
        )

    def persist(self):
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / (self.batch + ".json")
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.report(), ensure_ascii=False, indent=2), encoding="utf8"
        )
        temp.replace(path)

    def archive(self):
        return sorted((p.stem for p in self.root.glob("IN-*.json")), reverse=True)

    def scan(self, row):
        # Simulated reader returns the external tag, not the manifest position.
        return next(
            (i for i, obj in enumerate(self.world.items) if obj["seal"] == row["seal"]),
            None,
        )

    def begin(self, args):
        info = {
            k: field(args.get(k), v)
            for k, v in (
                ("case", "案件编号"),
                ("source", "移交单位"),
                ("cause", "案由"),
                ("sender", "交出人代号"),
                ("receiver", "接收人代号"),
            )
        }
        if info["sender"].casefold() == info["receiver"].casefold():
            raise ValueError("交出人和接收人须使用不同代号")
        self.header = info
        self.batch = datetime.now().strftime("IN-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.stage = "processing"
        self.event(
            "移交登记",
            f"{info['source']} · 应收 {sum(r['declared'] is not None for r in self.rows)} 件，现场 {len(self.world.items)} 件",
            info["sender"],
            order=[self.rows[i]["code"] for i in self.order],
            instruction=self.history,
        )
        self.next_item()

    def next_item(self):
        self.focus = next(
            (i for i in self.order if self.rows[i]["status"] == "待核对"), None
        )
        self.readings = []
        if self.focus is None:
            self.stage = "sign"
            self.message = "请核对实收、暂存及未收件数，再由接收人确认。"
            self.event("清点完成", self.message)
            return
        row = self.rows[self.focus]
        i = self.scan(row)
        self.stage = "processing"
        self.world.phase = "核对标签"
        row["observed"] = None
        if i is None:
            row["location"] = "未见实物"
            self.review("清单有记录，现场缺件")
            return
        obj = self.world.items[i]
        row["observed"] = dict(code=obj["name"], seal=obj["seal"], broken=obj["broken"])
        self.event("模拟扫码", obj["name"] + " · " + obj["seal"], expected=row["code"])
        if row["declared"] is None:
            self.review("清单外封装件，不得自动入库")
        elif obj["name"] != row["code"]:
            self.review("实物编号与交接单不符")
        elif obj["broken"]:
            self.review("封签破损，原位停止")
        else:
            self.stage = "processing"
            row["status"] = "送秤中"
            self.message = row["code"] + " · 编号与封签相符，正在复核毛重"
            self.job = self.weigh(i, True)

    def review(self, why):
        row = self.rows[self.focus]
        self.stage = "review"
        self.message = why
        self.world.phase = "等待人工复核"
        row.update(status="待复核", reason=why)
        self.event("暂停接收", row["code"] + " · " + why, location=row["location"])

    def weigh(self, i, move):
        row = self.rows[self.focus]
        if move:
            if abs(self.world.scale_force()) > 0.03:
                raise ValueError("秤未清空")
            yield from self.world.transfer(i, "H", slot=0)
            row["location"] = "复核秤"
        self.world.phase = "稳定读数"
        self.readings = []
        # Independent electronic noise in grams. The only input is the platform reaction.
        for _ in range(18):
            self.world.step(np.column_stack((self.world.pose, self.world.yaw)))
            g = self.world.scale_force() * 1000 / 9.81 + self.sensor.gauss(0, 0.65)
            self.readings.append(round(g, 2))
            yield
        weight = round(float(np.median(self.readings)), 1)
        if np.std(self.readings) > 2 or weight <= 0:
            raise ValueError("读数不稳定，无法确认称量")
        delta = round(weight - row["declared"], 1)
        row.update(weight=weight, delta=delta)
        self.event(
            "称重复核",
            f"{row['code']} · {weight} g，差值 {delta:+} g",
            samples_g=self.readings.copy(),
        )
        if abs(delta) > LIMIT:
            self.review(f"毛重差 {delta:+} g，超出 ±{LIMIT} g")
            return
        row["reason"] = ""
        index = sum(r["status"] == "已入位" for r in self.rows)
        yield from self.place(i, "L" if index < 2 else "B", -1 if index % 2 == 0 else 1)

    def place(self, i, station, slot):
        row = self.rows[self.focus]
        location = NAMES[station] + (" 01" if slot < 0 else " 02")
        row["status"] = "转运中"
        self.message = row["code"] + " → " + location
        yield from self.world.transfer(i, station, slot=slot)
        status = {"R": "已暂存", "D": "已退回"}.get(station, "已入位")
        row.update(location=location, status=status)
        self.event(
            "落点核验",
            row["code"] + " · " + location,
            position_mm=(self.world.objects[i, :3] * 1000).round(1).tolist(),
        )
        self.next_item()

    def decide(self, args):
        row = self.rows[self.focus]
        choice = args.get("choice")
        i = self.scan(row)
        if choice == "repeat" and row["location"] == "复核秤":
            self.stage = "processing"
            self.message = "正在重新采样"
            self.event("请求复称", row["code"], self.header["receiver"])
            self.job = self.weigh(i, False)
            return
        note = field(args.get("note"), "复核意见", 100)
        if row["location"] == "复核秤":
            if choice not in ("R", "D"):
                raise ValueError("超差件仅可暂存或退回")
        elif choice != "exclude":
            raise ValueError("缺件、错件或破损件须原位登记")
        if choice in ("R", "D"):
            slot = next(
                (
                    n
                    for n in (-1, 1)
                    if not any(
                        r["location"] == NAMES[choice] + (" 01" if n < 0 else " 02")
                        for r in self.rows
                    )
                ),
                None,
            )
            if slot is None:
                raise ValueError("该工位已满，请选择另一种处置")
        row["note"] = note
        self.event(
            "人工复核",
            row["code"] + " · " + note,
            self.header["receiver"],
            decision=choice,
        )
        if choice == "exclude":
            row["status"] = "缺件" if i is None else "拒收"
            if i is not None:
                row["location"] = "原位待移交方处理"
            self.next_item()
        else:
            self.stage = "processing"
            self.job = self.place(i, choice, slot)

    def prioritize(self, text):
        text = field(text, "指令", 180)
        objects = {
            f"E{k + 1}": [r["kind"], r["desc"] + " " + r["code"]]
            for k, r in enumerate(self.rows)
        }
        self.pending = q = Queue()
        self.message = "本机模型正在解析优先顺序"

        def worker():
            try:
                model, plan = language.infer(
                    "交接单核验排序", objects, {"H": "复核秤"}, self.history, text
                )
                q.put((model, plan, text))
            except Exception as exc:
                q.put(str(exc))

        Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            reply = self.pending.get_nowait()
        except Empty:
            return
        self.pending = None
        if isinstance(reply, str):
            self.message = reply
            return
        self.model, plan, text = reply
        if plan["question"] or not plan["steps"]:
            self.message = plan["question"] or "请指定优先复核的物品"
        else:
            ids = {f"E{k + 1}": k for k in self.order}
            try:
                requested = [ids[a["item"]] for a in plan["steps"] if a["to"] == "H"]
            except (TypeError, KeyError):
                requested = []
            if len(set(requested)) != len(plan["steps"]):
                self.message = "无法识别核验顺序，请重新指定"
                return
            self.order = requested + [k for k in self.order if k not in requested]
            self.message = "已调整顺序，全部物品仍须逐件核验。"
        self.history = [text, self.message]

    def tick(self):
        if self.pending:
            self.poll()
        if self.job and not self.paused:
            for _ in range(7):
                job = self.job
                try:
                    next(job)
                except StopIteration:
                    if self.job is job:
                        self.job = None
                    break
                except ValueError as exc:
                    self.rows[self.focus].update(
                        status="转运中断", location="待现场确认"
                    )
                    self.abort(str(exc))
                    break

    def abort(self, reason):
        if self.job and self.focus is not None:
            self.rows[self.focus].update(status="转运中断", location="待现场确认")
        self.stage = "aborted"
        self.job = None
        self.paused = False
        self.message = "批次中止 · " + reason
        self.world.phase = "已停止"
        self.event(
            "中止",
            reason,
            self.header["receiver"],
            frame=self.world.d.qpos.round(5).tolist(),
        )

    def snapshot(self):
        return dict(
            **self.report(),
            order=self.order,
            focus=self.focus,
            readings=self.readings,
            items=[
                {k: v for k, v in o.items() if k not in ("mass", "mu")}
                for o in self.world.items
            ],
            colors=COLORS,
            frame=self.world.d.qpos.round(6).tolist(),
            phase=self.world.phase,
            arm=self.world.arm,
            places={
                k: dict(x=x, y=y, z=z, name=NAMES[k])
                for k, (x, y, z) in STATIONS.items()
            },
            message=self.message,
            thinking=self.pending is not None,
            running=self.job is not None,
            paused=self.paused,
            archive=self.archive() if not self.job else [],
        )

    def command(self, args):
        op = args["op"]
        if op == "report" and args.get("batch") in self.archive():
            return json.loads(
                (self.root / (args["batch"] + ".json")).read_text(encoding="utf8")
            )
        if op == "tick":
            self.tick()
        elif op == "state":
            pass
        elif self.pending:
            raise ValueError("正在解析顺序")
        elif op == "new" and self.stage in ("draft", "closed", "aborted"):
            self.new(args["scenario"], args["seed"], args.get("data"))
        elif op == "order" and self.stage == "draft":
            self.prioritize(args.get("text"))
        elif op == "begin" and self.stage == "draft":
            self.begin(args)
        elif op == "pause" and self.job:
            self.paused = not self.paused
        elif op == "abort" and self.stage in ("processing", "review", "sign"):
            self.abort(field(args.get("note"), "中止原因", 100))
        elif (
            op == "decide"
            and self.stage == "review"
            and args.get("code") == self.rows[self.focus]["code"]
        ):
            self.decide(args)
        elif op == "sign" and self.stage == "sign":
            if field(args.get("operator"), "接收人代号") != self.header["receiver"]:
                raise ValueError("代号与登记的接收人不符")
            self.stage = "closed"
            self.message = "接收人已确认，交接记录已保存至本机。"
            self.world.phase = "批次完成"
            self.event("签收确认", self.message, self.header["receiver"])
        else:
            raise ValueError("当前批次状态不允许这项操作")
        return self.snapshot()
