"""Serialized police-equipment loans. Database checkpoints follow verified physical transitions."""

from contextlib import closing
from datetime import datetime
import json
import math
import numpy as np
import mujoco as mj
from pathlib import Path
import random
from time import perf_counter
from .parallel import waves, duet, exchange
from .route import schedule, fuse
from .obstacles import cover_items, above, buffer, randomize
from .push_policy import WEIGHTS
import sqlite3

from shifang.push.model import PUBLISHED
from shifang.paths import MODELS
from shifang.push.lab import PushLab
from .scene import COLORS
from .scanner import encode, tag, scan, label_center
from .gear_world import GearWorld, STATIONS, TYPES, UPPER, SHIFT, solids, rack
from .rotary import BASES, TABLE
from .separate import select, stroke, gap, blockers, on_floor, neighbours

OUT = "已领用"
DESK = "待扫码"
RETURNED = "已归还待入库"
READY = "在库"
SCHEMA = """
CREATE TABLE IF NOT EXISTS assets(
 code TEXT PRIMARY KEY, family TEXT, cell INTEGER, status TEXT, x INTEGER, y INTEGER,
 yaw INTEGER, covered INTEGER DEFAULT 0, UNIQUE(family,cell));
CREATE TABLE IF NOT EXISTS loans(
 id INTEGER PRIMARY KEY,code TEXT REFERENCES assets(code),badge TEXT,officer TEXT,
 unit TEXT,issued TEXT,returned TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS active ON loans(code) WHERE returned IS NULL;
CREATE TABLE IF NOT EXISTS events(
 id INTEGER PRIMARY KEY,at TEXT,code TEXT,action TEXT,detail TEXT);
"""


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def operator(args):
    fields = []
    for k, label in (("badge", "警号"), ("officer", "姓名"), ("unit", "单位")):
        v = args.get(k)
        if (
            not isinstance(v, str)
            or not 1 <= len(v.strip()) <= 24
            or not v.isprintable()
        ):
            raise ValueError("请填写" + label + "，最多 24 字")
        fields.append(v.strip())
    return tuple(fields)


def loose_positions(n, seed):
    rng = random.Random(seed)
    # Seed a close pair without starting the simulation with intersecting solids.
    if seed == 57 and n == 5:
        return [
            (-173, -30, 13),
            (-111, -20, -9),
            (-290, -56, 70),
            (121, -74, -23),
            (193, 0, 42),
        ]
    layout = []
    if n >= 2:
        x, y = rng.randint(-190, 130), rng.randint(-205, 190)
        layout = [(x, y, 0), (x + rng.randint(53, 62), y + rng.randint(-10, 10), 0)]
    for _ in range(1000):
        if len(layout) == n:
            break
        x, y = rng.randint(-897, 897), rng.randint(-298, 298)
        if min(math.dist((x, y), (u * 1000, v * 1000)) for u, v in BASES) < 193:
            continue
        if all(math.dist((x, y), p[:2]) >= 108 for p in layout):
            layout.append((x, y, rng.randint(-80, 80)))
    if len(layout) < n:
        raise ValueError("随机摆放未找到无穿透的起点")
    return layout


def log(db, code, action, detail):
    db.execute(
        "INSERT INTO events(at,code,action,detail) VALUES(?,?,?,?)",
        (now(), code, action, detail),
    )


class Equipment:
    def __init__(self, root):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "equipment.sqlite3"
        self.push_path = PushLab(root).latest or PUBLISHED
        self.pushes = []
        with closing(self.connect()) as db, db:
            db.executescript(SCHEMA)
            if "pose" not in {
                r["name"] for r in db.execute("PRAGMA table_info(assets)")
            }:
                db.execute("ALTER TABLE assets ADD COLUMN pose TEXT")
                for family, (x, y, _) in STATIONS.items():
                    db.execute(
                        "UPDATE assets SET x=?,y=? WHERE family=? AND status=?",
                        (x, y, family, READY),
                    )
            if not db.execute("SELECT 1 FROM assets").fetchone():
                self.seed(db)
            if db.execute("PRAGMA user_version").fetchone()[0] < 2:
                # Move verified inventory to the enlarged fixture, retaining active loans.
                for j, f in enumerate(TYPES):
                    db.execute(
                        "UPDATE assets SET x=?,y=?,pose=NULL,yaw=0 WHERE family=? AND status=?",
                        (*STATIONS[f][:2], f, READY),
                    )
                    for cell in (2, 3):
                        db.execute(
                            "INSERT OR IGNORE INTO assets(code,family,cell,status,x,y,yaw) VALUES(?,?,?,?,?,?,0)",
                            (
                                tag(f"26{j + 1}000{cell + 1}"),
                                f,
                                cell,
                                READY,
                                *STATIONS[rack(f, cell)][:2],
                            ),
                        )
                db.execute("PRAGMA user_version=2")
                log(db, "", "扩充库位", "双排双层货架，共 16 个独立库位")
        self.job = None
        self.paused = False
        self.failed = False
        self.target = None
        self.reader = None
        self.reserved = []
        self.stress = None
        self.impact = False
        self.strategy = "learned"
        self.staged = False
        self.start_metrics()
        self.reload()
        self.message = (
            "归还台已有装备，启动扫码后逐件核销并归位。"
            if any(a["status"] in (DESK, RETURNED) for a in self.assets.values())
            else "登记系统已连接，库存已同步。"
        )

    def start_metrics(self):
        self.overlap = self.simulated = self.compute = 0.0
        self.stats = {}
        if hasattr(self, "world"):
            self.world.stats = self.stats
        self.lanes = []
        self.pairs = 0
        self.min_distance = None
        self.parallel = self.strategy != "rule"
        self.continuous = self.strategy in (
            "learned",
            "rule_route",
            "rule_tuned",
            "rule_height",
        )
        self.policy = (
            "rule"
            if self.strategy.startswith("rule")
            else "learned"
            if WEIGHTS.exists()
            else "legacy"
        )

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def seed(self, db):
        team = [
            ("P031", "林晨", "巡逻一组"),
            ("P052", "周宁", "巡逻二组"),
            ("P087", "陈海", "值班组"),
        ]
        desk = iter(loose_positions(5, 57))
        for j, family in enumerate(TYPES):
            for k in range(2):
                code = tag(f"26{j + 1}000{k + 1}")
                status = (
                    DESK if k == 0 or family == "A" else OUT if family == "D" else READY
                )
                x, y, _ = STATIONS[family]
                pose = next(desk) if status == DESK else (x, y, 0)
                db.execute(
                    "INSERT INTO assets(code,family,cell,status,x,y,yaw) VALUES(?,?,?,?,?,?,?)",
                    (code, family, k, status, *pose),
                )
                if status != READY:
                    person = team[2 if status == OUT else (j + k) % 2]
                    db.execute(
                        "INSERT INTO loans(code,badge,officer,unit,issued) VALUES(?,?,?,?,?)",
                        (code, *person, now()),
                    )
        log(db, "", "初始化", "演练库存 8 件，含 6 笔在领记录")

    def refresh(self):
        with closing(self.connect()) as db:
            self.assets = {
                r["code"]: dict(r)
                for r in db.execute("""SELECT a.*,l.badge,l.officer,l.unit,l.issued
                FROM assets a LEFT JOIN loans l ON a.code=l.code AND l.returned IS NULL ORDER BY family,cell""")
            }
            self.history = [
                dict(r)
                for r in db.execute("SELECT * FROM loans ORDER BY id DESC LIMIT 32")
            ]
            self.events = [
                dict(r)
                for r in db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 30")
            ]

    def reload(self):
        self.refresh()
        self.codes = []
        items = []
        for code, r in self.assets.items():
            if r["status"] == OUT:
                continue
            f = r["family"]
            name, desc, color, w, d, h, mass = TYPES[f]
            pose = json.loads(r["pose"]) if r["pose"] else None
            if r["status"] == READY and not pose:
                x, y, z = STATIONS[rack(f, r["cell"])]
                pose = [
                    x / 1000,
                    y / 1000,
                    ((UPPER if r["cell"] % 2 else z) + h / 2 + 0.2) / 1000,
                    1,
                    0,
                    0,
                    0,
                ]
            items.append(
                dict(
                    name=code,
                    desc=desc,
                    shape="cylinder" if f == "B" else "box",
                    color=color,
                    w=w,
                    d=d,
                    h=h,
                    mass=mass,
                    mu=0.95,
                    x=r["x"],
                    y=r["y"],
                    yaw=r["yaw"],
                    pose=pose,
                    family=f,
                    solids=solids(f),
                    bars=encode(code),
                    label_y={"A": 0, "B": 0, "C": -0.006, "D": -0.014}[f],
                    covered=bool(r["covered"]),
                )
            )
            self.codes.append(code)
        self.world = GearWorld(items, STATIONS)
        if any(o["covered"] for o in items):
            self.world = GearWorld(items + cover_items(self.world), STATIONS)
        self.world.stats = self.stats
        self.world.motion = self.strategy
        self.world.plan_empty_moves = not self.staged
        if self.stress is not None:
            randomize(self.world, self.stress)
            if self.impact:
                rng = np.random.default_rng(self.stress + 851)
                for i, c in enumerate(self.codes):
                    if self.assets[c]["status"] == DESK:
                        b = self.world.model.body(f"E{i + 1}")
                        self.world.model.geom_friction[
                            b.geomadr[0] : b.geomadr[0] + b.geomnum[0], 0
                        ] = rng.uniform(0.115, 0.32)

    def verify_racks(self, exclude=()):
        for i, code in enumerate(self.codes):
            asset = self.assets[code]
            if (
                code not in exclude
                and asset["status"] == READY
                and not self.world.within(i, asset["family"], asset["cell"])
            ):
                raise ValueError("在库装备偏离登记库位")

    def positions(self, db):
        for code, o, q in zip(self.codes, self.world.layout(), self.world.objects):
            db.execute(
                "UPDATE assets SET x=?,y=?,yaw=?,pose=? WHERE code=?",
                (o["x"], o["y"], o["yaw"], json.dumps(q.tolist()), code),
            )

    def save_layout(self):
        with closing(self.connect()) as db, db:
            self.positions(db)
        self.refresh()

    def scatter(self, codes, seed, orbit=False):
        if type(seed) is not int or not 0 <= seed <= 999999:
            raise ValueError("场景编号应在 0–999999 之间")
        if (
            not isinstance(codes, list)
            or len(set(codes)) != len(codes)
            or any(self.assets[c]["status"] != OUT for c in codes)
        ):
            raise ValueError("请选择仍在外的装备，不能重复放回")
        all_codes = [c for c, r in self.assets.items() if r["status"] == DESK] + codes
        if any(r["status"] == RETURNED for r in self.assets.values()):
            raise ValueError("请先重试已扫码装备的入库")
        if not all_codes:
            raise ValueError("没有待放回的装备")
        if orbit:
            layout = []
            for k in range(len(all_codes)):
                arm = k % 2
                angle = (seed % 8 + 3 * (k // 2) + 4 * arm) * math.pi / 4
                layout.append(
                    (
                        round(BASES[arm][0] * 1000 + 282 * math.cos(angle)),
                        round(282 * math.sin(angle)),
                        (k * 37) % 180 - 90,
                    )
                )
        else:
            layout = loose_positions(len(all_codes), seed)
        with closing(self.connect()) as db, db:
            for c, pose in zip(all_codes, layout):
                db.execute(
                    "UPDATE assets SET status=?,x=?,y=?,yaw=?,pose=NULL WHERE code=?",
                    (DESK, *pose, c),
                )
                if c in codes:
                    log(db, c, "放回台面", "尚未核销")
        self.reload()
        self.save_layout()
        self.pushes = []
        self.message = f"台面 {len(all_codes)} 件，等待机器人扫码。"

    def adjust(self, args):
        code = args["code"]
        r = self.assets[code]
        if r["status"] != DESK:
            raise ValueError("只可调整尚未扫码的物品")
        if args["op"] == "cover":
            with closing(self.connect()) as db, db:
                db.execute("UPDATE assets SET covered=1-covered WHERE code=?", (code,))
            self.reload()
            self.message = "遮挡块会随重力落稳，分拣时双臂自动移走。"
            return
        x, y, z, yaw = (
            args["x"],
            args["y"],
            args.get("z", 0),
            args.get("yaw", r["yaw"]),
        )
        if not all(
            type(v) in (int, float) and math.isfinite(v) for v in (x, y, z, yaw)
        ):
            raise ValueError("请输入有效三维坐标")
        w = self.world
        i = self.codes.index(code)
        # Clamp to the physical table and reachable wrist range, not a band around y=0.
        x = np.clip(x, -920, 920)
        y = np.clip(y, -500, 500)
        for u, v in BASES:
            dx, dy = x - u * 1000, y - v * 1000
            if math.hypot(dx, dy) < 180:
                theta = math.atan2(dy, dx)
                x, y = (
                    u * 1000 + 180 * math.cos(theta),
                    v * 1000 + 180 * math.sin(theta),
                )
        z = np.clip(z, 0, 220)
        a = math.radians(yaw) / 2
        q = w.objects[i]
        q[:] = [
            x / 1000,
            y / 1000,
            (z + w.items[i]["h"] / 2 + 0.4) / 1000,
            math.cos(a),
            0,
            0,
            math.sin(a),
        ]
        w.d.qvel[12 + i * 6 : 18 + i * 6] = 0
        body = w.model.body(f"E{i + 1}").id
        # Raise the release just enough to resolve interpenetration, then let gravity settle.
        for _ in range(140):
            mj.mj_forward(w.model, w.d)
            if not any(
                body in w.model.geom_bodyid[c.geom] and c.dist < -0.00005
                for c in w.d.contact
            ):
                break
            q[2] += 0.002
        mj.mj_step(w.model, w.d, nstep=400)
        try:
            self.verify_racks()
        except ValueError:
            self.reload()
            raise
        if any(a[2] < 0 for a in w.objects):
            self.reload()
            raise ValueError("物体滑落台外，已恢复")
        self.save_layout()
        if len(w.items) > len(self.codes):
            self.reload()
        self.message = f"已按重力落稳 · 物体中心高度 {q[2] * 1000:.1f} mm"

    def challenge(self, seed, impact=False):
        ids = [c for c, r in self.assets.items() if r["status"] == DESK]
        if seed is not None and (
            type(seed) is not int or not 0 <= seed <= 999999 or not ids
        ):
            raise ValueError("请先放回装备并设置有效场景号")
        self.stress = seed
        self.impact = seed is not None and impact is True
        with closing(self.connect()) as db, db:
            for code in {ids[0], ids[-1]} if ids else ():
                db.execute(
                    "UPDATE assets SET covered=? WHERE code=?",
                    (int(seed is not None), code),
                )
        self.reload()
        self.message = (
            "已恢复常规条件"
            if seed is None
            else f"挑战场景 {seed} · 实体遮挡、未知摩擦及随机外力"
        )

    def nudge(self, args):
        code = args["code"]
        w = self.world
        if not self.job or self.assets[code]["status"] not in (DESK, RETURNED):
            raise ValueError("仅可扰动作业中的台面物品")
        i = self.codes.index(code)
        q = w.objects[i]
        if not on_floor(w, i) or any(
            math.dist(p[:2], q[:2]) < 0.065 and p[2] < 0.09 for p in w.pose
        ):
            raise ValueError("物体已被夹持或不在台面")
        dest = np.array([args["x"], args["y"]], dtype=float) / 1000
        if not np.isfinite(dest).all():
            raise ValueError("无效的干扰位置")
        delta = dest - q[:2]
        speed = min(0.49, math.sqrt(12 * np.linalg.norm(delta)))
        w.d.qvel[12 + 6 * i : 14 + 6 * i] = (
            delta * speed / max(1e-8, np.linalg.norm(delta))
        )
        w.count_event("impulses")
        self.message = "已施加水平冲量，正在复测位置。"

    def uncover(self):
        w = self.world
        cards = {
            i for i in range(len(self.codes), len(w.items)) if w.items[i]["covered"]
        }
        while cards:
            visible = sorted(cards - blockers(w, cards), key=lambda k: -w.objects[k, 2])
            if not visible:
                raise ValueError("遮挡块尚未稳定")
            group = next(waves(self, visible, "cover"))
            self.message = "检测到实体遮挡，移至暂存区并重新确认视线"
            jobs = [lambda lane, i=i: lane.transport(i, buffer(lane, i)) for i in group]
            yield from duet(self, group, jobs)
            with closing(self.connect()) as db, db:
                self.positions(db)
                for i in group:
                    code = w.items[i]["name"][6:]
                    cards.remove(i)
                    w.items[i]["covered"] = False
                    w.items[self.codes.index(code)]["covered"] = False
                    w.count_event("cleared")
                    db.execute("UPDATE assets SET covered=0 WHERE code=?", (code,))
                    log(db, code, "自动移障", "已移开遮挡块，等待光学复核")
            self.refresh()

    def checkin(self, code):
        r = self.assets[code]
        with closing(self.connect()) as db, db:
            if (
                db.execute(
                    "UPDATE assets SET status=? WHERE code=? AND status=?",
                    (RETURNED, code, DESK),
                ).rowcount
                != 1
            ):
                raise ValueError("条码已处理")
            if (
                db.execute(
                    "UPDATE loans SET returned=? WHERE code=? AND returned IS NULL",
                    (now(), code),
                ).rowcount
                != 1
            ):
                raise ValueError("未匹配到有效领用记录")
            log(db, code, "已归还", r["badge"] + " · " + r["officer"])
        self.refresh()

    def clear(self, ids):
        w = self.world
        for _ in range(5):
            candidates = [i for i in ids if on_floor(w, i)]
            if len(candidates) < 2:
                return
            w.phase = "评估推障动作"
            yield
            m = select(w, candidates, self.push_path, self.policy)
            if not m:
                close = [p for p in neighbours(w, candidates) if p[0] < 0.022]
                if not close:
                    return
                # No certified push. Lift the most exposed item to a free buffer.
                _, i, j = close[0]
                k = max((i, j), key=lambda n: w.objects[n, 2] + w.items[n]["h"] / 2000)
                self.target = self.codes[k]
                self.message = "推离路径受阻，改用夹取分离"
                yield from w.transport(k, buffer(w, k))
                self.save_layout()
                w.count_event("relocated")
                continue
            i, j = m["body"] - 3, m["target"] - 3
            self.target = self.codes[i]
            self.message = f"从 {m['count']} 个动作中选择推离方向，正在复测间距"
            yield from stroke(w, m)
            result = dict(
                code=self.target,
                before=round(m["gap"] * 1000, 1),
                after=round(gap(w, i, j) * 1000, 1),
                value=round(m.get("value", m["score"]), 3),
                attempts=m["attempts"],
                count=m["count"],
                direction=m["direction"],
            )
            yield from self.recenter()
            self.pushes.append(result)
            with closing(self.connect()) as db, db:
                self.positions(db)
                log(
                    db,
                    self.target,
                    "规则推障" if self.policy == "rule" else "网络推障",
                    f"{result['before']} → {result['after']} mm · 试推 {result['attempts']} 次"
                    + (f" · Q {result['value']}" if self.policy != "rule" else ""),
                )
            self.refresh()
            if result["after"] <= result["before"] + 2:
                yield from w.transport(i, buffer(w, i))
                self.save_layout()
                w.count_event("relocated")

    def recenter(self, exclude=()):
        """Correct small shelf drift with real grasp and place actions."""
        w = self.world
        for i, code in enumerate(self.codes):
            r = self.assets[code]
            if r["status"] != READY or code in exclude:
                continue
            f, level = r["family"], r["cell"]
            if w.within(i, f, level):
                continue
            x, y, z = STATIONS[rack(f, level)]
            q = w.objects[i]
            if math.dist(q[:2] * 1000, (x, y)) > 42 or sum(q[4:6] ** 2) > 0.02:
                raise ValueError("库位偏移超出安全重抓范围")
            self.target = code
            self.message = "检测到在库装备滑移，重新抓取并居中"
            yield from self.trays([r], True)
            yield from w.transport(i, (x, y, UPPER if level % 2 else z))
            yield from self.trays([r], False)
            w.count_event("recentered")
            with closing(self.connect()) as db, db:
                log(db, code, "自主纠偏", "复测库位后重新放置")
        self.verify_racks(exclude)

    def store_group(self, group):
        w = self.world
        rows = [self.assets[self.codes[i]] for i in group]
        self.target = self.codes[group[0]]
        self.message = "送往库位 " + "、".join(
            r["family"] + f"{r['cell'] + 1:02}" for r in rows
        )
        yield from self.trays(rows, True)
        jobs = [
            lambda lane, i=i, r=r: lane.transfer(
                i, rack(r["family"], r["cell"]), slot=(r["cell"] % 2) * 2 - 1
            )
            for i, r in zip(group, rows)
        ]
        yield from duet(self, group, jobs)
        yield from self.trays(rows, False)
        yield from self.recenter()
        with closing(self.connect()) as db, db:
            for i, r in zip(group, rows):
                if not w.within(i, r["family"], r["cell"]):
                    raise ValueError("货架层高或落点核验失败")
                db.execute(
                    "UPDATE assets SET status=? WHERE code=?",
                    (READY, r["code"]),
                )
                log(
                    db,
                    r["code"],
                    "归位核验",
                    r["family"]
                    + f"{r['cell'] + 1:02} · "
                    + ("上层" if r["cell"] % 2 else "下层"),
                )
            self.positions(db)
        self.refresh()

    def receive(self):
        missed = set()
        relocated = set()
        w = self.world
        yield from self.uncover()
        if self.stress is not None:
            rng = np.random.default_rng(self.stress + 307)
            ids = [
                i for i, c in enumerate(self.codes) if self.assets[c]["status"] == DESK
            ]
            w.disturbances = {}
            for j, kind in enumerate(("scan", "grip")):
                if ids:
                    i = ids[(len(ids) - 1 - j) % len(ids)]
                    theta = rng.uniform(-np.pi, np.pi)
                    w.disturbances[i, kind] = rng.uniform(0.38, 0.48) * np.array(
                        [np.cos(theta), np.sin(theta)]
                    )
            if self.impact:
                for i in ids:
                    theta = rng.uniform(-np.pi, np.pi)
                    w.disturbances[i, "air"] = rng.uniform(0.15, 0.32) * np.array(
                        [np.cos(theta), np.sin(theta)]
                    )
        w.handoff = (lambda i, dst: exchange(self, i, dst)) if self.parallel else None
        while True:
            pending = [
                i
                for i, c in enumerate(self.codes)
                if self.assets[c]["status"] in (DESK, RETURNED)
            ]
            pinned = blockers(w, pending)
            pinned.update(i for i in pending if above(w, i) is not None)
            available = [i for i in pending if i not in pinned and i not in missed]
            if not available:
                # A shelf can cover an item placed below it. Only slide a
                # tray if the target is actually below the shelf surface.
                hidden = next(
                    (
                        (i, f)
                        for i in pending
                        if i not in missed
                        for f in SHIFT
                        if above(w, i) == w.model.body("rack" + f).id
                    ),
                    None,
                )
                if hidden is None:
                    break
                i, f = hidden
                self.target = self.codes[i]
                self.message = "上层挡住读头，移开托盘并取出下方装备"
                yield from w.shelf(f, True)
                yield from w.transport(i, buffer(w, i))
                yield from w.shelf(f, False)
                w.count_event("relocated")
                self.save_layout()
                continue
            elevated = [i for i in available if not on_floor(w, i)]
            if elevated:
                # Remove the highest exposed piece before looking for a concealed label.
                available = [max(elevated, key=lambda i: w.objects[i, 2])]
            else:
                yield from self.clear(available)
            queue = [
                i for i in available if self.assets[self.codes[i]]["status"] == RETURNED
            ]
            to_read = sorted(
                (i for i in available if i not in queue),
                key=lambda k: -w.objects[k, 2] - w.items[k]["h"] / 2000,
            )
            reads = list(waves(self, to_read, "scan"))
            if self.strategy == "learned":
                reads = schedule(w, reads)

            def arms(group):
                return {int(label_center(w, i)[0] > 0) for i in group}

            for k, group in enumerate(reads):
                # Stay above the table when the same wrists serve the next wave.
                # A single central target requires the other wrist to be parked.
                final = k == len(reads) - 1
                keep = self.continuous and (final or arms(group) == arms(reads[k + 1]))

                # Read at the grasp approach. Only after optical verification
                # can the planner inspect the assigned storage cell.
                follow = (
                    self.strategy == "learned"
                    and not missed
                    and (len(group) == 2 or final or len(reads[k + 1]) == 1)
                )
                self.message = (
                    "自上而下拆垛并核对条码"
                    if elevated
                    else "核对设备条码与未结领用记录"
                )
                readings = yield from duet(
                    self,
                    group,
                    [
                        lambda lane, i=i: scan(
                            lane, i, return_home=not (keep or follow), follow=follow
                        )
                        for i in group
                    ],
                )
                for i, detected in zip(group, readings):
                    code = self.codes[i]
                    ok = detected == code and bool(self.assets[code]["badge"])
                    self.reader = dict(
                        code=detected if ok else None, ok=ok, kind="归还", label=code
                    )
                    if not ok:
                        missed.add(i)
                        with closing(self.connect()) as db, db:
                            log(
                                db,
                                code,
                                "读码异常",
                                "保留领用记录，独立复扫"
                                if i not in relocated
                                else "二次复扫仍失败，单独留置",
                            )
                        self.refresh()
                        continue
                    self.checkin(detected)
                    queue.append(i)
                if follow or (final and keep):
                    # Only retain poses if the next grasp really belongs to that arm.
                    # The destination becomes known after barcode verification.
                    local = all(
                        i in queue
                        and w.objects[i, 0]
                        * STATIONS[self.assets[self.codes[i]]["family"]][0]
                        > 0
                        and (w.objects[i, 0] > 0) == (label_center(w, i)[0] > 0)
                        and (len(group) == 1 or abs(w.objects[i, 0]) >= 0.082)
                        for i in group
                    )
                    if (
                        follow
                        and local
                        and not missed
                        and fuse(w, group, reads[k + 1 :] if not final else [], queue)
                    ):
                        yield from self.store_group(group)
                        queue = [i for i in queue if i not in group]
                        w.count_event("fused")
                        continue
                    if follow:

                        def retract(lane, a):
                            lane.arm = a
                            lane.active_profile = 4
                            yield from lane.move("复扫后抬升", 8, z=w.ceiling)
                            lane.active_profile = 0
                            lane.arm = None

                        yield from duet(
                            self,
                            group,
                            [
                                lambda lane, a=a: retract(lane, a)
                                for a in sorted(arms(group))
                            ],
                        )
                    if final and local:
                        queue = group + [i for i in queue if i not in group]
                    elif not keep or final:

                        def park(lane, a):
                            lane.arm = a
                            yield from lane.move(
                                "读头回撤", 8, x=w.park[a, 0], y=w.park[a, 1], r=0
                            )
                            lane.arm = None

                        yield from duet(
                            self,
                            group,
                            [
                                lambda lane, a=a: park(lane, a)
                                for a in sorted(arms(group))
                            ],
                        )
            for i in sorted(missed - relocated):
                self.target = self.codes[i]
                self.message = "多次读码失败，移至空位独立复扫"
                yield from w.transport(i, buffer(w, i))
                relocated.add(i)
                missed.remove(i)
                w.count_event("relocated")
                self.save_layout()
            for group in waves(self, queue, "store"):
                yield from self.store_group(group)
        remaining = sum(r["status"] in (DESK, RETURNED) for r in self.assets.values())
        self.message = (
            f"{remaining} 件未处理，请检查标签或堆叠遮挡。"
            if remaining
            else "本批装备已核销并归位。"
        )

    def request(self, args):
        person = operator(args)
        counts = args.get("counts")
        if not isinstance(counts, dict) or not counts or set(counts) - TYPES.keys():
            raise ValueError("请选择装备类别和数量")
        picked = []
        for f, n in counts.items():
            free = [
                c
                for c, r in self.assets.items()
                if r["family"] == f and r["status"] == READY
            ]
            if type(n) is not int or n < 0 or n > len(free):
                raise ValueError(
                    TYPES[f][0] + "可领 " + str(len(free)) + " 件，请调整申请"
                )
            picked.extend(free[:n])
        if not picked:
            raise ValueError("至少选择一件装备")
        with closing(self.connect()) as db:
            if db.execute(
                "SELECT 1 FROM loans WHERE badge=? AND officer<>?", person[:2]
            ).fetchone():
                raise ValueError("警号与已登记姓名不一致")
        self.message = "正在从专属库位取出装备"
        self.reserved = picked.copy()
        self.job = self.dispense(person, picked)

    def trays(self, rows, opened):
        stations = [rack(r["family"], r["cell"]) for r in rows if r["cell"] % 2 == 0]
        yield from self.world.shelves(stations, opened)

    def dispense(self, person, picked):
        while self.reserved:
            group = next(
                waves(self, [self.codes.index(c) for c in self.reserved], "issue")
            )
            rows = [self.assets[self.codes[i]] for i in group]
            codes = [r["code"] for r in rows]
            self.target = codes[0]
            self.message = "出库复核 · " + "、".join(codes) + " → " + person[1]
            yield from self.trays(rows, True)
            detected = yield from duet(
                self,
                group,
                [
                    lambda lane, i=i: scan(
                        lane,
                        i,
                        return_home=False,
                        follow=self.strategy
                        in ("learned", "rule_tuned", "rule_height"),
                    )
                    for i in group
                ],
            )
            for code, result in zip(codes, detected):
                self.reader = dict(
                    code=result, ok=result == code, kind="出库", label=code
                )
                if result != code:
                    raise ValueError("出库扫码与申请不符")
            slots = [-1, 1] if len(group) == 2 else [0]
            yield from duet(
                self,
                group,
                [
                    lambda lane, i=i, slot=slot: lane.transfer(i, "OUT", slot=slot)
                    for i, slot in zip(group, slots)
                ],
            )
            yield from self.trays(rows, False)
            yield from self.recenter(exclude=codes)
            self.world.phase = "核验交付落点"
            for _ in range(12):
                yield
            with closing(self.connect()) as db, db:
                for i, slot, code in zip(group, slots, codes):
                    q = self.world.objects[i]
                    if (
                        math.dist(q[:2] * 1000, (slot * 90, STATIONS["OUT"][1])) > 25
                        or abs(q[2] * 1000 - self.world.items[i]["h"] / 2) > 5
                    ):
                        raise ValueError("交付位置偏移")
                    if (
                        db.execute(
                            "UPDATE assets SET status=? WHERE code=? AND status=?",
                            (OUT, code, READY),
                        ).rowcount
                        != 1
                    ):
                        raise ValueError("库存状态已改变")
                    db.execute(
                        "INSERT INTO loans(code,badge,officer,unit,issued) VALUES(?,?,?,?,?)",
                        (code, *person, now()),
                    )
                    log(db, code, "已领用", person[0] + " · " + person[1])
                self.positions(db)
            for c in codes:
                self.reserved.remove(c)
            self.reload()
            yield
        self.message = f"{person[1]} 已领用 {len(picked)} 件，已逐件登记。"

    def tick(self):
        if not self.job or self.paused:
            return
        start = perf_counter()
        try:
            for _ in range(14):
                world = self.world
                t = world.d.time
                try:
                    next(self.job)
                finally:
                    self.simulated += world.d.time - t
        except StopIteration:
            self.job = None
            self.target = None
            self.world.phase = "就绪"
        except (ValueError, sqlite3.Error) as exc:
            self.reserved = [self.target] if self.target in self.reserved else []
            self.failed = True
            self.job = None
            self.world.phase = "转运中止"
            self.message = str(exc) + "。请恢复至上次核验位置，已完成的登记保留。"

        finally:
            self.compute += perf_counter() - start

    def snapshot(self):
        return dict(
            scene="equipment",
            trays=self.world.trays,
            table=TABLE,
            bases=BASES,
            wrists=[
                self.world.d.xpos[self.world.model.body(c + "hand").id]
                .round(5)
                .tolist()
                for c in "LR"
            ],
            clearances={
                k: round(abs(dx) - 127, 1) for k, dx in self.world.trays.items()
            },
            pushes=self.pushes,
            strategy="learned_staged" if self.staged else self.strategy,
            lanes=self.lanes,
            timing=dict(
                sim=round(self.simulated, 2),
                compute=round(self.compute, 3),
                parallel=round(self.overlap, 2),
                pairs=self.pairs,
                min_distance=self.min_distance,
            ),
            policy={
                "rule": "几何强规则",
                "legacy": "通用推障模型",
                "learned": "装备推障网络",
            }[self.policy],
            items=self.world.items[: len(self.codes)],
            covers=self.world.items[len(self.codes) :],
            stress=self.stress,
            impact=self.impact,
            recovery=self.stats,
            frame=self.world.d.qpos.round(6).tolist(),
            places={
                k: dict(
                    x=x,
                    y=y,
                    z=z,
                    upper=UPPER,
                    shift=SHIFT.get(k, 0),
                    name=k[0] + (" 03–04" if len(k) > 1 else " 01–02")
                    if k in SHIFT
                    else "领用口",
                )
                for k, (x, y, z) in STATIONS.items()
            },
            colors=COLORS,
            types={k: t[0] for k, t in TYPES.items()},
            assets=list(self.assets.values()),
            history=self.history,
            events=self.events,
            phase=self.world.phase,
            arm=self.world.arm,
            target=self.target,
            reader=self.reader,
            reserved=self.reserved,
            message=self.message,
            running=self.job is not None,
            paused=self.paused,
            failed=self.failed,
        )

    def command(self, args):
        op = args["op"]
        if op == "state":
            pass
        elif op == "benchmarks":
            push = json.loads((MODELS / "gear-eval.json").read_text(encoding="utf8"))
            jobs = json.loads((MODELS / "gear-batches.json").read_text(encoding="utf8"))

            def results(name):
                path = MODELS / f"gear-{name}.json"
                return (
                    json.loads(path.read_text(encoding="utf8"))["summary"]
                    if path.exists()
                    else None
                )

            return dict(
                n=push["n"],
                push=push["summary"],
                batches=jobs["rows"],
                stress=results("stress"),
                impact=results("impact"),
            )
        elif op == "tick":
            self.tick()
        elif op == "nudge":
            self.nudge(args)
        elif op == "pause" and self.job:
            self.paused = not self.paused
        elif self.job:
            raise ValueError("机械臂正在作业，请稍候")
        elif op == "recover" and self.failed:
            self.reload()
            self.target = None
            self.failed = False
            self.reserved = []
            self.message = "已恢复至最后核验的布局，请重试未完成项目。"
        elif self.failed:
            raise ValueError("请先恢复仿真")
        elif op == "challenge":
            self.challenge(args.get("seed"), args.get("impact", False))
        elif op == "strategy":
            if args.get("strategy") not in (
                "learned",
                "learned_staged",
                "rule_parallel",
                "rule_fast",
                "rule_route",
                "rule_tuned",
                "rule_height",
                "rule",
            ):
                raise ValueError("无效的调度策略")
            self.staged = args["strategy"] == "learned_staged"
            self.strategy = "learned" if self.staged else args["strategy"]
            self.world.motion = self.strategy
            self.world.plan_empty_moves = not self.staged
            self.start_metrics()
            self.pushes = []
        elif op == "receive":
            if not any(r["status"] in (DESK, RETURNED) for r in self.assets.values()):
                raise ValueError("没有待归还装备")
            self.start_metrics()
            self.push_path = PushLab(self.path.parent).latest or PUBLISHED
            self.pushes = []
            self.job = self.receive()
            self.message = "开始扫描归还台"
            self.reader = None
        elif op == "issue":
            self.request(args)
            self.start_metrics()
            self.pushes = []
            self.reader = None
        elif op == "drop":
            self.scatter(
                args.get("codes", []), args.get("seed", 57), args.get("orbit") is True
            )
            self.reader = None
        elif op in ("move", "cover"):
            self.adjust(args)
        elif op == "export":
            with closing(self.connect()) as db:
                return dict(
                    assets=list(self.assets.values()),
                    loans=[dict(r) for r in db.execute("SELECT * FROM loans")],
                    events=[dict(r) for r in db.execute("SELECT * FROM events")],
                )
        else:
            raise ValueError("无效装备库操作")
        return self.snapshot()
