"""Local human demonstrations and fresh physics trials. No action catalogue."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from shifang.contact.model import BUNDLED
from shifang.dual.config import ITEMS
from shifang.dual.exploration import WEIGHTS
from shifang.dual.policy import example_model, fit, predict
from shifang.dual.task import DualTask
from shifang.dual.world import DT, RADIUS, DualWorld


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


class DualLab:
    def __init__(self, root):
        self.folder = Path(root) / "dual"
        self.history = [
            read(p)
            for p in sorted(
                self.folder.glob("*/info.json"), key=lambda f: f.stat().st_mtime_ns
            )
        ]
        self.model_path = self.folder / "model.json"
        self.info = read(self.model_path) if self.model_path.exists() else None
        self.local_weights = None
        self.reset(0, 0.8)

    def reset(self, seed, mu):
        self.world = DualWorld(seed, mu)
        self.live = None
        self.mode = "ready"
        self.token = uuid4().hex
        self.limited = False

    def status(self):
        e = self.world
        return dict(
            **e.samples[-1],
            mode=self.mode,
            seed=e.seed,
            mu=e.mu,
            token=self.token,
            limited=self.limited,
            steps=len(e.samples) - 1,
            result=e.result(),
            radius=RADIUS,
            zones=e.initial[:2, :2].tolist(),
            anchors=e.anchors.tolist(),
            live=self.live.state() if self.live else None,
        )

    def summary(self):
        reports = sorted(
            (self.folder / "reports").glob("*.json"), key=lambda p: p.stat().st_mtime_ns
        )
        return dict(
            history=self.history,
            items=list(ITEMS),
            model=self.info,
            report=read(reports[-1]) if reports else None,
        )

    def save(self, member):
        e = self.world
        if self.mode != "recording" or len(e.samples) < 4:
            raise ValueError("先用鼠标完成一段示范")
        if not isinstance(member, str) or not 1 <= len(member.strip()) <= 24:
            raise ValueError("请填写成员代号")
        # Let the scene settle, without teleporting or auto-completing a push.
        for _ in range(10):
            e.step(e.pose)
        result = e.result()
        hands = np.array([s["hands"] for s in e.samples])
        length = np.linalg.norm(np.diff(hands[:, :, :3], axis=0), axis=2).sum(0)
        record = dict(
            id=uuid4().hex,
            time=now(),
            member=member.strip(),
            seed=e.seed,
            mu=e.mu,
            result=result,
            steps=len(e.samples) - 1,
            length_mm=(length * 1000).round().tolist(),
            contacts=np.sum([s["contact"] for s in e.samples], axis=0).tolist(),
        )
        folder = self.folder / record["id"]
        write(
            folder / "demo.json",
            dict(**record, anchors=e.anchors.tolist(), samples=e.samples),
        )
        write(folder / "info.json", record)
        self.history.append(record)
        self.mode = "saved"

    def train(self):
        ids = [r["id"] for r in self.history if r["result"]["success"]]
        if not ids:
            raise ValueError(
                "需要至少一条成功的双臂清障示范，失败记录可回看但不用于模仿"
            )
        model, error = fit([read(self.folder / i / "demo.json") for i in ids])
        version = uuid4().hex
        np.savez_compressed(self.folder / (version + ".npz"), **model)
        self.info = dict(
            version=version,
            ids=ids,
            time=now(),
            rmse=round(error, 3),
            bases=model["w"].shape[1],
            frames=int(model["duration"].sum()),
        )
        write(self.model_path, self.info)
        write(self.folder / (version + ".json"), self.info)

    def run(self, seed, mu):
        if not self.info:
            raise ValueError("先采集并训练双臂示范")
        world = DualWorld(seed, mu)
        with np.load(
            self.folder / (self.info["version"] + ".npz"), allow_pickle=False
        ) as model:
            commands = predict(dict(model), world.anchors)
        # Align above the table before descending, then track learned commands.
        start = world.pose.copy()
        start[:, :2] = commands[0, :, :2]
        for _ in range(15):
            if np.max(abs(world.pose[:, :2] - start[:, :2])) < 0.001:
                break
            world.step(start)
        for target in commands:
            world.step(target)
        for _ in range(10):
            world.step(world.pose)
        return world

    def evaluate(self):
        """Identical fresh worlds for raw motor playback and learned transfer."""
        if not self.info:
            raise ValueError("请先训练双臂模型")
        demos = [read(self.folder / i / "demo.json") for i in self.info["ids"]]
        used = {d["seed"] for d in demos}
        rows = []
        seed = 610000
        for mu in (0.45, 0.8, 1.2) * 2:
            while seed in used:
                seed += 1
            world = DualWorld(seed, mu)
            nearest = min(
                demos, key=lambda d: np.linalg.norm(world.anchors - d["anchors"])
            )
            for sample in nearest["samples"][1:]:
                world.step(sample["command"])
            trained = self.run(seed, mu)
            rows.append(
                dict(
                    seed=seed,
                    mu=mu,
                    demo=nearest["id"],
                    raw=world.result(),
                    learned=trained.result(),
                )
            )
            seed += 1
        report = dict(time=now(), version=self.info["version"], rows=rows)
        write(self.folder / "reports" / (uuid4().hex + ".json"), report)
        return report

    def command(self, args):
        op = args["op"]
        if op == "state":
            return self.status() | self.summary() | dict(samples=self.world.samples)
        if op == "export":
            return dict(
                dt=DT,
                demos=[read(self.folder / r["id"] / "demo.json") for r in self.history],
                models=[
                    read(p) for p in self.folder.glob("*.json") if p != self.model_path
                ],
                trials=[read(p) for p in (self.folder / "trials").glob("*.json")],
                reports=[read(p) for p in (self.folder / "reports").glob("*.json")],
            )
        if args["token"] != self.token:
            raise ValueError("场景已切换，请刷新页面")
        if self.mode == "running":
            task = self.live
            if op == "tick":
                task.tick(3)
            elif op == "drag":
                task.disturb(args)
            elif op == "stop":
                task.finish("实验员停止任务")
            else:
                raise ValueError("请先停止自主任务")
            if task.result:
                self.mode = "autonomous"
                trial = dict(
                    version=task.version,
                    time=now(),
                    seed=self.world.seed,
                    mu=self.world.mu,
                    config=task.config,
                    contact_model=None
                    if task.item
                    else task.weights.parent.name
                    if task.strategy == "legacy"
                    else task.strategy,
                    strategy=task.strategy,
                    exploration_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
                    if task.strategy != "legacy"
                    else None,
                    decisions=task.decisions,
                    measurements=task.measurements,
                    edits=task.edits,
                    pushes=task.pushes,
                    events=task.events,
                    result=task.result,
                    samples=self.world.samples,
                )
                write(self.folder / "trials" / (uuid4().hex + ".json"), trial)
            return self.status()
        if op == "reset":
            self.reset(args["seed"], args["mu"])
        elif op == "step":
            if self.mode not in ("ready", "recording"):
                raise ValueError("请先复位再示范")
            if len(self.world.samples) >= 3001:
                raise ValueError("已录制 120 秒，请保存或复位")
            self.limited = self.world.step(args["target"])
            self.mode = "recording"
            return self.status()
        elif op == "save":
            self.save(args["member"])
        elif op == "train":
            self.train()
        elif op == "evaluate":
            return self.evaluate()
        elif op == "replay":
            if not any(r["id"] == args["id"] for r in self.history):
                raise ValueError("未找到示范")
            return read(self.folder / args["id"] / "demo.json")
        elif op in ("run", "start"):
            if self.mode == "recording":
                raise ValueError("请先保存示范或复位")
            if op == "run" and not self.info and not args.get("example"):
                raise ValueError("请先训练双臂模型，或明确选用内置测试轨迹")
            if op == "start" and "item" in args:
                version, model = "fetch", None
            elif self.info and not args.get("example"):
                version = self.info["version"]
                with np.load(
                    self.folder / (version + ".npz"), allow_pickle=False
                ) as data:
                    model = dict(data)
            else:
                version = "example"
                model = example_model()
            weights = BUNDLED
            if version != "fetch" and args.get("local_contact"):
                if not self.local_weights or not self.local_weights.is_file():
                    raise ValueError("尚未在本机训练载荷模型，可选择预训练网络")
                weights = self.local_weights
            self.live = DualTask(
                dict(args, only_clear=op == "run"), model, version, weights
            )
            self.world = self.live.e
            self.mode = "running"
            self.limited = False
            self.token = uuid4().hex
        else:
            raise ValueError("无效的双臂操作")
        return self.status() | self.summary()
