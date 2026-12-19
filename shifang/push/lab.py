"""Local counterfactual teaching sessions with auditable, paired human labels."""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from shifang.physics.clutter import PROPS
from shifang.push.model import PUBLISHED, load_model, score
from shifang.push.planner import rank
from shifang.training.collect_push import rollout, scene
from shifang.training.train_push import train


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class PushLab:
    def __init__(self, root):
        self.root = Path(root) / "push"
        self.file = self.root / "labels.jsonl"
        self.labels = (
            [
                json.loads(line)
                for line in self.file.read_text(encoding="utf8").splitlines()
            ]
            if self.file.exists()
            else []
        )
        self.history = sorted(
            self.root.glob("*/run.json"), key=lambda p: p.stat().st_mtime_ns
        )
        self.case = None
        self.comparison = None

    @property
    def latest(self):
        return self.history[-1].with_name("push.npz") if self.history else None

    def status(self):
        members = {}
        for label in self.labels:
            m = members.setdefault(
                label["member"], dict(member=label["member"], count=0, corrections=0)
            )
            m["count"] += 1
            m["corrections"] += label["pick"]
        return dict(
            labels=len(self.labels),
            scenes=len({r["case"] for r in self.labels}),
            members=list(members.values()),
            published=read(PUBLISHED.with_suffix(".json")),
            local=read(self.latest.with_suffix(".json")) if self.latest else None,
            runs=[read(p) for p in self.history],
        )

    def challenge(self, num, mu):
        if (
            type(num) is not int
            or not 1 <= num <= 99999
            or type(mu) not in (int, float)
            or not 0.35 <= mu <= 1.5
        ):
            raise ValueError("场景编号或摩擦系数超出范围")
        e, moves, _ = scene(23000000 + num)
        i, j = moves[0]["target"], moves[0]["body"]
        e.rig.model.geom_friction[e.rig.model.body(f"prop{j - 3}").geomadr[0], 0] = mu
        self.x, scores = rank(e.points, e.ids, e.depth, moves, PUBLISHED)
        self.e = e
        self.moves = moves
        self.case = num
        self.mu = mu
        self.best = int(scores.argmax())
        self.token = uuid4().hex
        self.comparison = None
        return dict(
            token=self.token,
            case=num,
            mu=mu,
            frame=e.rig.frame(),
            config=dict(shape=e.c["shape"], items=8),
            blocked=e.blocked,
            zone="交付区" if i == -1 else "ABC"[i] + " 夹持区",
            prop=PROPS[j - 3][0],
            best=self.best,
            moves=[
                {
                    k: m[k]
                    for k in ("direction", "offset", "length", "start", "end", "before")
                }
                for m in moves
            ],
        )

    def compare(self, token, index):
        if (
            self.case is None
            or self.token != token
            or type(index) is not int
            or not 0 <= index < len(self.moves)
            or index == self.best
        ):
            raise ValueError("请选择与模型不同的动作，或重新载入场景")
        self.comparison = None
        frames = [[], []]
        actions = [self.best, index]
        results = [
            rollout(self.e, self.moves[k], frames[n]) for n, k in enumerate(actions)
        ]
        self.comparison = dict(actions=actions, results=results)
        return dict(frames=frames, results=results)

    def label(self, args):
        if not self.comparison or args["token"] != self.token:
            raise ValueError("请先完成两次试推")
        member = args["member"]
        reason = args["reason"]
        pick = args["pick"]
        if (
            type(pick) is not int
            or pick not in (0, 1)
            or not isinstance(member, str)
            or not 1 <= len(member.strip()) <= 24
            or not isinstance(reason, str)
            or not 2 <= len(reason.strip()) <= 160
        ):
            raise ValueError("请填写成员代号和选择依据")
        pair = self.comparison
        if not pair["results"][pick]["success"]:
            raise ValueError("请选择安全清开的方案。两次均未通过时，请换动作重试。")
        chosen, other = pair["actions"][pick], pair["actions"][1 - pick]
        record = dict(
            time=timestamp(),
            member=member.strip(),
            reason=reason.strip(),
            case=self.case,
            mu=self.mu,
            pick=pick,
            results=pair["results"],
            moves=[self.moves[k] for k in pair["actions"]],
            pair=self.x[[chosen, other]].tolist(),
        )
        self.root.mkdir(exist_ok=True, parents=True)
        with self.file.open("a", encoding="utf8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.labels.append(record)
        self.comparison = None
        return self.status()

    def command(self, args):
        op = args["op"]
        if op == "state":
            return self.status()
        if op == "case":
            return self.challenge(args["case"], args["mu"])
        if op == "compare":
            return self.compare(args["token"], args["index"])
        if op == "retest":
            if not self.latest or not self.case or args["token"] != self.token:
                raise ValueError("请先训练本机模型并载入教学场景")
            k = int(score(self.x, load_model(self.latest)).argmax())
            frames = []
            result = rollout(self.e, self.moves[k], frames)
            return dict(index=k, result=result, frames=frames)
        if op == "label":
            return self.label(args)
        if op == "export":
            return dict(
                labels=self.labels,
                runs=[
                    dict(read(p), metrics=read(p.with_name("push.json")))
                    for p in self.history
                ],
            )
        if op == "train":
            mode = args["mode"]
            if mode not in ("simulation", "human") or (
                mode == "human" and not self.labels
            ):
                raise ValueError("人工偏好训练至少需要一条已保存的比较")
            folder = self.root / uuid4().hex
            labels = self.labels if mode == "human" else []
            report = train(folder, labels)
            run = dict(
                id=folder.name,
                time=timestamp(),
                mode=mode,
                feedback=len(labels),
                test=report["test"],
            )
            path = folder / "run.json"
            path.write_text(json.dumps(run), encoding="utf8")
            self.history.append(path)
            return self.status()
        raise ValueError("未知推障训练请求")
