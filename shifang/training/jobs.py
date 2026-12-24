"""Local training process. Fixed executable and script, no client-supplied paths."""

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from shifang.paths import MODELS, ROOT


class TrainingJob:
    def __init__(self, root):
        self.dir = Path(root).resolve() / "training"
        self.process = None
        self.run = None
        self.latest = None
        self.error = None
        self.published = json.loads(
            (MODELS / "metrics.json").read_text(encoding="utf8")
        )
        raw = json.loads((MODELS / "closed-loop.json").read_text(encoding="utf8"))
        self.slip_eval = json.loads(
            (MODELS / "slip-eval.json").read_text(encoding="utf8")
        )
        self.dual_reports = {
            name: json.loads((MODELS / f"dual-{name}.json").read_text(encoding="utf8"))
            for name in ("eval", "stress")
        }
        self.benchmark = {}
        for row in raw:
            group = self.benchmark.setdefault(row["strategy"], {}).setdefault(
                row["regime"], [0, 0, 0]
            )
            group[0] += int(row["success"])
            group[1] += 1
            group[2] += row["probes"]
        if self.dir.is_dir():
            prior = sorted(
                self.dir.glob("*/metrics.json"), key=lambda p: p.stat().st_mtime
            )
            if prior:
                self.latest = prior[-1].parent

    def start(self, epochs, groups, seed, risk, domain):
        if self.process:
            raise ValueError("训练正在进行")
        if (
            not all(type(i) is int for i in [epochs, groups, seed, risk])
            or not 2 <= epochs <= 300
            or groups not in (128, 512, 1024, 2048)
            or not 0 <= seed <= 99999
            or risk not in (0, 8)
            or domain not in ("normal", "mixed")
        ):
            raise ValueError("训练参数超出范围")
        self.run = self.dir / uuid4().hex
        self.run.mkdir(parents=True)
        self.error = None
        local = ROOT / ".venv/train-python.txt"
        python = os.getenv("SHIFANG_TRAIN_PYTHON") or (
            local.read_text(encoding="utf8").strip()
            if local.exists()
            else sys.executable
        )
        with (self.run / "output.log").open("w", encoding="utf8") as f:
            self.process = subprocess.Popen(
                [
                    python,
                    "-u",
                    "-m",
                    "shifang.training.train_contact",
                    "--epochs",
                    str(epochs),
                    "--groups",
                    str(groups),
                    "--seed",
                    str(seed),
                    "--risk",
                    str(risk),
                    "--domain",
                    domain,
                    "--output",
                    str(self.run),
                ],
                cwd=ROOT,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def status(self):
        progress = []
        if self.process:
            code = self.process.poll()
            for line in (
                (self.run / "output.log")
                .read_text(encoding="utf8", errors="replace")
                .splitlines()
            ):
                if line.startswith("{"):
                    try:
                        progress.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            if code is not None:
                self.process = None
                if code == 0:
                    self.latest = self.run
                else:
                    self.error = (
                        "训练失败，请检查训练环境中的 PyTorch。详见 data/training/"
                        + self.run.name
                        + "/output.log"
                    )
        local = (
            json.loads((self.latest / "metrics.json").read_text(encoding="utf8"))
            if self.latest
            else None
        )
        return dict(
            running=bool(self.process),
            progress=progress,
            error=self.error,
            published=self.published,
            local=local,
            benchmark=self.benchmark,
            slip_eval=self.slip_eval,
            dual_reports=self.dual_reports,
        )
