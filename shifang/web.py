"""Single-user HTTP boundary. Each app owns its sessions and one simulation lock."""

import threading
from functools import cached_property

from flask import Flask, abort, jsonify, request, send_from_directory

from shifang.dual.lab import DualLab
from shifang.paths import STATIC
from shifang.probe.session import prepare_probe
from shifang.push.lab import PushLab
from shifang.training.jobs import TrainingJob


class Sessions:
    """Only initialize an experiment when its first command arrives."""

    def __init__(self, root, layout):
        self.root = root
        if layout is not None:
            self.probe = prepare_probe(layout)

    @cached_property
    def equipment(self):
        from shifang.duty.equipment import Equipment

        return Equipment(self.root)

    @cached_property
    def intake(self):
        from shifang.duty.intake import Intake

        return Intake(self.root)

    @cached_property
    def duty(self):
        from shifang.duty.lab import DutyLab

        return DutyLab(self.root)

    @cached_property
    def dual(self):
        return DualLab(self.root)

    @cached_property
    def training(self):
        return TrainingJob(self.root)

    @cached_property
    def pushes(self):
        return PushLab(self.root)

    @cached_property
    def probe(self):
        return prepare_probe()

    @cached_property
    def assistant(self):
        from shifang.legacy.assistant.lab import Assistant

        return Assistant()

    @cached_property
    def learning(self):
        from shifang.legacy.learning.lab import Lab

        return Lab(self.root)

    def attach_contact_model(self, lab):
        self.training.status()
        if self.training.latest:
            lab.local_weights = self.training.latest / "contact.npz"

    def run_dual(self, args):
        if args["op"] == "start" and args.get("local_contact"):
            self.attach_contact_model(self.dual)
        return self.dual.command(args)

    def run_probe(self, args):
        if args["op"] == "start":
            self.probe.local_push = self.pushes.latest
            self.attach_contact_model(self.probe)
        return self.probe.command(args["op"], args)

    def train(self, args):
        if args["op"] == "start":
            self.training.status()
            self.training.start(
                args["epochs"],
                args["groups"],
                args["seed"],
                args["risk"],
                args["domain"],
            )
        elif args["op"] != "state":
            raise ValueError("无效训练请求")
        return self.training.status()

    def run_learning(self, args):
        from shifang.legacy.learning.lab import Lab

        if args["op"] == "switch":
            if self.learning.status not in ("ready", "won", "lost"):
                raise ValueError("请先结束当前任务")
            self.learning = Lab(self.root, not self.learning.example)
            return self.learning.state()
        return self.learning.command(args["op"], args)


PAGES = {
    "/equipment": "duty/equipment.html",
    "/intake": "duty/intake.html",
    "/duty": "duty/duty.html",
    "/dual": "dual/dual.html",
    "/probe": "probe/probe.html",
    "/push": "push/push.html",
    "/training": "training/training.html",
    "/assistant": "legacy/assistant.html",
    "/learning": "legacy/index.html",
}


def create_app(root="data", layout=None):
    app = Flask(__name__, static_folder=str(STATIC))
    app.config.update(MAX_CONTENT_LENGTH=4096, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    sessions = Sessions(root, layout)
    lock = threading.Lock()

    def page():
        return send_from_directory(STATIC, PAGES[request.path])

    @app.get("/")
    def home():
        # Preserve previous bookmarks and imported single-arm layouts.
        probe = layout is not None or "push" in request.args or "model" in request.args
        return send_from_directory(STATIC, PAGES["/probe" if probe else "/dual"])

    commands = {
        "/equipment": lambda args: sessions.equipment.command(args),
        "/intake": lambda args: sessions.intake.command(args),
        "/duty": lambda args: sessions.duty.command(args),
        "/dual": sessions.run_dual,
        "/probe": sessions.run_probe,
        "/push": lambda args: sessions.pushes.command(args),
        "/train": sessions.train,
        "/service": lambda args: sessions.assistant.command(args["op"], args),
        "/api": sessions.run_learning,
    }

    def command():
        if request.headers.get("X-Lab") != "1":
            abort(403)
        args = request.get_json()
        if not isinstance(args, dict) or not isinstance(args.get("op"), str):
            return jsonify(error="请指定操作"), 400
        with lock:
            try:
                return commands[request.path](args)
            except (KeyError, ValueError, TypeError, OverflowError, OSError) as exc:
                return jsonify(error=str(exc) or "请检查输入"), 400

    for path in PAGES:
        app.add_url_rule(path, view_func=page)
    for path in commands:
        app.add_url_rule(path, view_func=command, methods=["POST"])
    return app
