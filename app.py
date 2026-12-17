"""Local single-user lab. Use one browser tab per data directory."""

import argparse
import errno
import json
import math
import socket
import threading
import webbrowser
from pathlib import Path

from flask import Flask, send_from_directory, request, abort, jsonify
from werkzeug.serving import make_server
from lab import Lab
from sim import scene
from assistant_lab import Assistant
from experiment import Experiment
from training_jobs import TrainingJob
from push_lab import PushLab
from dual_lab import DualLab


def create_app(root="data", layout=None):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=4096, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    lab = Lab(root)
    lock = threading.Lock()
    assistant = None
    experiment = Experiment()
    if layout is None:
        experiment.prepare(dict(items=8, layout_seed=4), True)
    else:
        # Replay visible object poses only. Start a fresh trial with no labels,
        # inherited measurements or robot motion from the earlier session.
        saved = json.loads(Path(layout).read_text(encoding="utf-8-sig"))
        config = {k: saved["config"][k] for k in ("items", "layout_seed", "shape")}
        poses = saved["frame"][6:]
        if (
            config["items"] not in (0, 4, 8)
            or len(poses) != 7 * (3 + config["items"])
            or not all(math.isfinite(v) and abs(v) <= 1.01 for v in poses)
            or any(
                abs(math.hypot(*poses[k + 3 : k + 7]) - 1) > 0.01
                for k in range(0, len(poses), 7)
            )
        ):
            raise ValueError("桌面快照中的物体姿态无效")
        experiment.prepare(config, True, poses)
    training = TrainingJob(root)
    pushes = PushLab(root)
    dual = DualLab(root)

    @app.get("/dual")
    def dual_page():
        return send_from_directory(app.static_folder, "dual.html")

    @app.post("/dual")
    def dual_command():
        if request.headers.get("X-Lab") != "1":
            abort(403)
        with lock:
            try:
                args = request.get_json()
                if args["op"] == "start" and args.get("local_contact"):
                    training.status()
                    if training.latest:
                        dual.local_weights = training.latest / "contact.npz"
                return dual.command(args)
            except (KeyError, TypeError, ValueError, OverflowError, OSError) as e:
                return jsonify(error=str(e) or "请检查双臂控制参数"), 400

    @app.get("/push")
    def push_page():
        return send_from_directory(app.static_folder, "push.html")

    @app.post("/push")
    def push_command():
        if request.headers.get("X-Lab") != "1":
            abort(403)
        args = request.get_json()
        with lock:
            try:
                return pushes.command(args)
            except (KeyError, TypeError, ValueError, OverflowError, OSError) as e:
                return jsonify(error=str(e) or "请检查输入"), 400

    @app.get("/training")
    def training_page():
        return send_from_directory(app.static_folder, "training.html")

    @app.post("/train")
    def train():
        if request.headers.get("X-Lab") != "1":
            abort(403)
        args = request.get_json()
        with lock:
            try:
                if args["op"] == "start":
                    training.status()
                    training.start(
                        args["epochs"],
                        args["groups"],
                        args["seed"],
                        args["risk"],
                        args["domain"],
                    )
                elif args["op"] != "state":
                    raise ValueError("无效训练请求")
                return training.status()
            except (KeyError, TypeError, ValueError, OSError) as e:
                return jsonify(error=str(e) or "无效参数"), 400

    @app.get("/")
    def home():
        return send_from_directory(app.static_folder, "probe.html")

    @app.post("/probe")
    def probe():
        if request.headers.get("X-Lab") != "1":
            abort(403)
        args = request.get_json()
        with lock:
            try:
                if args["op"] == "start":
                    training.status()
                    experiment.local_push = pushes.latest
                    if training.latest:
                        experiment.local_weights = training.latest / "contact.npz"
                return experiment.command(args["op"], args)
            except (KeyError, TypeError, ValueError, OverflowError) as e:
                return jsonify(error=str(e) or "无效参数"), 400

    @app.get("/assistant")
    def tabletop_assistant():
        return send_from_directory(app.static_folder, "assistant.html")

    @app.get("/learning")
    def learning():
        return send_from_directory(app.static_folder, "index.html")

    @app.post("/service")
    def service():
        nonlocal assistant
        if request.headers.get("X-Lab") != "1":
            abort(403)
        args = request.get_json()
        with lock:
            try:
                if assistant is None:
                    assistant = Assistant()
                return assistant.command(args["op"], args)
            except (KeyError, ValueError, TypeError, OverflowError) as e:
                return jsonify(error=str(e) or "无效参数"), 400

    @app.post("/api")
    def command():
        nonlocal lab
        if request.headers.get("X-Lab") != "1":
            abort(403)
        args = request.get_json()
        with lock:
            try:
                op = args["op"]
                if op == "switch":
                    if lab.status not in ("ready", "won", "lost"):
                        raise ValueError("请先结束当前任务")
                    lab = Lab(root, not lab.example)
                    return lab.state()
                if op == "replay":
                    row = next(r for r in lab.episodes if r["id"] == args["id"])
                    frames = json.loads(
                        (lab.folder / (row["id"] + ".json")).read_text()
                    )
                    return dict(frames=frames, goal=scene(row["seed"])[1], row=row)
                return lab.command(op, args)
            except (KeyError, ValueError, TypeError, StopIteration, OverflowError) as e:
                return jsonify(error=str(e) or "无效参数"), 400

    return app


def desktop_port(preferred):
    """Keep an existing lab session intact when the desktop launcher runs again."""
    with socket.socket() as test:
        try:
            test.bind(("127.0.0.1", preferred))
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
            return 0  # The OS will assign an unused loopback port.
    return preferred


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5178)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--open", action="store_true")
    parser.add_argument(
        "--layout", type=Path, help="Start with object poses saved from /probe state"
    )
    args = parser.parse_args()
    application = create_app(args.data, args.layout)
    import logging

    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    port = desktop_port(args.port) if args.open else args.port
    with make_server("127.0.0.1", port, application) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(url, flush=True)
        if args.open:
            threading.Thread(
                target=webbrowser.open, args=(url + "/dual",), daemon=True
            ).start()
        server.serve_forever()
