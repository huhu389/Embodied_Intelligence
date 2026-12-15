"""Local single-user lab. Use one browser tab per data directory."""

import argparse
import json
import threading
import webbrowser
from pathlib import Path

from flask import Flask, send_from_directory, request, abort, jsonify
from lab import Lab
from sim import scene
from assistant_lab import Assistant
from experiment import Experiment


def create_app(root="data"):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=4096, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    lab = Lab(root)
    lock = threading.Lock()
    assistant = None
    experiment = Experiment()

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5178)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    application = create_app(args.data)
    if args.open:
        threading.Timer(
            1.0, webbrowser.open, args=[f"http://127.0.0.1:{args.port}"]
        ).start()
    import logging

    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    print(f"http://127.0.0.1:{args.port}", flush=True)
    application.run(host="127.0.0.1", port=args.port, threaded=False)
