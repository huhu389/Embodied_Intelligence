"""Re-evaluate grip risk from wrist-relative displacement at the end of lift."""

from functools import lru_cache
import json
import numpy as np
from shifang.paths import MODELS
from .grip import vector

FILE = MODELS / "gear-tactile.json"
ACTIONS = (1, 2, 3, 4)


@lru_cache(maxsize=1)
def weights():
    return json.loads(FILE.read_text(encoding="utf8"))


def feedback(w, x, y):
    a = w.arm
    i = w.load
    o = w.items[i]
    q = w.objects[i]
    pose = w.pose[a]
    offset = max(0.027, o["h"] / 2000) - o["h"] / 2000
    slip = pose[2] - q[2] - offset
    delta = pose[:2] - q[:2]
    return np.r_[
        vector(w, i, (x * 1000, y * 1000, 0), a),
        slip,
        abs(slip),
        np.linalg.norm(delta),
        np.linalg.norm(q[4:6]),
        w.d.qvel[14 + 6 * i],
        np.linalg.norm(w.d.qvel[12 + 6 * i : 14 + 6 * i]),
    ]


def replan(w, x, y):
    if w.motion != "learned" or w.items[w.load]["family"] not in ("A", "B"):
        return
    if hasattr(w, "sensor_action"):
        w.measurement = feedback(w, x, y)
        w.action = w.sensor_action
        return
    if hasattr(w, "training_action") or not FILE.exists():
        return
    m = weights()
    sample = feedback(w, x, y)
    normalized = np.clip((sample - m["mean"]) / m["scale"], -4, 4)
    values = np.tanh(normalized @ m["w"] + m["b"]) @ m["v"] + m["bias"]
    best = ACTIONS[int(np.argmax(values))]
    if best != w.action:
        w.count_event("adapted")
        w.action = best
