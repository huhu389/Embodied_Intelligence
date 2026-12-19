"""Restore the single-arm tabletop without importing labels or sensor history."""

import json
import math
from pathlib import Path

from shifang.probe.experiment import Experiment


def prepare_probe(layout=None):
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
    return experiment
