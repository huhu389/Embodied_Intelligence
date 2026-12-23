"""Small reproducible case checks, using the released models and independent logs."""
from pathlib import Path
import json
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1] / "Embodied_Intelligence"
sys.path.insert(0, str(ROOT))
from experiment import Experiment
from dual_task import DualTask, example_model
import numpy as np
import mujoco

OUT = Path(__file__).parent / "validation.json"


def finish(e):
    e.tick(5000)
    if e.status == "budget":
        e.command("stop", {})
    if not e.runs:
        raise RuntimeError(e.status)
    return e.runs[-1]


def probe_case():
    e = Experiment()
    c = dict(items=-1, strategy="active", errors=0, noise=0.035,
             loads=[0, 140, 360], friction=[1.25, 1.15, 1.1], seed=42,
             objective="threshold", target=200, budget=6)
    e.command("start", dict(config=c, forget=True))
    return finish(e)


def clutter_case():
    e = Experiment()
    c = dict(items=8, layout_seed=4, strategy="learned", errors=1, noise=0.1)
    e.prepare(c, True)
    x, y = e.depth[2][:2]
    e.command("drag", dict(index=4, xy=[x + 0.072, y], release=True))
    before = dict(blocked=e.blocked.copy(), centers=e.centers.copy(), depth=e.depth)
    e.command("start", dict(config=c))
    return dict(before=before, run=finish(e))


def until(t, prefix):
    for _ in range(1700):
        if t.stage.startswith(prefix):
            return
        if t.result:
            raise RuntimeError((t.stage, t.result))
        t.tick(1)
    raise TimeoutError(prefix)


def dual_case():
    t = DualTask(dict(seed=0, mu=0.8, shape="box"), example_model(), "example")
    until(t, "试提 · 定位")
    t.disturb(dict(index=0, xy=[-0.14, 0.07], release=False))
    t.disturb(dict(index=0, xy=[-0.11, 0.07], release=True))
    until(t, "搬运至")
    t.disturb(dict(index=7, xy=[0, -0.205], release=True))
    t.tick(2000)
    return dict(config=t.config, result=t.result, replans=t.replans,
                edits=t.edits, events=t.events, measurements=t.measurements,
                objects=t.e.objects.tolist(), samples=t.e.samples, pushes=t.pushes)


def default(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def main():
    result = dict(version=mujoco.__version__, numpy=np.__version__, python=sys.version,
                  cases={})
    for key, fn in (("probe", probe_case), ("clutter", clutter_case), ("dual", dual_case)):
        try:
            data = fn()
            result["cases"][key] = dict(completed=True, data=data)
            report = data.get("run", data)
            print(key, report.get("result"), report.get("evaluation"), flush=True)
        except Exception as exc:
            result["cases"][key] = dict(completed=False, error=str(exc), traceback=traceback.format_exc())
            print(key, "ERROR", repr(exc), flush=True)
        OUT.write_text(json.dumps(result, ensure_ascii=False, default=default, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
