"""Live dual manipulation, perturbations and backward compatible rotations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from shifang.dual.config import ITEMS
from shifang.dual.lab import DualLab
from shifang.dual.policy import example_model, fit, predict
from shifang.dual.task import DualTask
from shifang.dual.world import HOME, DualWorld


def until(task, stage):
    for _ in range(1700):
        if task.stage.startswith(stage):
            return
        if task.result:
            break
        task.tick(1)
    raise AssertionError((task.stage, task.result))


def task(**options):
    return DualTask(dict(seed=0, mu=0.8, **options), example_model(), "example")


class LiveTests(unittest.TestCase):
    def test_fetch_tabletop_items(self):
        for name, index in ITEMS.items():
            with self.subTest(name=name):
                t = DualTask(dict(seed=0, mu=0.8, item=name), None, "fetch")
                t.tick(1000)
                self.assertTrue(t.result["success"], t.result)
                self.assertEqual(t.result["selected"], index)
                self.assertFalse(t.measurements)
                self.assertGreater(
                    max(row["frame"][14 + 7 * index] for row in t.e.samples), 0.085
                )
                self.assertLess(
                    np.linalg.norm(t.e.objects[index, :2] - [0, -0.205]), 0.032
                )
        with self.assertRaises(ValueError):
            task(item="手机")

    def test_pen_disturbance(self):
        t = task(item="记号笔")
        t.tick(10)
        t.disturb(dict(index=6, xy=[-0.18, -0.16], release=True))
        t.tick(1500)
        self.assertEqual(t.replans, 1)
        self.assertTrue(t.result["success"], t.result)

    def test_wrist_and_legacy_commands(self):
        e = DualWorld(0, 0.8)
        p = np.column_stack((HOME, [np.pi / 3, -np.pi / 4]))
        for _ in range(25):
            e.step(p)
        np.testing.assert_allclose(e.samples[-1]["angles"], [60, -45], atol=0.2)
        np.testing.assert_allclose(e.measured(), HOME, atol=0.001)
        weights, _ = fit([dict(anchors=e.anchors, samples=e.samples)])
        np.testing.assert_allclose(
            predict(weights, e.anchors)[-1, :, 4], p[:, 4], atol=0.01
        )
        old = dict(
            weights, w=weights["w"].reshape(1, -1, 2, 5)[:, :, :, :4].reshape(1, -1, 8)
        )
        self.assertTrue(np.all(predict(old, e.anchors)[:, :, 4] == 0))

    def test_live_box_redirect(self):
        t = task(shape="box")
        until(t, "试提 · 定位")
        self.assertNotIn("loads", t.state()["config"])
        t.disturb(dict(index=0, xy=[-0.14, 0.07], release=False))
        self.assertTrue(t.state()["dragging"])
        self.assertTrue(np.all(t.e.d.xfrc_applied == 0))
        t.disturb(dict(index=0, xy=[-0.11, 0.07], release=True))
        until(t, "搬运至")
        self.assertEqual(t.carry, (1, 1))
        self.assertAlmostEqual(t.e.samples[-1]["angles"][1], 32, delta=2)
        with self.assertRaises(ValueError):
            t.disturb(dict(index=1, xy=[0, 0], release=True))
        t.disturb(dict(index=7, xy=[0, -0.205], release=True))
        t.tick(2000)
        self.assertEqual(t.replans, 2)
        self.assertTrue(t.result["success"])
        self.assertGreater(abs(t.e.objects[1, 0]), 0.08)
        self.assertEqual({m["arm"] for m in t.measurements}, {0, 1})
        self.assertTrue(all(len(m["trace"]) == 52 for m in t.measurements))
        self.assertTrue(
            all(abs(b.mean - v) < 30 for b, v in zip(t.memory, [40, 360, 140]))
        )

    def test_cup_remeasure(self):
        t = task(loads=[360, 40, 140], objective="threshold")
        until(t, "抓取 · 对齐")
        self.assertTrue(t.memory[0].fresh)
        t.disturb(dict(index=0, xy=[-0.115, 0.07], release=True))
        self.assertFalse(t.memory[0].fresh)
        t.tick(2000)
        self.assertTrue(t.result["success"])
        self.assertEqual(t.result["selected"], 0)
        self.assertGreaterEqual(
            sum(m["i"] == 0 and m["accepted"] for m in t.measurements), 2
        )
        self.assertLess(np.linalg.norm(t.e.objects[0, :2] - [0, -0.205]), 0.032)

    def test_live_session(self):
        lab = DualLab(Path(self.enterContext(TemporaryDirectory())))

        def call(op, **args):
            return lab.command(dict(op=op, token=lab.token, **args))

        with self.assertRaises(ValueError):
            call("start", seed=1, mu=1, loads=[-1, 2, 3])
        initial = call("start", seed=1, mu=1)
        self.assertEqual(initial["mode"], "running")
        self.assertNotIn("samples", initial)
        self.assertEqual(call("tick")["steps"], 3)
        self.assertEqual(call("stop")["mode"], "autonomous")
        self.assertEqual(len(call("export")["trials"]), 1)
        self.assertFalse(lab.history)
