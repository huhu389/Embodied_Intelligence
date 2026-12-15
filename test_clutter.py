"""Exercise physics, scene staging, trained clearance and human recovery."""

import json
from pathlib import Path
import unittest
import numpy as np
from clearance import weights
from clutter_benchmark import trial
from experiment import Experiment

BASE = dict(items=8, layout_seed=4, strategy="learned", errors=1, noise=0.1)


def drag(e, i, x, y, release=True):
    return e.command("drag", dict(index=i, xy=[x, y], release=release))


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.e = Experiment()
        self.e.prepare(BASE, True)

    def test_layout_and_released_force(self):
        e = self.e
        original = e.rig.frame()
        self.assertEqual(len(original), 6 + 7 * 11)
        self.assertEqual(len(e.centers), 3)
        x, y = e.depth[0][:2]
        drag(e, 0, x - 0.09, y, False)
        intermediate = e.rig.frame()[6]
        self.assertGreater(intermediate, x - 0.08)
        self.assertLess(intermediate, x)
        self.assertTrue(np.all(e.rig.d.xfrc_applied == 0))
        drag(e, 0, x - 0.09, y)
        edited = e.rig.frame()[6]
        self.assertAlmostEqual(edited, x - 0.09, delta=0.006)
        self.assertEqual(e.interventions[-1]["invalidated"], ["A"])
        e.command("start", dict(config=BASE))
        self.assertAlmostEqual(edited, e.rig.frame()[6], delta=0.002)
        e.command("stop", {})
        e.command("reveal", {})
        log = e.command("export", {})["runs"][-1]
        self.assertEqual(len(log["interventions"][0]["path"]), 2)
        self.assertAlmostEqual(log["initial_pose"][0], edited, delta=0.002)
        e.command("scene", dict(items=8, shape="cup", layout_seed=4))
        self.assertEqual(e.rig.frame(), original)

    def test_tape_occlusion_and_recovery(self):
        e = self.e
        x, y = e.depth[2][:2]
        drag(e, 4, x + 0.072, y)
        self.assertIn(2, e.blocked)
        self.assertNotIn(2, e.centers)
        e.command("start", dict(config=BASE))
        e.tick(5000)
        self.assertEqual(e.status, "finished")
        self.assertEqual(len(e.interventions), 1)
        self.assertEqual(e.pushes[0]["body"], 4)
        self.assertGreater(e.pushes[0]["displacement_mm"], 40)
        self.assertTrue(e.pushes[0]["cleared"])
        self.assertTrue(np.all(e.rig.d.xfrc_applied == 0))
        self.assertIn(2, [r["i"] for r in e.samples])
        self.assertTrue(e.runs[-1]["evaluation"]["success"])

    def test_interrupt_and_replan(self):
        e = self.e
        e.command("start", dict(config=BASE))
        e.tick(6)
        i = e.focus
        x, y = e.depth[i][:2]
        e.command("pause", {})
        drag(e, i, x, y - 0.07)
        self.assertEqual(e.status, "paused")
        self.assertEqual(e.events[-1]["tag"], "重规划")
        self.assertFalse(e.memory[i].fresh)
        self.assertEqual(e.samples, [])
        e.command("pause", {})
        e.tick(5000)
        self.assertNotEqual(e.status, "running")
        self.assertLess(len(e.samples), e.count)

    def test_robot_clears_output_without_operator(self):
        e = self.e
        drag(e, 10, 0, -0.205)
        self.assertTrue(e.tray_busy)
        e.command("start", dict(config=BASE))
        self.assertTrue(e.clearing)
        e.command("pause", {})
        q = e.rig.frame()
        e.tick(40)
        self.assertEqual(q, e.rig.frame())
        e.command("pause", {})
        e.tick(5000)
        self.assertEqual(e.status, "finished")
        self.assertTrue(e.runs[-1]["evaluation"]["success"])
        self.assertEqual(e.pushes[0]["target"], -1)
        self.assertTrue(e.pushes[0]["cleared"])

    def test_no_path_is_terminal(self):
        from unittest.mock import patch

        e = self.e
        drag(e, 10, 0, -0.205)
        with patch("workspace_scene.plan", return_value=None):
            e.command("start", dict(config=BASE))
            e.tick(5000)
        self.assertEqual(e.status, "finished")
        self.assertEqual(e.result["outcome"], "abstain")
        self.assertFalse(e.pushes)

    def test_invalid_input(self):
        for idx, x in [(11, 0), (-1, 0.1), (0, float("nan")), (0, 1e400)]:
            with self.assertRaises(ValueError):
                drag(self.e, idx, x, 0.1)
        self.e.prepare({}, True)
        with self.assertRaises(ValueError):
            drag(self.e, 0, 0.1, 0.1)

    def test_held_out_classifier(self):
        root = Path(__file__).parent
        report = json.loads((root / "models/clearance.json").read_text())
        w, b, t = weights()
        with np.load(root / "datasets/clearance.npz") as f:
            self.assertEqual(len(np.unique(f["meta"][:, 0])), 2048)
            expected = report["test"]
            y = f["y"][-expected["n"] :]
            pred = 1 / (1 + np.exp(-(f["x"][-len(y) :] @ w + b))) >= t
        self.assertEqual((~pred & y).sum(), expected["missed"])
        self.assertEqual((pred & ~y).sum(), expected["false_alarm"])

    def test_paired_replay(self):
        data = json.loads(
            (Path(__file__).parent / "models/autonomous.json").read_text()
        )
        for i, name in enumerate(["scatter", "clutter", "drag"]):
            self.assertEqual(data[i * 40], trial((0, name)))

    def test_side_contact_outlier(self):
        e = self.e
        c = dict(
            BASE,
            seed=14000031,
            layout_seed=14000031,
            shape="box",
            loads=[140, 360, 40],
            friction=[1.3962187497396612, 1.4718271609012517, 1.4194390562391708],
        )
        e.command("start", dict(config=c))
        e.tick(8)
        x, y = e.centers[0]
        drag(e, 0, x + 0.08, y)
        e.tick(5000)
        self.assertTrue(
            any(
                "估重与净力偏差" in row["reason"] and not row["accepted"]
                for row in e.samples
            )
        )
        self.assertEqual(e.result["selected"], 1)
