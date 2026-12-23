import hashlib
import json
import unittest

import numpy as np

from shifang.contact.slip import SLIP, SlipNet
from shifang.paths import DATASETS, MODELS
from shifang.probe.experiment import Experiment, validate


class SlipTests(unittest.TestCase):
    def test_held_out_low_friction(self):
        with np.load(DATASETS / "contact.npz") as data:
            mask = data["meta"][:, 0] == 3
            trace = data["trace"][mask, 3]
            truth = data["meta"][mask, 4]
        model = SlipNet()
        pred = model.predict(trace)
        force = (trace[:, -6:, 0].mean(-1) * 1000 / 9.81 - 90).clip(0, 480)
        self.assertLess(np.abs(pred - truth).mean(), np.abs(force - truth).mean())
        self.assertAlmostEqual(model.predict(trace[0]), pred[0], places=3)
        with self.assertRaises(ValueError):
            model.predict(trace[0, :, :1])

    def test_demo_replays_and_checks_delivery(self):
        cfg = dict(
            loads=[40, 360, 140], friction=[0.71, 0.62, 0.78], noise=0.1, errors=1
        )
        lab = Experiment()
        for strategy in ("active", "retry_force", "slip"):
            lab.command("start", dict(config=dict(cfg, strategy=strategy), forget=True))
            lab.tick(5000)
            self.assertLessEqual(lab.count, 6)
            self.assertEqual(
                lab.runs[-1]["evaluation"]["success"], strategy != "active"
            )
            self.assertEqual([r["grip"] for r in lab.samples[:2]], [0, 1])
        self.assertEqual(lab.samples[-1]["prediction"]["estimator"], "slip")
        self.assertEqual(lab.result["selected"], 1)
        with self.assertRaises(ValueError):
            validate(dict(strategy="slip", items=0))

    def test_fixed_benchmark_and_fingerprint(self):
        results = json.loads((MODELS / "slip-eval.json").read_text())
        self.assertEqual(
            results["weights_sha256"], hashlib.sha256(SLIP.read_bytes()).hexdigest()
        )
        for cohort in ("original", "fresh"):
            group = results[cohort]["slippery"]
            self.assertEqual(group["slip"]["n"], group["active"]["n"])
            self.assertGreater(group["slip"]["success"], group["active"]["success"])
            self.assertGreater(
                group["slip"]["success"], group["retry_force"]["success"]
            )
            self.assertEqual(group["slip"]["wrong"], 0)
