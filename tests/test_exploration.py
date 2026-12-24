import gzip
import hashlib
import json
import unittest

import numpy as np

from shifang.contact.inference import Belief
from shifang.dual.exploration import BUDGET, WEIGHTS, decide, estimate, published
from shifang.dual.policy import example_model
from shifang.dual.task import DualTask
from shifang.paths import DATASETS, MODELS


def experiment(**args):
    cfg = dict(
        seed=0,
        mu=0.8,
        loads=[140, 201, 55],
        friction=[0.72, 0.62, 0.76],
        objective="threshold",
        strategy="explore",
    )
    cfg.update(args)
    return DualTask(cfg, example_model(), "example")


class ExplorationTests(unittest.TestCase):
    def test_weights_and_split(self):
        info = json.loads((MODELS / "dual-training.json").read_text())
        archive = DATASETS / "dual-probes.npz"
        self.assertEqual(
            hashlib.sha256(archive.read_bytes()).hexdigest(), info["source_sha256"]
        )
        self.assertEqual(
            hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(), info["sha256"]
        )
        with np.load(archive) as data:
            self.assertEqual(len(np.unique(data["seed"])), 768)
            x = data["trace"][data["seed"] >= 400720]
        self.assertEqual(x.shape, (96, 52, 2))
        mu, sd = estimate(x, published())
        self.assertTrue(np.all(np.isfinite(mu)))
        self.assertTrue(np.all(sd > 0))
        self.assertGreater(np.ptp(sd), 0.1)
        self.assertGreater(published()["support"].sum(), 0)

    def test_paired_benchmarks(self):
        from benchmarks.dual_explore import summarize

        for name, n in (("eval", 736), ("stress", 384)):
            report = json.loads((MODELS / f"dual-{name}.json").read_text())
            self.assertEqual(
                report["sha256"], hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
            )
            with gzip.open(
                MODELS / f"dual-{name}.jsonl.gz", "rt", encoding="utf8"
            ) as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(len(rows), n)
            self.assertEqual(report["results"], summarize(rows))
            self.assertTrue(
                all(
                    r["probes"] <= BUDGET
                    and r["success"]
                    == (
                        (r["placed"] and not r["wrong"])
                        or (r["rejected"] and r["group"] in ("absent", "negative"))
                    )
                    for r in rows
                )
            )
            for r in rows:
                if r["group"] == "drag":
                    self.assertEqual(r["edits"], 1)
            overall = report["results"]["all"]
            self.assertGreater(
                overall["explore"]["correct"], overall["tuned"]["correct"]
            )

    def test_near_recheck_and_no_label_leak(self):
        t = experiment()
        self.assertNotIn("loads", t.state()["config"])
        self.assertNotIn("friction", t.state()["config"])
        t.tick(7000)
        self.assertTrue(t.result["success"])
        self.assertEqual(t.result["selected"], 1)
        self.assertLessEqual(len(t.measurements), BUDGET)
        self.assertTrue(any(d["action"].startswith("复核") for d in t.decisions))
        self.assertEqual({r["arm"] for r in t.measurements}, {0, 1})
        self.assertTrue(all(r["prediction"]["sd"] > 0 for r in t.measurements))
        json.dumps(t.state(), allow_nan=False)

    def test_negative_and_no_budget(self):
        t = experiment(loads=[60, 120, 170])
        t.tick(7000)
        self.assertTrue(t.result["abstained"] and t.result["success"])
        self.assertFalse(t.result["placed"])
        b = [Belief(mean=201.0, sd=1.0, fresh=True) for _ in range(3)]
        for mode in ("explore", "tuned", "adaptive", "window"):
            self.assertIn(decide(b, [0, 1, 2], False, 200, mode, 0)[0], (0, 1))
            b[2].fresh = False
            self.assertEqual(decide(b, [0, 1, 2], True, 200, mode, 0)[0], 1)
            b[2].fresh = True
        with self.assertRaises(ValueError):
            experiment(strategy="invalid")

    def test_disturbance_invalidates_and_replans(self):
        t = experiment(loads=[360, 40, 140])
        for _ in range(2000):
            if t.stage.startswith("抓取 · 对齐"):
                break
            t.tick(1)
        self.assertTrue(t.memory[0].fresh)
        t.disturb(dict(index=0, xy=[-0.13, 0.07], release=True))
        self.assertFalse(t.memory[0].fresh)
        t.tick(7000)
        self.assertTrue(t.result["success"])
        self.assertGreaterEqual(sum(m["i"] == 0 for m in t.measurements), 2)
        self.assertLessEqual(len(t.measurements), BUDGET)
