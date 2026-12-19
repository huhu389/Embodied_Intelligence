"""Regression tests using the saved weights, MuJoCo and held-out sensor traces."""

import hashlib
import json
import unittest
from tempfile import TemporaryDirectory

import numpy as np

from app import create_app
from shifang.contact.model import ContactNet, decide_grip
from shifang.paths import ROOT
from shifang.physics.probe_world import LEVELS, Rig
from shifang.probe.experiment import Experiment
from shifang.training.collect_contact import collect_group


class ContactTests(unittest.TestCase):
    def test_dataset_and_replay(self):
        metrics = json.loads((ROOT / "models/metrics.json").read_text())
        sets = []
        for file, key in [("contact", "sha256"), ("slippery", "extra_sha256")]:
            path = ROOT / "datasets" / (file + ".npz")
            self.assertEqual(
                hashlib.sha256(path.read_bytes()).hexdigest(), metrics[key]
            )
            with np.load(path) as batch:
                sets.append(batch["meta"])
                self.assertEqual(batch["trace"].shape, (len(sets[-1]), 4, 52, 2))
                self.assertTrue(np.isfinite(batch["trace"]).all())
                self.assertTrue(np.isfinite(batch["actual"]).all())
                meta, trace, actual = collect_group((int(sets[-1][0, 0]), 0))
                np.testing.assert_allclose(batch["meta"][0], meta)
                np.testing.assert_allclose(batch["trace"][0], trace, atol=0.02)
                np.testing.assert_allclose(batch["actual"][0], actual, atol=0.02)
        m = np.concatenate(sets)
        self.assertEqual(len(m), len(np.unique(m[:, 1])))
        self.assertEqual(
            np.bincount(m[:, 0].astype(int)).tolist(), [2048, 256, 256, 256, 1024, 128]
        )
        self.assertTrue(np.all(m[m[:, 0] >= 3, 5] < 0.85))
        self.assertTrue(np.all(m[m[:, 0] < 3, 5] >= 0.85))

    def test_saved_inference_matches_held_out_metrics(self):
        net = ContactNet()
        report = json.loads((ROOT / "models/metrics.json").read_text())
        with np.load(ROOT / "datasets/contact.npz") as data:
            for split, key in [(2, "test"), (3, "low_friction")]:
                ix = data["meta"][:, 0] == split
                gt = data["actual"][ix]
                valid = (gt[..., 0] >= 12) & (abs(gt[..., 1]) < 3)
                scores, stable, y = net.predict(
                    data["trace"][ix], np.broadcast_to(np.arange(4), valid.shape)
                )
                action = decide_grip(scores[:, 0], stable[:, 0])
                np.testing.assert_allclose(scores.sum(-1), 1, atol=1e-6)
                self.assertGreater(len(np.unique(action)), 1)
                self.assertEqual(
                    int(valid[np.arange(len(valid)), action].sum()),
                    report[key]["learned"]["stable"],
                )
                mae = abs(y - data["meta"][ix, 4, None])[valid].mean()
                self.assertAlmostEqual(mae, report[key]["mass_mae_g"], places=3)

    def test_actual_deployment_and_memory(self):
        e = Experiment()
        config = dict(strategy="learned", errors=1, noise=0.1)
        e.command("start", dict(config=config))
        e.tick(5000)
        self.assertTrue(e.runs[-1]["evaluation"]["success"])
        first, retry = e.samples[-2:]
        self.assertFalse(first["accepted"])
        self.assertEqual(first["i"], retry["i"])
        self.assertEqual(
            LEVELS.index(retry["grip"]), np.argmax(first["prediction"]["actions"])
        )
        self.assertEqual(retry["estimate"], round(retry["prediction"]["mass"], 1))
        e.command("start", dict(config=dict(config, loads=[360, 140, 0])))
        e.tick(5000)
        self.assertLess(e.memory[2].change, -300)
        e.command("start", dict(config=dict(strategy="active")))
        self.assertTrue(all(b.mean is None for b in e.memory))

    def test_noise_and_contact(self):
        a, b = [
            Rig([80] * 3, [0.55, 1.0, 1.2], "cup", 42, 0.1, errors) for errors in [0, 1]
        ]
        self.assertNotEqual(b.gap_error, a.gap_error)
        self.assertEqual(a.depth(0.0523), 0.0523)
        depth_mm = b.depth(0.0523) * 1000
        self.assertAlmostEqual(depth_mm, round(depth_mm))
        np.testing.assert_allclose(b.model.geom_friction[-3:, 0], [0.55, 1.0, 1.2])

    def test_training_api_and_missing_weights(self):
        with TemporaryDirectory(dir=".") as dest:
            client = create_app(dest).test_client()
            headers = {"X-Lab": "1"}
            self.assertEqual(client.post("/train", json={}).status_code, 403)
            response = client.post("/train", json={"op": "state"}, headers=headers).json
            self.assertEqual(response["published"]["epochs"], 100)
            self.assertFalse(response["running"])
            self.assertIsNone(response["local"])
            self.assertEqual(response["benchmark"]["learned"]["slippery"][:2], [28, 60])
            self.assertEqual(
                client.post(
                    "/train",
                    json=dict(
                        op="start",
                        epochs=2,
                        groups=128,
                        seed=9,
                        risk=8,
                        domain="invalid",
                    ),
                    headers=headers,
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/probe",
                    json=dict(op="start", config={"strategy": "local"}),
                    headers=headers,
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post("/probe", json=dict(op="state"), headers=headers).json[
                    "config"
                ]["strategy"],
                "active",
            )
