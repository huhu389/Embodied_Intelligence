"""Isolated teleoperation tests. No fixtures are added to the user's dataset."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app import create_app
from shifang.dual.lab import DualLab
from shifang.dual.world import HOME, DualWorld
from shifang.paths import DATASETS


class DualTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_independent_xyz_and_grip(self):
        e = DualWorld(0, 0.8)
        self.assertEqual(e.model.nu, 12)
        p = HOME.copy()
        p[1] = [0.25, 0.07, 0.09, 0.035]
        for _ in range(34):
            e.step(p)
        np.testing.assert_allclose(e.measured(), p, atol=0.001)
        p[1, 0] = -0.2
        for _ in range(60):
            limited = e.step(p)
        self.assertTrue(limited)
        self.assertGreaterEqual(e.pose[1, 0] - e.pose[0, 0], 0.14)
        self.assertTrue(np.all(e.d.xfrc_applied == 0))

    def test_physics_training_and_transfer(self):
        lab = DualLab(self.root)
        path = DATASETS / "dual-smoke.json"
        fixture = json.loads(path.read_text(encoding="utf8"))
        lab.reset(fixture["seed"], fixture["mu"])
        for command in fixture["commands"]:
            lab.command(dict(op="step", target=command, token=lab.token))
        lab.save("test")
        self.assertTrue(lab.history[0]["result"]["success"])
        self.assertTrue(all(lab.history[0]["contacts"]))
        lab.train()
        lab = DualLab(self.root)
        self.assertEqual(lab.info["ids"], [lab.history[0]["id"]])
        new = lab.run(1, 0.8)
        self.assertTrue(new.result()["success"])
        self.assertFalse(np.allclose(new.pose, lab.run(0, 0.8).pose))
        data = lab.command(dict(op="evaluate", token=lab.token))
        self.assertEqual(len(data["rows"]), 6)
        self.assertFalse(any(r["seed"] == 0 for r in data["rows"]))
        for actual, expected in zip(data["rows"], fixture["results"]):
            for key in ("raw", "learned"):
                self.assertEqual(actual[key]["success"], expected[key]["success"])
        self.assertEqual(lab.command(dict(op="export"))["reports"], [data])

    def test_failure_and_invalid_input(self):
        lab = DualLab(self.root)
        for _ in range(4):
            lab.command(dict(op="step", target=HOME.tolist(), token=lab.token))
        lab.save("test")
        self.assertFalse(lab.history[0]["result"]["success"])
        with self.assertRaises(ValueError):
            lab.train()
        for bad in ([1, 2], [[float("nan")] * 4] * 2):
            with self.assertRaises(ValueError):
                lab.world.step(bad)
        with self.assertRaises(ValueError):
            lab.command(dict(op="replay", id="../bad", token=lab.token))

    def test_api_and_replay(self):
        client = create_app(self.root).test_client()

        def post(op, **data):
            return client.post(
                "/dual", json=dict(op=op, **data), headers={"X-Lab": "1"}
            )

        self.assertEqual(client.post("/dual", json={"op": "state"}).status_code, 403)
        token = post("state").get_json()["token"]
        self.assertEqual(post("run", token=token, seed=0, mu=1).status_code, 400)
        for _ in range(4):
            response = post("step", target=HOME.tolist(), token=token)
            self.assertEqual(len(response.get_json()["frame"]), 89)
        r = post("save", member="QA", token=token).get_json()["history"][0]
        replay = post("replay", id=r["id"], token=token).get_json()
        self.assertEqual(len(replay["samples"]), r["steps"] + 1)
        post("reset", seed=123, mu=0.6, token=token)
        self.assertEqual(
            post("step", target=HOME.tolist(), token=token).status_code, 400
        )
