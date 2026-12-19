"""Physics, policy selection and human-in-the-loop training regression tests."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from app import create_app
from shifang.push.lab import PushLab
from shifang.push.model import DATA, PUBLISHED, load_model, score
from shifang.push.planner import plan
from shifang.training.train_push import evaluate


class PushTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_saved_evaluation(self):
        with np.load(DATA, allow_pickle=False) as f:
            m, x, y = f["meta"], f["x"], f["y"]
        self.assertEqual(len(np.unique(m[:, 1])), len(x))
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(np.ptp(m[:, 4]), 0.9)
        r = json.loads(PUBLISHED.with_suffix(".json").read_text())
        b = sum(r["groups"][:2])
        self.assertEqual(evaluate(x[b:], y[b:], load_model()), r["test"])

    def test_preference_updates_deployed_weights(self):
        lab = PushLab(self.root)
        case = lab.challenge(28, 0.8)
        e = lab.e
        original = e.rig.frame()
        before = plan(e.points, e.ids, e.depth, [0], [])
        self.assertEqual(before["policy"], "network")
        self.assertEqual(before["start"], lab.moves[lab.best]["start"])
        with self.assertRaises(ValueError):
            lab.compare(case["token"], lab.best)
        result = lab.compare(case["token"], 0)
        self.assertEqual([r["success"] for r in result["results"]], [False, True])
        self.assertEqual(original, e.rig.frame())
        label = dict(token=case["token"], member="Test", reason="避免偏心接触", pick=0)
        with self.assertRaises(ValueError):
            lab.label(label)
        lab.label(dict(label, pick=1))
        with self.assertRaises(ValueError):
            lab.label(dict(label, pick=1))
        lab.command(dict(op="train", mode="human"))
        after = plan(e.points, e.ids, e.depth, [0], [], lab.latest)
        self.assertEqual(after["policy"], "local")
        self.assertEqual(after["start"], lab.moves[0]["start"])
        self.assertTrue(
            lab.command(dict(op="retest", token=case["token"]))["result"]["success"]
        )
        fresh = PushLab(self.root)
        self.assertEqual(fresh.latest, lab.latest)
        self.assertEqual(fresh.status()["members"][0]["corrections"], 1)
        self.assertEqual(
            fresh.command(dict(op="export"))["labels"][0]["reason"], label["reason"]
        )
        self.assertGreater(
            score(lab.x, load_model(lab.latest))[0],
            score(lab.x, load_model(lab.latest))[lab.best],
        )

    def test_api_train_and_probe(self):
        client = create_app(self.root).test_client()

        def post(url, **data):
            return client.post(url, json=data, headers={"X-Lab": "1"})

        self.assertEqual(client.post("/push", json={"op": "state"}).status_code, 403)
        self.assertEqual(post("/push", op="train", mode="human").status_code, 400)
        self.assertEqual(post("/push", op="case", case=1, mu=-1).status_code, 400)
        config = dict(items=8, layout_seed=4, push_policy="local")
        self.assertEqual(post("/probe", op="start", config=config).status_code, 400)
        d = post("/push", op="train", mode="simulation").get_json()
        self.assertEqual(d["published"]["test"], d["local"]["test"])
        post("/probe", op="drag", index=10, xy=[0, -0.205], release=True)
        response = post("/probe", op="start", config=config)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["clearing"])
        post("/probe", op="stop")
        post("/probe", op="reveal")
        log = post("/probe", op="export").get_json()["runs"][0]
        self.assertEqual(log["pushes"][0]["policy"], "local")
        self.assertEqual(len(log["push_sha256"]), 64)
