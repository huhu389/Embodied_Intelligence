import tempfile
import time
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from shifang.duty.lab import DutyLab
from shifang.duty.scene import item, preset, surface, SCENES
from shifang.duty.world import DutyWorld
from shifang.web import create_app


class DutyTests(TestCase):
    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.lab = DutyLab(self.root)

    def send(self, op, **data):
        return self.lab.command(dict(op=op, **data))

    def finish(self):
        for _ in range(800):
            s = self.send("tick")
            if s["thinking"]:
                time.sleep(0.001)
            elif not s["running"]:
                return s
        self.fail("任务未结束")

    def test_http(self):
        client = create_app(self.root).test_client()
        with client.get("/duty") as response:
            self.assertEqual(response.status_code, 200)
        self.assertEqual(client.post("/duty", json=dict(op="state")).status_code, 403)
        self.assertEqual(
            client.post(
                "/duty", headers={"X-Lab": "1"}, json=dict(op="add", value={})
            ).status_code,
            400,
        )
        for scene in SCENES:
            self.send("preset", scene=scene)
            self.send("shuffle")
            self.assertEqual(len(self.lab.world.objects), len(preset(scene)))

    def test_editable_solid_and_restore(self):
        self.send("preset", scene="empty")
        obj = dict(
            preset("trace")[3], grid="2" + preset("trace")[3]["grid"][1:], name="匣"
        )
        s = self.send("add", value=obj)
        self.assertEqual(len(s["frame"]), 19)
        world = self.lab.world
        self.assertAlmostEqual(world.model.body("E1").mass[0], obj["mass"] / 1000)
        self.assertEqual(world.model.body("E1").geomnum[0], len(s["items"][0]["parts"]))
        self.send("move", i=0, x=-210, y=10)
        self.send("save")
        self.send("remove", i=0)
        self.assertEqual(self.send("restore")["items"][0]["x"], -210)
        self.send("manual", item="E1", to="H")
        result = self.finish()
        self.assertFalse(result["failed"])
        self.assertAlmostEqual(result["frame"][14], 0.112, delta=0.004)
        with self.assertRaises(ValueError):
            self.send("add", value=dict(obj, name="相邻", x=-61, y=208))
        for field in [
            dict(grid="3" + "0" * 47 + "3"),
            dict(mu=float("nan")),
            dict(h=123),
            dict(y=131),
        ]:
            with self.assertRaises(ValueError):
                self.send("edit", i=0, value={**obj, **field})

    def test_handoff(self):
        world = DutyWorld(preset("trace"))
        arms = {world.arm for _ in world.transfer(3, "L")}
        self.assertEqual(arms, {0, 1})
        self.assertEqual(surface(*(world.objects[3, :2] * 1000)), ("L", 45))
        self.assertAlmostEqual(world.objects[3, 2], 0.066, delta=0.004)

    def test_pause_capacity_and_invalid_step(self):
        for steps in [
            [dict(item="E1", to="Z")],
            [dict(item="E8", to="D")],
            [dict(item=f"E{i}", to="D") for i in [1, 2, 3]],
        ]:
            with self.assertRaises(ValueError):
                self.lab.start(steps)
        self.assertIsNone(self.lab.job)
        self.send("manual", item="E1", to="H")
        frame = self.send("tick")["frame"]
        self.send("pause")
        self.assertEqual(frame, self.send("tick")["frame"])
        self.send("pause")
        self.assertEqual(self.finish()["current"], 1)

    def test_low_friction_failure(self):
        self.send("preset", scene="empty")
        obj = item(dict(preset("trace")[0], mass=400, w=22, d=22, h=40, mu=0.35))
        self.send("add", value=obj)
        self.send("manual", item="E1", to="H")
        s = self.finish()
        self.assertTrue(s["failed"])
        self.assertEqual(s["current"], 0)
        self.assertLess(s["frame"][14], 0.05)
        self.assertFalse(self.send("reset")["failed"])

    @patch("shifang.duty.language.infer")
    def test_clarification(self, infer):
        self.send("preset", scene="lost")
        infer.side_effect = [
            ("test", dict(question="哪一件？", steps=[])),
            ("test", dict(question="", steps=[dict(item="E3", to="D")])),
        ]
        frame = self.send("ask", text="耳机盒拿过来")["frame"]
        np.testing.assert_equal(frame, self.finish()["frame"])
        self.send("ask", text="李女士的")
        s = self.finish()
        self.assertEqual(infer.call_args.args[-2], ["耳机盒拿过来", "哪一件？"])
        self.assertEqual(s["current"], 1)
        self.assertEqual(s["plan"][0]["i"], 2)
