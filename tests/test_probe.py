import socket
import unittest
from tempfile import TemporaryDirectory

from app import create_app, desktop_port
from shifang.contact.inference import Belief, Explorer
from shifang.probe.experiment import Experiment, validate


class LauncherTests(unittest.TestCase):
    def test_busy_port_is_not_reused_by_desktop_launcher(self):
        with socket.socket() as existing:
            existing.bind(("127.0.0.1", 0))
            existing.listen()
            port = existing.getsockname()[1]
            self.assertEqual(desktop_port(port), 0)
        self.assertEqual(desktop_port(port), port)


class ReasoningTests(unittest.TestCase):
    def test_non_lift_does_not_mean_empty(self):
        b = [Belief() for _ in range(3)]
        p = Explorer(b, "threshold", 200)
        valid, _ = p.update(0, 0, 0.88, 0.1, 0.02, 0.035)
        self.assertFalse(valid)
        self.assertIsNone(b[0].mean)
        self.assertEqual(p.decide({0: 0.1, 1: 0.2})[:3], ("probe", 0, 1))

    def test_memory_is_only_a_prior(self):
        b = [Belief(400, 4), Belief(), Belief()]
        p = Explorer(b, "threshold", 200)
        self.assertEqual(p.decide({0: 0.1, 1: 0.4})[0], "probe")
        p.update(0, 1, 0.8829, 20, 0.001, 0.01)
        self.assertEqual(b[0].mean, 0)
        self.assertEqual(b[0].change, -400)

    def test_refuse_ambiguous_max(self):
        b = [Belief(m, 5, fresh=True) for m in [140, 141, 90]]
        self.assertEqual(Explorer(b, "max", 200).decide({})[0], "stop")

    def test_validation(self):
        for invalid in [
            dict(noise=-1),
            dict(loads=[0, 1]),
            dict(friction=[0, 1, 1]),
            dict(target=0),
            dict(shape="other"),
            dict(budget=100),
        ]:
            with self.assertRaises(ValueError):
                validate(invalid)


class BlindTests(unittest.TestCase):
    def test_answer_key_and_export(self):
        with TemporaryDirectory(dir=".") as tmp:
            client = create_app(tmp).test_client()

            def post(op, **kw):
                return client.post(
                    "/probe", json=dict(op=op, **kw), headers={"X-Lab": "1"}
                )

            self.assertEqual(client.post("/probe", json={}).status_code, 403)
            state = post("start", random=True).json
            self.assertIsNone(state["reveal"])
            self.assertNotIn("loads", state["config"])
            self.assertNotIn("friction", state["config"])
            for op in ["start", "export", "reveal"]:
                self.assertEqual(post(op).status_code, 400)
            self.assertEqual(post("stop").json["status"], "finished")
            self.assertEqual(post("export").status_code, 400)
            self.assertIn("loads", post("reveal").json["reveal"])
            self.assertEqual(len(post("export").json["runs"]), 1)

    def test_probe_retest_and_memory_change(self):
        e = Experiment()
        for idx, loads in enumerate([[0, 140, 360], [0, 140, 360], [360, 140, 0]]):
            e.command("start", dict(config=dict(loads=loads)))
            e.tick(5000)
            self.assertEqual(e.status, "finished")
            self.assertTrue(e.runs[-1]["evaluation"]["success"])
            if idx == 0:
                self.assertTrue(any(not row["accepted"] for row in e.samples))
                self.assertAlmostEqual(e.memory[2].mean, 360, delta=8)
            elif idx == 1:
                self.assertEqual(e.count, 1)
            else:
                self.assertEqual(e.samples[0]["i"], 2)
                self.assertLess(e.memory[2].change, -330)
                self.assertEqual(e.result["selected"], 0)
        self.assertIsNone(e.runs[0]["posterior"][2]["change"])

    def test_budget_pause_and_extension(self):
        e = Experiment()
        e.command("start", dict(config=dict(budget=1)))
        e.command("pause", {})
        frame = e.rig.frame()
        e.tick(20)
        self.assertEqual(e.rig.frame(), frame)
        e.command("pause", {})
        e.tick(1000)
        self.assertEqual(e.status, "budget")
        e.command("extend", {})
        e.tick(1000)
        self.assertEqual(e.count, 2)
        self.assertEqual(e.status, "budget")

    def test_box_and_no_target(self):
        e = Experiment()
        e.command("start", dict(config=dict(shape="box", objective="max")))
        e.tick(5000)
        self.assertTrue(e.runs[-1]["evaluation"]["success"])
        e.command("start", dict(config=dict(loads=[10, 30, 0])))
        self.assertTrue(all(b.mean is None for b in e.memory))
        e.tick(5000)
        self.assertEqual(e.result["outcome"], "abstain")
        self.assertIsNone(e.rig.delivered_id())
