import tempfile
import unittest

from app import create_app
from shifang.legacy.learning.lab import Lab
from shifang.legacy.learning.policy import threshold
from shifang.physics.sim import Arm, scene


class PhysicsTests(unittest.TestCase):
    def test_contact_pick_and_place(self):
        for seed in [4, 42, 70, 10001, 20001, 20014]:
            arm = Arm(*scene(seed))
            arm.execute(arm.block(), False)
            self.assertTrue(arm.lifted())
            arm.execute(arm.goal, True)
            self.assertTrue(arm.success())

    def test_missed_grasp_does_not_attach(self):
        arm = Arm(*scene(42))
        arm.execute([0.1, 0], False)
        self.assertFalse(arm.lifted())

    def test_threshold(self):
        self.assertEqual(threshold("D", 10, []), 10)
        self.assertEqual(threshold("C", 10, [{"success": False}]), 10)
        self.assertEqual(threshold("D", 10, [{"success": True}]), 14)
        self.assertEqual(
            threshold("D", 10, [{"success": True}] + 8 * [{"success": False}]), 6
        )


class LabTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.root = temp.name
        self.lab = Lab(self.root)

    def run_motion(self):
        for _ in range(150):
            if self.lab.status not in ("approach", "contact"):
                return
            self.lab.command("tick", {})
        self.fail("motion did not terminate")

    def confirm(self):
        self.lab.command("confirm", {"point": self.lab.obs})
        self.run_motion()

    def test_demo_training_persistence(self):
        lab = self.lab
        lab.start("demo", 12)
        self.confirm()
        self.confirm()
        self.assertEqual(lab.status, "won")
        self.assertEqual(len(lab.samples("A")), 2)
        lab.train("A")
        restored = Lab(self.root)
        restored.start("A", 12)
        self.lab = restored
        self.run_motion()
        self.assertEqual(restored.status, "won")
        self.assertEqual(restored.episodes[-1]["takes"], 0)
        self.assertEqual(len(restored.samples("A")), 2)

    def test_manual_takeover_during_motion(self):
        self.lab = lab = Lab(self.root, True)
        lab.start("B", 12)
        lab.tick()
        lab.command("take", {})
        lab.command("confirm", {"point": lab.obs})
        for _ in range(100):
            if lab.phase == 1:
                break
            lab.tick()
        self.assertEqual(lab.phase, 1)
        lab.command("take", {})
        self.confirm()
        self.assertEqual(lab.takes, 2)
        self.assertEqual(lab.status, "won")
        self.assertEqual(len(lab.samples("B")), 10)
        self.assertEqual(len(lab.samples("D")), 8)
        self.assertEqual(Lab(self.root).training, [])

    def test_ask_retrain_and_decline(self):
        self.lab = lab = Lab(self.root, True)
        lab.start("D", 1)
        for _ in range(2):
            self.assertEqual(lab.status, "ask")
            lab.command("take", {})
            self.confirm()
        self.assertEqual(lab.status, "won")
        self.assertEqual(
            [e["would_fail"] for e in lab.events if e["kind"] == "plan"], [False, False]
        )
        lab.train("D")
        self.assertEqual(lab.model("D")[1], 2)
        self.assertEqual(lab.model("A")[1], 1)
        lab.reset(67)
        lab.start("C", 1)
        self.assertEqual(lab.status, "ask")
        lab.command("skip", {})
        self.assertEqual(lab.takes, 0)
        self.assertEqual(lab.status, "approach")

    def test_failure_is_not_a_label(self):
        self.lab.start("demo", 12)
        self.lab.command("confirm", {"point": [0.2, 0.1]})
        self.run_motion()
        self.assertEqual(self.lab.status, "lost")
        self.assertEqual(self.lab.samples("A"), [])

    def test_http(self):
        api = create_app(self.root).test_client()
        self.assertEqual(api.post("/api", json={"op": "switch"}).status_code, 403)

        def send(**data):
            return api.post("/api", json=data, headers={"X-Lab": "1"})

        self.assertEqual(send(op="train", mode="A").status_code, 400)
        self.assertEqual(send(op="reset", seed=20001).status_code, 400)
        self.assertEqual(send(op="switch").json["count"], 8)
        self.assertEqual(send(op="switch").json["count"], 0)
        self.assertEqual(send(op="tick").status_code, 400)
        self.assertEqual(send(op="replay", id="../app.py").status_code, 400)


if __name__ == "__main__":
    unittest.main()
