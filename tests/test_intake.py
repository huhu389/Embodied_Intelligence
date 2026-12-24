import json
import tempfile
import time
from unittest import TestCase
from unittest.mock import patch

from shifang.duty.intake import Intake
from shifang.paths import STATIC
from shifang.web import create_app

HEADER = dict(case="XZ-01", cause="测试", source="移交岗", receiver="乙", sender="甲")


class IntakeTests(TestCase):
    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.lab = Intake(self.root)
        self.template = json.loads(
            (STATIC / "duty" / "manifest.json").read_text(encoding="utf-8-sig")
        )

    def send(self, op, **kw):
        return self.lab.command(dict(op=op, **kw))

    def run_until_stop(self):
        for _ in range(800):
            self.lab.tick()
            if not self.lab.job:
                return self.lab.snapshot()
        self.fail("超出仿真时限")

    def test_web_and_guard(self):
        client = create_app(self.root).test_client()
        with client.get("/intake") as response:
            self.assertEqual(response.status_code, 200)
        self.assertEqual(client.post("/intake", json={"op": "state"}).status_code, 403)
        s = client.post("/intake", headers={"X-Lab": "1"}, json={"op": "state"}).json
        self.assertNotIn("mass", s["items"][0])
        self.assertEqual(s["expected"], 3)
        for op in ("manual", "sign", "reset", "report"):
            with self.assertRaises(ValueError):
                self.send(op, batch="../foo")
        with self.assertRaises(ValueError):
            self.send("begin", **{**HEADER, "sender": "乙"})

    def test_scale_recheck_and_sign(self):
        self.send("begin", **HEADER)
        with self.assertRaises(ValueError):
            self.send("new", scenario="normal", seed=4)
        self.send("pause")
        self.assertEqual(self.send("state")["frame"], self.send("tick")["frame"])
        self.send("pause")
        s = self.run_until_stop()
        self.assertEqual(s["stage"], "review")
        self.assertEqual(s["received"], 2)
        row = s["rows"][s["focus"]]
        self.assertAlmostEqual(row["weight"], 118, delta=1)
        for choice in ["L", "exclude"]:
            with self.assertRaises(ValueError):
                self.send("decide", choice=choice, code=row["code"], note="测试")
        self.send("decide", choice="repeat", code=row["code"])
        self.assertEqual(self.run_until_stop()["stage"], "review")
        with self.assertRaises(ValueError):
            self.send("decide", choice="R", code=row["code"], note="")
        self.send("decide", choice="R", code=row["code"], note="超差，暂存核查")
        self.assertEqual(self.run_until_stop()["stage"], "sign")
        with self.assertRaises(ValueError):
            self.send("sign", operator="其他")
        self.send("sign", operator="乙")
        saved = Intake(self.root).command(dict(op="report", batch=s["batch"]))
        self.assertEqual(saved["stage"], "closed")
        self.assertEqual(saved["rows"][2]["location"], "异常暂存 01")
        self.assertEqual(sum(e["action"] == "称重复核" for e in saved["events"]), 4)

    def test_bad_seal_wrong_or_missing_before_movement(self):
        for scenario in ["seal", "wrong", "missing"]:
            self.send("new", seed=28, scenario=scenario)
            before = self.send("state")["frame"]
            s = self.send("begin", **HEADER)
            self.assertEqual(s["stage"], "review")
            self.assertEqual(s["frame"], before)
            self.assertFalse(s["running"])
            with self.assertRaises(ValueError):
                self.send("decide", choice="R", code=s["rows"][0]["code"], note="超差")
            self.send(
                "decide", choice="exclude", code=s["rows"][0]["code"], note="交原单位"
            )
            self.assertEqual(
                self.lab.rows[0]["status"], "缺件" if scenario == "missing" else "拒收"
            )
            self.send("abort", note="演练中止")

    def test_independent_manifest(self):
        self.send("new", seed=2, scenario="custom", data=self.template)
        self.send("begin", **HEADER)
        s = self.run_until_stop()
        self.assertEqual(s["focus"], 1)
        self.assertAlmostEqual(s["rows"][0]["weight"], 106, delta=1)
        self.send("decide", choice="D", code="DZ-032", note="退回核实")
        s = self.run_until_stop()
        self.assertEqual(s["rows"][1]["status"], "已退回")
        self.assertIn("破损", s["message"])
        self.send("decide", choice="exclude", code="DZ-033", note="封签破损")
        self.assertEqual(self.lab.stage, "sign")

    def test_undeclared_and_duplicates(self):
        data = self.template
        data["parcels"][0]["seal"] = "FH1001"
        with self.assertRaises(ValueError):
            self.send("new", seed=4, scenario="custom", data=data)
        data["parcels"][0]["seal"] = "OTHER"
        s = self.send("new", seed=4, scenario="custom", data=data)
        self.assertEqual(s["expected"], 3)
        self.assertEqual(len(s["rows"]), 4)
        self.assertIsNone(s["rows"][-1]["declared"])

    @patch("shifang.duty.language.infer")
    def test_order_never_skips_verification(self, infer):
        infer.return_value = (
            "test",
            dict(steps=[dict(item="E2", to="H")], question=""),
        )
        self.send("order", text="优先核验停车场录像")
        for _ in range(200):
            if not self.send("tick")["thinking"]:
                break
            time.sleep(0.005)
        self.assertEqual(self.lab.order, [1, 0, 2])
        self.assertEqual(self.lab.stage, "draft")
        self.assertEqual(self.send("begin", **HEADER)["focus"], 1)
