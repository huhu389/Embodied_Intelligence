import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from shifang.duty.equipment import Equipment, READY, DESK, RETURNED, OUT, STATIONS
from shifang.duty.scanner import tag, encode, decode
from shifang.web import create_app
from shifang.duty.gear_world import GearWorld
from shifang.duty.rotary import BASES
from shifang.duty.scanner import scan

PERSON = dict(officer="许航", badge="T007", unit="演练组")


class EquipmentTests(TestCase):
    def setUp(self):
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.lab = Equipment(self.root)

    def send(self, op, **kw):
        return self.lab.command(dict(op=op, **kw))

    def finish(self):
        for _ in range(1500):
            if not self.lab.job:
                return self.lab.snapshot()
            self.lab.tick()
        self.fail("未停止")

    def test_shared_clock_and_pause(self):
        self.send("issue", counts={"A": 1, "D": 1}, **PERSON)
        for _ in range(55):
            self.lab.tick()
            if len(self.lab.lanes) == 2:
                break
        self.assertEqual(len(self.lab.lanes), 2)
        w = self.lab.world
        t = w.d.time
        prev = w.d.qpos[:12].copy()
        self.send("pause")
        self.lab.tick()
        self.assertEqual(t, w.d.time)
        with self.assertRaises(ValueError):
            self.send("strategy", strategy="rule")
        self.send("pause")
        next(self.lab.job)
        self.assertAlmostEqual(w.d.time - t, 0.04, places=6)
        for side in (0, 6):
            self.assertGreater(
                np.linalg.norm(w.d.qpos[side : side + 6] - prev[side : side + 6]), 1e-6
            )
        result = self.finish()
        self.assertFalse(result["failed"], result["message"])
        self.assertGreater(result["timing"]["parallel"], 1.0)
        self.assertGreater(result["timing"]["min_distance"], 145.0)
        self.assertEqual(sum(a["badge"] == "T007" for a in result["assets"]), 2)

    def test_baseline_switch(self):
        self.assertEqual(self.send("strategy", strategy="rule")["strategy"], "rule")
        self.assertFalse(self.lab.parallel)
        self.assertEqual(self.lab.policy, "rule")
        self.send("strategy", strategy="rule_fast")
        self.assertTrue(self.lab.parallel)
        self.assertEqual(self.lab.world.motion, "rule_fast")
        with self.assertRaises(ValueError):
            self.send("strategy", strategy="other")

    def test_barcode(self):
        self.assertEqual(tag("9638507"), "96385074")
        signal = np.repeat([0 if v == "1" else 255 for v in encode("96385074")], 5)
        self.assertEqual(decode(signal), "96385074")
        self.assertEqual(decode(signal[::-1]), "96385074")
        signal[80:190] = 255
        self.assertIsNone(decode(signal))
        with self.assertRaises(ValueError):
            encode("96385073")

    def test_closed_loop(self):
        self.send("receive")
        self.assertFalse(self.finish()["failed"])
        self.assertEqual(
            sum(a["status"] == READY for a in self.lab.assets.values()), 15
        )
        for code in self.lab.codes:
            r = self.lab.assets[code]
            self.assertTrue(
                self.lab.world.within(
                    self.lab.codes.index(code), r["family"], r["cell"]
                )
            )
        push = self.lab.pushes[0]
        self.assertGreater(push["count"], 1)
        self.assertLess(push["before"], 10)
        self.assertGreater(push["after"], 22)
        with self.assertRaises(ValueError):
            self.send("receive")
        self.send("issue", counts={"A": 2, "B": 1, "C": 1, "D": 1}, **PERSON)
        self.assertFalse(self.finish()["failed"])
        codes = [k for k, r in self.lab.assets.items() if r["badge"] == PERSON["badge"]]
        self.assertEqual(len(codes), 5)
        self.assertTrue(all(self.lab.assets[c]["status"] == OUT for c in codes))
        self.lab = Equipment(self.root)
        with self.assertRaises(ValueError):
            self.send("drop", codes=[codes[0], codes[0]])
        self.send("drop", codes=codes[:1], seed=3)
        self.send("receive")
        self.assertFalse(self.finish()["failed"])
        self.assertEqual(self.lab.assets[codes[0]]["status"], READY)
        self.assertEqual(self.lab.assets[codes[1]]["status"], OUT)
        self.assertEqual(
            sum(
                r["badge"] == "T007" and r["returned"] is not None
                for r in self.send("export")["loans"]
            ),
            1,
        )

    def test_unreadable(self):
        code = next(k for k, r in self.lab.assets.items() if r["status"] == DESK)
        obj = self.lab.world.items[self.lab.codes.index(code)]
        bars = obj["bars"]
        obj["bars"] = "0" * 67
        self.send("receive")
        result = self.finish()
        self.assertFalse(result["failed"], result["message"])
        self.assertGreaterEqual(result["recovery"]["rescans"], 4)
        self.assertEqual(self.lab.assets[code]["status"], DESK)
        self.assertIsNotNone(self.lab.assets[code]["badge"])
        self.assertEqual(
            sum(a["status"] == READY for a in self.lab.assets.values()), 14
        )
        obj["bars"] = bars
        self.send("receive")
        self.assertFalse(self.finish()["failed"])
        self.assertEqual(self.lab.assets[code]["status"], READY)

    def test_real_cover_and_disturbance(self):
        from shifang.duty.obstacles import above

        start = self.send("challenge", seed=23)
        self.assertEqual(len(start["covers"]), 2)
        self.assertIsNotNone(above(self.lab.world, 0))
        self.send("receive")
        self.send("nudge", code=self.lab.codes[1], x=-72, y=-22)
        result = self.finish()
        self.assertFalse(result["failed"], result["message"])
        self.assertEqual(result["recovery"]["cleared"], 2)
        self.assertEqual(result["recovery"]["impulses"], 3)
        self.assertEqual(sum(a["status"] == READY for a in result["assets"]), 15)
        self.assertTrue(all(not a["covered"] for a in result["assets"]))

    def test_all_labels_covered(self):
        codes = [c for c, r in self.lab.assets.items() if r["status"] == DESK]
        for c in codes:
            self.send("cover", code=c)
        result = self.send("receive")
        self.assertEqual(len(result["covers"]), 5)
        result = self.finish()
        self.assertFalse(result["failed"], result["message"])
        self.assertTrue(all(self.lab.assets[c]["status"] == READY for c in codes))
        self.assertEqual(result["recovery"]["cleared"], 5)

    def test_fused_failure_checkpoints_only_scanned_items(self):
        with patch.object(
            self.lab.world, "transfer", side_effect=ValueError("模拟转运中止")
        ):
            self.send("receive")
            self.assertTrue(self.finish()["failed"])
        restored = Equipment(self.root)
        pending = [
            r for r in restored.assets.values() if r["status"] in (DESK, RETURNED)
        ]
        self.assertEqual(len(pending), 5)
        self.assertTrue(any(r["status"] == RETURNED for r in pending))
        self.assertTrue(all(bool(r["badge"]) == (r["status"] == DESK) for r in pending))

    def test_stock_and_failed_transfer(self):
        before = self.send("export")
        with self.assertRaises(ValueError):
            self.send("issue", counts={"B": 1, "A": 3}, **PERSON)
        self.assertEqual(before, self.send("export"))
        with self.assertRaises(ValueError):
            self.send("issue", counts={"B": True}, **PERSON)
        with patch.object(self.lab.world, "transfer", side_effect=ValueError("掉落")):
            self.send("issue", counts={"B": 1}, **PERSON)
            self.assertTrue(self.finish()["failed"])
        self.send("recover")
        self.assertEqual(before["loans"], self.send("export")["loans"])
        # This test checks the scan-all-then-store checkpoint.
        self.send("strategy", strategy="rule_route")
        with patch.object(self.lab.world, "transfer", side_effect=ValueError("滑脱")):
            self.send("receive")
            self.assertTrue(self.finish()["failed"])
        self.lab = Equipment(self.root)
        self.assertEqual(
            sum(a["status"] == RETURNED for a in self.lab.assets.values()), 5
        )
        with self.assertRaises(ValueError):
            self.send("issue", counts={"A": 3}, **PERSON)

    def test_all_azimuths(self):
        key = next(o for o in self.lab.world.items if o["family"] == "C")
        for arm, (u, v) in enumerate(BASES):
            for deg in range(0, 360, 45):
                with self.subTest(arm=arm, degrees=deg):
                    x, y = np.array([u, v]) * 1000 + 282 * np.array(
                        [np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))]
                    )
                    w = GearWorld(
                        [dict(key, pose=None, x=x, y=y, yaw=deg // 2)], STATIONS
                    )
                    reader = scan(w, 0)
                    while True:
                        try:
                            next(reader)
                            if w.arm is not None:
                                self.assertEqual(w.arm, arm)
                        except StopIteration as result:
                            self.assertEqual(result.value, key["name"])
                            break
                    prev = w.d.ctrl[arm * 6]
                    for _ in w.carry(0, (round(u * 1000), -255, 0), arm):
                        self.assertLess(abs(w.d.ctrl[arm * 6] - prev), 0.25)
                        prev = w.d.ctrl[arm * 6]
                    self.assertAlmostEqual(w.objects[0, 1], -0.255, delta=0.008)

    def test_continuous_orbit(self):
        key = next(o for o in self.lab.world.items if o["family"] == "C")
        w = GearWorld([key], STATIONS)
        for arm, (u, v) in enumerate(BASES):
            w.arm = arm
            angles = []
            for theta in np.linspace(0, 2 * np.pi, 37):
                for _ in w.move(
                    "全周测试",
                    6,
                    x=u + 0.282 * np.cos(theta),
                    y=v + 0.282 * np.sin(theta),
                ):
                    pass
                angles.append(w.d.qpos[6 * arm])
            self.assertLess(np.max(np.abs(np.diff(angles))), 0.20)
            self.assertAlmostEqual(angles[-1] - angles[0], 2 * np.pi, delta=0.02)
            for _ in w.move("退回", 12, x=w.park[arm, 0], y=w.park[arm, 1]):
                pass

    def test_tray_access(self):
        world = self.lab.world
        with self.assertRaisesRegex(ValueError, "上层隔板"):
            world.check_access("A2")
        for opened in [True, False]:
            for _ in world.shelf("A2", opened):
                pass
            if opened:
                self.assertGreater(abs(world.trays["A2"]) - 127, 40)
        self.lab.verify_racks()

    def test_tilted_key_near_raised_shelves(self):
        key = next(o for o in self.lab.world.items if o["family"] == "C")
        for y in (-69, 72):
            world = GearWorld([dict(key, x=207, y=y, yaw=-67)], STATIONS)
            for _ in world.shelf("C", True):
                pass
            for _ in world.transfer(0, "C", slot=-1):
                for contact in world.d.contact:
                    names = [
                        world.model.geom(k).name for k in (contact.geom1, contact.geom2)
                    ]
                    if any("finger" in n for n in names):
                        self.assertFalse(
                            any(n.startswith(("lower", "upper")) for n in names)
                        )
            self.assertAlmostEqual(world.objects[0, 1], 0.435, delta=0.005)

    def test_touching_cuffs(self):
        for code, x in zip(self.lab.codes[:2], (0, 48)):
            self.send("move", code=code, x=x, y=-7, z=0, yaw=0)
        self.send("receive")
        result = self.finish()
        self.assertFalse(result["failed"], result["message"])
        push = result["pushes"][0]
        self.assertLess(push["before"], 1)
        self.assertGreater(push["after"], 22)
        self.assertEqual(sum(a["status"] == READY for a in result["assets"]), 15)

    def test_unstack(self):
        lower, upper = self.lab.codes[:2]
        self.send("move", code=lower, x=-221, y=-160, z=32, yaw=13)
        self.send("move", code=upper, x=-221, y=-160, z=22, yaw=13)
        self.lab = Equipment(self.root)
        self.assertGreater(self.lab.world.objects[1, 2], 0.028)
        self.send("receive")
        result = self.finish()
        self.assertFalse(result["failed"], result["message"])
        order = [
            e["code"] for e in reversed(result["events"]) if e["action"] == "已归还"
        ]
        self.assertEqual(order[0], upper)
        self.assertIn(lower, order)
        self.assertEqual(self.lab.assets[lower]["status"], READY)

    def test_web(self):
        client = create_app(self.root).test_client()
        with client.get("/equipment") as r:
            self.assertEqual(r.status_code, 200)
        self.assertEqual(
            client.post("/equipment", json={"op": "state"}).status_code, 403
        )
        self.assertEqual(
            len(
                client.post(
                    "/equipment", headers={"X-Lab": "1"}, json={"op": "state"}
                ).json["assets"]
            ),
            16,
        )
