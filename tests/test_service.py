import unittest
from math import dist

from benchmarks.assistant import check_sort
from shifang.legacy.assistant.intent import Dialogue
from shifang.legacy.assistant.lab import Assistant
from shifang.legacy.assistant.tabletop import SLOTS


class LanguageTests(unittest.TestCase):
    def test_needs(self):
        d = Dialogue()
        for text, expected in [
            ("我渴了", (0,)),
            ("我饿了", (2,)),
            ("想擦手", (4,)),
            ("给我本书", (5,)),
            ("我渴了，给我牛奶", (1,)),
            ("我饿了，不要面包", (3,)),
            ("不要水杯，改成牛奶", (1,)),
            ("我又饿又渴", (0, 2)),
            ("想喝水", (0,)),
            ("我不渴了，想吃饼干", (3,)),
        ]:
            self.assertEqual(d.parse(text).items, expected, text)

    def test_negation(self):
        d = Dialogue()
        for text in (
            "别拿水杯",
            "不要给我拿面包",
            "我不饿了",
            "我不想喝水",
            "不需要纸巾",
            "我不渴",
            "我想吃苹果",
            "给我咖啡",
        ):
            self.assertNotEqual(d.parse(text).kind, "serve", text)

    def test_followup(self):
        d = Dialogue()
        self.assertEqual(d.parse("拿点吃的").choices, ("面包", "饼干"))
        self.assertEqual(d.parse("第二个").items, (3,))
        self.assertEqual(d.parse("把它放回去").items, (3,))
        self.assertEqual(d.parse("以后我饿了就拿饼干").kind, "say")
        self.assertEqual(d.parse("我饿了").items, (3,))
        self.assertEqual(d.parse("请把牛奶放到右手边").side, 7)

    def test_all_sort_permutations(self):
        self.assertEqual(sum(check_sort().values()), 720)


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = Assistant()

    @classmethod
    def tearDownClass(cls):
        cls.a.camera.close()

    def setUp(self):
        self.a.reset(0)

    def complete(self):
        for _ in range(800):
            if not self.a.job:
                self.assertEqual(self.a.history[-1]["result"], "done")
                return
            self.a.tick()
        self.fail("Did not finish")

    def test_camera_and_disturbance(self):
        self.a.reset(3)
        for i, pt in self.a.points.items():
            self.assertLess(dist(SLOTS[self.a.slots[i]], pt[:2]), 0.003)
        self.a.ask("我渴了")
        self.a.tick()
        self.a.command("disturb", {})
        self.complete()
        self.assertEqual(self.a.slots[0], 6)
        self.assertEqual(self.a.history[-1]["replans"], 1)

    def test_both_slots_and_rearrange(self):
        self.a.ask("我又渴又饿")
        self.complete()
        self.assertEqual((self.a.slots[0], self.a.slots[2]), (6, 7))
        self.a.ask("我想看书")
        self.complete()
        self.assertEqual(self.a.slots[5], 6)
        self.a.ask("整理桌面")
        self.complete()
        self.assertEqual(self.a.slots, tuple(range(6)))

    def test_change_after_grasp(self):
        self.a.ask("我饿了")
        while self.a.stage == "approach":
            self.a.tick()
        self.a.ask("拿纸巾")
        self.complete()
        self.assertEqual(self.a.history[-2]["result"], "changed")
        self.assertEqual(self.a.slots[4], 7)

    def test_cancel(self):
        self.a.ask("我渴了")
        self.a.command("pause", {})
        q = self.a.table.frame()
        self.a.tick()
        self.assertEqual(self.a.table.frame(), q)
        self.a.ask("取消")
        self.assertIsNone(self.a.job)
