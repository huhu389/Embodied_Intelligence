"""Sensor-only controller. Masses in g, vertical forces in N, lift in mm."""

from dataclasses import dataclass, asdict
from math import erf, sqrt, log2, hypot

LETTERS = "ABC"


@dataclass
class Belief:
    mean: float | None = None
    sd: float | None = None
    grip: int = 0
    fresh: bool = False
    change: float | None = None
    failures: int = 0
    age: int = 0

    def probability(self, target):
        if self.mean is None:
            return 0.5
        return (1 + erf((self.mean - target) / (self.sd * sqrt(2)))) / 2

    def decay(self):
        if self.mean is not None:
            self.age += 1
            self.sd = hypot(self.sd, 40.0)
        self.fresh = False
        self.change = None
        self.failures = 0


class Explorer:
    def __init__(self, beliefs, objective, target, strategy="active"):
        self.memory = beliefs
        self.objective = objective
        self.target = target
        self.strategy = strategy
        self.retry = None
        self.scores = {}

    def snapshot(self):
        return [asdict(b) for b in self.memory]

    def decide(self, distances):
        """Return (action, station, grip, reason). Distances come from depth sensing."""
        ok = [i for i, b in enumerate(self.memory) if b.fresh]
        if self.objective == "threshold":
            good = [i for i in ok if self.memory[i].probability(self.target) >= 0.975]
            if good:
                i = max(good, key=lambda j: self.memory[j].mean)
                return "deliver", i, 1, "本轮测量达到目标，停止搜索并递送。"
        self.scores = {}
        if self.retry is not None and self.retry in distances:
            return "probe", self.retry, 1, "先前测量无效，增大夹持力复测。"
        self.retry = None
        for i, b in enumerate(self.memory):
            if i not in distances or b.fresh or b.failures >= 2:
                continue
            p = b.probability(self.target)
            h = -sum(v * log2(v) for v in (p, 1 - p) if v > 0)
            # Heuristic utility, not an exact POMDP solution.
            benefit = (
                0.24 * h + 0.76 * p
                if self.objective == "threshold"
                else (1.0 if b.mean is None else 0.5 + b.mean / 960)
            )
            self.scores[i] = round(benefit / (1 + distances[i]), 5)
        if self.scores:
            i = (
                max(self.scores, key=self.scores.get)
                if self.strategy == "active"
                else min(self.scores)
            )
            b = self.memory[i]
            reason = (
                "根据历史估计优先复核"
                if b.mean is not None
                else "综合未知程度与移动距离，选择"
            )
            if self.strategy != "active":
                reason = "按固定顺序选择"
            return "probe", i, b.grip, f"{reason} {LETTERS[i]}。"
        if self.objective == "max" and len(ok) == 3:
            ordered = sorted(ok, key=lambda j: self.memory[j].mean, reverse=True)
            a, b = [self.memory[j] for j in ordered[:2]]
            if a.mean - b.mean < 1.96 * hypot(a.sd, b.sd):
                return "stop", None, 0, "前两件的估计差异不足，无法可靠区分。"
            return "deliver", ordered[0], 1, "三个位置均已验证，递送净载荷最大的样本。"
        return (
            "stop",
            None,
            0,
            ("三个样本均未确认达到目标。" if len(ok) == 3 else "证据不足，停止递送。"),
        )

    def update(self, i, grip, force, lift, variation, error):
        b = self.memory[i]
        self.retry = None
        valid = lift >= 10 and variation < max(0.18, 3 * error) and force > 0.35
        if not valid and self.strategy != "force_only":
            b.failures += 1
            b.grip = 1
            if not grip:
                self.retry = i
            else:
                b.failures = 2
            return False, "离桌高度不足" if lift < 10 else "负载信号异常"
        measurement = force * 1000 / 9.81 - 90
        sd = max(3.0, error * 1000 / 9.81 * sqrt(2 / 6))
        return self.fuse(i, grip, measurement, sd)

    def fuse(self, i, grip, measurement, sd):
        b = self.memory[i]
        prior = b.mean
        if prior is not None:
            if abs(measurement - prior) > 3 * hypot(sd, b.sd):
                b.change = round(max(0.0, measurement) - prior, 1)
            else:
                gain = b.sd**2 / (b.sd**2 + sd**2)
                measurement = prior + gain * (measurement - prior)
                sd *= sqrt(gain)
        b.mean = round(max(0.0, measurement), 1)
        b.sd = round(sd, 2)
        b.fresh = True
        b.grip = grip
        b.age = 0
        return (
            True,
            "新观测与记忆冲突，已重置估计" if b.change is not None else "完成质量估计",
        )
