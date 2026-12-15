"""Learned contact policy; selection between stations is shared with Explorer."""

import numpy as np
from contact_model import ContactNet, decide_grip
from probe_world import LEVELS
from inference import Explorer, LETTERS


class LearnedExplorer(Explorer):
    def __init__(self, memory, objective, target, weights):
        super().__init__(memory, objective, target)
        self.net = ContactNet(weights)
        self.next_grip = None
        self.prediction = None

    def decide(self, distances):
        action, i, gap, why = super().decide(distances)
        if action == "probe":
            if self.retry == i:
                gap = self.next_grip
                why = f"网络选择 {LETTERS[i]} 位第 {LEVELS.index(gap) + 1} 档进行复测。"
            else:
                # The input protocol always begins with one standardized light grasp.
                gap = LEVELS[0]
        return action, i, gap, why

    def observe(self, i, level, trace):
        obs = np.asarray(trace, dtype=np.float32)[:, 1:]
        action = LEVELS.index(level)
        p, stable, grams = self.net.predict(obs, action)
        self.prediction = dict(
            stable=float(stable),
            mass=float(grams),
            actions=p.tolist() if not action else None,
        )
        self.retry = None
        b = self.memory[i]
        choice = int(decide_grip(p, stable))
        if action == 0 and choice:
            self.next_grip = LEVELS[choice]
            self.retry = i
            b.failures += 1
            return False, f"网络选择第 {LEVELS.index(self.next_grip) + 1} 档复测"
        if stable < 0.5:
            b.failures = 2
            return False, "网络判定夹持不稳，放弃该工位"
        # Empirical validation error scale; do not derive mass from F/g.
        return self.fuse(i, level, float(grams), float(self.net.params["residual_sd"]))
