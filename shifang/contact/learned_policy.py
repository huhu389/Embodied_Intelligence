"""Learned contact policy; selection between stations is shared with Explorer."""

from functools import lru_cache

import numpy as np

from shifang.contact.inference import LETTERS, Explorer
from shifang.contact.model import ContactNet, decide_grip
from shifang.paths import DATASETS
from shifang.physics.probe_world import LEVELS


def mismatch(obs, grams):
    return np.abs(obs[..., -6:, 0].mean(axis=-1) - (grams + 90) * 0.00981)


@lru_cache(maxsize=8)
def force_gate(weights):
    # Same balanced reference set for every model; no test folds.
    net = ContactNet(weights)
    errors = []
    for name, split in [("contact", 1), ("slippery", 5)]:
        with np.load(DATASETS / (name + ".npz")) as f:
            idx = np.flatnonzero(f["meta"][:, 0] == split)[:128]
            trace = f["trace"][idx]
            actual = f["actual"][idx]
        valid = (actual[..., 0] >= 12) & (np.abs(actual[..., 1]) < 3)
        _, _, g = net.predict(trace, np.broadcast_to(np.arange(4), valid.shape))
        errors.extend(mismatch(trace, g)[valid])
    return float(np.quantile(errors, 0.995))


class LearnedExplorer(Explorer):
    def __init__(self, memory, objective, target, weights):
        super().__init__(memory, objective, target)
        self.net = ContactNet(weights)
        self.next_grip = None
        self.prediction = None
        self.force_limit = None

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
        if self.force_limit is not None:
            diff = float(mismatch(obs, grams))
            self.prediction.update(force_gap=diff, force_limit=self.force_limit)
            if diff > self.force_limit:
                b.failures = 2
                return False, f"估重与净力偏差 {diff:.2f} N，超出校准范围，拒收"
        # Empirical validation error scale; do not derive mass from F/g.
        return self.fuse(i, level, float(grams), float(self.net.params["residual_sd"]))
