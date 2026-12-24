"""Learned per-family motion profiles, all with the same per-step actuator limits."""

from functools import lru_cache
from math import ceil, hypot
import json
from shifang.paths import MODELS

# Fraction of ramp time at each end, and closure beyond nominal surface (m).
PROFILES = (
    (0.0, 0.008),
    (0.22, 0.008),
    (0.1, 0.008),
    (0.1, 0.012),
    (0.1, 0.016),
    (0.22, 0.014),
)
PROFILE_PATH = MODELS / "gear-motion.json"


@lru_cache(maxsize=1)
def learned():
    return json.loads(PROFILE_PATH.read_text(encoding="utf8"))


def profile_for(mode, family):
    if isinstance(mode, int):
        return mode
    if mode in ("learned", "rule_fast", "rule_route") and PROFILE_PATH.exists():
        return (
            learned()["selected"][family]
            if mode == "learned"
            else learned()["best_fixed"]
        )
    return 0


def trapezoid(phase, n, d, ramp):
    # Unit-area velocity with finite acceleration and a constant-speed segment.
    # No change to the joint servo, physics timestep, or Cartesian velocity caps.
    limit = max(
        hypot(*d[:2]) / 0.016, abs(d[2]) / 0.006, abs(d[3]) / 0.006, abs(d[4]) / 0.09
    )
    minimum = {"闭合夹爪": 12, "释放": 10}.get(phase, min(n, 9))
    count = max(minimum, ceil(limit / (1 - ramp)))
    for i in range(1, count + 1):
        t = i / count
        if t < ramp:
            yield t * t / (2 * ramp * (1 - ramp))
        elif t > 1 - ramp:
            yield 1 - (1 - t) ** 2 / (2 * ramp * (1 - ramp))
        else:
            yield (t - 0.5 * ramp) / (1 - ramp)
