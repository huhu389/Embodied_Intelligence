"""Estimate free-space travel time from measured controller rollouts."""

from functools import lru_cache
from math import dist
import json
import numpy as np
from shifang.paths import MODELS
from .rotary import BASES, around

FILE = MODELS / "gear-travel.json"


def vector(arm, p, q):
    a, b = p[:2], q[:2]
    path = [a, *around(a, b, BASES[arm]), b]
    lengths = [dist(i, j) for i, j in zip(path, path[1:])]
    turn = abs(p[2] - q[2])
    return [
        1.0,
        sum(lengths[:-1]),
        len(path) - 2,
        lengths[-1],
        turn,
        max(lengths[-1], 0.18 * turn),
        max(0.0, 0.1 - lengths[-1]),
    ]


@lru_cache(maxsize=1)
def coefficients():
    return np.array(json.loads(FILE.read_text(encoding="utf8"))["weights"])


def estimate(arm, p, q):
    return float(np.dot(coefficients(), vector(arm, p, q)))


def schedule(w, groups):
    """Beam search over compatible scans. Do not consult destination or barcode."""
    from itertools import permutations
    from math import atan2, ceil, pi
    from .scanner import label_center

    ids = [i for g in groups for i in g]
    if len(groups) < 2 or not FILE.exists():
        return groups
    point = {}
    arm = {}
    reading = {}
    for i in ids:
        q = w.objects[i]
        x, y = label_center(w, i)
        arm[i] = int(x > 0)
        point[i] = (x, y, (2 * atan2(q[6], q[3]) + pi / 2) % pi - pi / 2)
        down = w.ceiling - q[2] - w.items[i]["h"] / 2000 - 0.046
        reading[i] = 0.04 * (10 + 2 * max(8, ceil(down / 0.0038)))

    @lru_cache(None)
    def travel(i, j):
        a = arm[i if i is not None else j]
        park = (*w.park[a, :2], 0.0)
        return estimate(a, point.get(i, park), point.get(j, park))

    def cost(order):
        total = 0.0
        for k, group in enumerate(order):
            previous = order[k - 1] if k else ()
            following = order[k + 1] if k + 1 < len(order) else ()

            def match(other):
                return [arm[i] for i in group] == [arm[i] for i in other]

            previous = previous if match(previous) else [None] * len(group)
            reset = bool(following) and not match(following)
            total += max(
                travel(j, i) + reading[i] + (travel(i, None) if reset else 0.0)
                for i, j in zip(group, previous)
            )
        return total

    # Retain the original collision-safe pairings, and try alternative
    # same-side assignments within the two-arm waves.
    seeds = [groups]
    paired = [g for g in groups if len(g) == 2]
    if len(paired) > 1:
        singles = [g for g in groups if len(g) == 1]
        seeds.append([[a[0], b[1]] for a, b in zip(paired, reversed(paired))] + singles)
    best = groups
    for seq in seeds:
        if len(seq) <= 5:
            order = min(permutations(seq), key=cost)
        else:
            paths = [[]]
            for _ in seq:
                paths = sorted(
                    (p + [g] for p in paths for g in seq if g not in p), key=cost
                )[:12]
            order = paths[0]
        if cost(order) < cost(best):
            best = list(order)
    return best


def exchange_cost(w, i, dst, p):
    a = int(w.objects[i, 0] > 0)
    x, y = w.objects[i, :2]
    mid = (0, p[1] / 1000, 0.0)
    end = (dst[0] / 1000, dst[1] / 1000, 0.0)
    return estimate(a, (x, y, 0.0), mid) + estimate(1 - a, mid, end)


def fuse(w, group, next_reads, queue):
    """Compare immediate delivery to a later visit using fitted wrist travel time."""
    if not FILE.exists():
        return False
    # Keep remaining opportunities for pairing when only one wrist just read.
    if len(group) == 1 and any(
        w.objects[j, 0] * w.objects[group[0], 0] < 0 for j in queue
    ):
        return False
    if not next_reads:
        return True
    from .scanner import label_center

    saved = 0
    detour = 0
    for i in group:
        arm = int(w.objects[i, 0] > 0)
        p = (*w.pose[arm, :2], w.yaw[arm])
        park = (*w.park[arm, :2], 0.0)
        saved = max(
            saved, estimate(arm, park, p) + 2 * (w.ceiling - w.pose[arm, 2]) / 0.15
        )
        for j in next_reads[0]:
            x, y = label_center(w, j)
            if int(x > 0) == arm:
                dest = (x, y, 0.0)
                detour = max(detour, estimate(arm, park, dest) - estimate(arm, p, dest))
    return saved > detour
