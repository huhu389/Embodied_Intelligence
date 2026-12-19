"""Validate task requests before allocating a simulation world."""

import numpy as np

from shifang.physics.clutter import PROPS

ITEMS = {prop[0]: i for i, prop in enumerate(PROPS, 3)}


def configuration(args):
    if args.get("only_clear"):
        return None
    if "item" in args:
        name = args["item"]
        if not isinstance(name, str) or name not in ITEMS:
            raise ValueError("桌面上没有这个物品")
        return dict(
            shape="cup",
            objective="fetch",
            item=name,
            index=ITEMS[name],
            loads=[40, 360, 140],
            friction=[1.25, 1.15, 1.1],
        )
    c = dict(
        shape=args.get("shape", "cup"),
        objective=args.get("objective", "max"),
        target=args.get("target", 200),
        loads=args.get("loads", [40, 360, 140]),
        friction=args.get("friction", [1.25, 1.15, 1.1]),
    )
    if (
        c["shape"] not in ("cup", "box")
        or c["objective"] not in ("max", "threshold")
        or type(c["target"]) is not int
        or not 10 <= c["target"] <= 470
    ):
        raise ValueError("请检查任务目标与容器类型")
    for key, lo, hi in [("loads", 0, 480), ("friction", 0.5, 1.5)]:
        v = c[key]
        if (
            not isinstance(v, list)
            or len(v) != 3
            or not all(type(x) in (int, float) and lo <= x <= hi for x in v)
        ):
            raise ValueError("请检查三个样本的净载荷和摩擦系数")
    if args.get("random"):
        rng = np.random.default_rng()
        c["loads"] = rng.permutation([40, 140, 360]).tolist()
        c["friction"] = rng.uniform(0.85, 1.4, 3).round(3).tolist()
    return c
