"""Editable scene in millimetres. Collision and display share the same solids."""

import math
import random

COLORS = {
    "湖蓝": "#4bbadc",
    "琥珀": "#f4ad49",
    "青绿": "#56cbb1",
    "银白": "#dbe5ef",
    "朱红": "#ef7064",
    "靛紫": "#a394ef",
    "深灰": "#252d39",
}
SCENES = {
    "trace": (
        "物证流转",
        ["左封存台", "检验台", "右暂存台", "交接区"],
        [
            (
                "存储盘",
                "存有监控录像的电子物证",
                "湖蓝",
                "box",
                48,
                70,
                39,
                132,
                -226,
                15,
                -24,
            ),
            (
                "拭子筒",
                "生物检材，送检用",
                "银白",
                "cylinder",
                40,
                40,
                67,
                86,
                146,
                -57,
                0,
            ),
            ("封条盒", "封装耗材", "琥珀", "box", 64, 44, 35, 124, -68, -89, 33),
            (
                "读卡器",
                "读取存储卡的工具",
                "青绿",
                "grid",
                63,
                56,
                42,
                110,
                319,
                208,
                0,
            ),
            ("样本瓶", "纤维样本", "靛紫", "cylinder", 46, 46, 56, 145, 12, 37, 0),
        ],
    ),
    "gear": (
        "出警装备配发",
        ["左器材台", "充电台", "右备勤台", "领取区"],
        [
            (
                "执法记录仪",
                "随身记录现场音视频",
                "深灰",
                "box",
                49,
                70,
                40,
                171,
                -200,
                -67,
                22,
            ),
            ("备用电池", "给记录仪供电", "青绿", "box", 54, 40, 34, 123, 61, 208, 0),
            (
                "定位器",
                "确定人员位置",
                "琥珀",
                "cylinder",
                49,
                49,
                42,
                110,
                231,
                -36,
                0,
            ),
            ("急救包", "包扎伤口", "朱红", "box", 75, 53, 48, 170, 21, -39, -37),
        ],
    ),
    "lost": (
        "失物招领",
        ["左保管台", "核验台", "右待领台", "归还区"],
        [
            ("车钥匙", "解锁车辆", "琥珀", "grid", 65, 50, 32, 80, 251, -87, 26),
            ("蓝耳机盒", "失主张先生", "湖蓝", "box", 53, 44, 35, 92, -149, -48, -46),
            ("白耳机盒", "失主李女士", "银白", "box", 54, 44, 38, 94, 141, 37, 12),
            ("印章", "单位印鉴", "朱红", "cylinder", 40, 40, 52, 101, -320, 208, 0),
        ],
    ),
    "empty": ("自建现场", ["左台", "高台", "右台", "交接区"], []),
}
# centres, top elevation, two slots on each surface
PLACES = {
    "L": (-260, 208, 45),
    "H": (0, 208, 91),
    "R": (260, 208, 66),
    "D": (0, -205, 0),
}
GRID = "3333300333330033333333333333333333333333003333300"


def zones(scene):
    return {
        k: dict(x=x, y=y, z=z, name=n)
        for (k, (x, y, z)), n in zip(PLACES.items(), SCENES[scene][1])
    }


def surface(x, y):
    for k, (a, b, h) in PLACES.items():
        if abs(x - a) <= 123 and abs(y - b) <= 76:
            return k, h
    return "T", 0


def number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"参数须在 {low} 到 {high} 之间")
    return value


def solids(shape, w, d, h, grid):
    if shape != "grid":
        return [[0, 0, 0, w, d, h]]
    if (
        not isinstance(grid, str)
        or len(grid) != 49
        or set(grid) - set("0123")
        or "3" not in grid
    ):
        raise ValueError("请画出轮廓，至少有一格为满高")
    cells = {(i % 7, 6 - i // 7) for i, v in enumerate(grid) if v != "0"}
    found = set()
    todo = [next(iter(cells))]
    while todo:
        x, y = todo.pop()
        if (x, y) in cells - found:
            found.add((x, y))
            todo.extend([(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)])
    if cells != found:
        raise ValueError("轮廓必须通过相邻边连接")
    xs, ys = zip(*cells)
    dx, dy = w / (max(xs) - min(xs) + 1), d / (max(ys) - min(ys) + 1)
    # Merge adjacent columns of identical height in each row.
    parts = []
    for y in range(7):
        x = 0
        while x < 7:
            level = grid[(6 - y) * 7 + x]
            end = x + 1
            while end < 7 and grid[(6 - y) * 7 + end] == level:
                end += 1
            if level != "0":
                height = h * int(level) / 3
                parts.append(
                    [
                        (x - min(xs) + (end - x) / 2) * dx - w / 2,
                        (y - min(ys) + 0.5) * dy - d / 2,
                        (height - h) / 2,
                        dx * (end - x),
                        dy,
                        height,
                    ]
                )
            x = end
    return parts


def item(raw):
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("name"), str)
        or not isinstance(raw.get("desc", ""), str)
    ):
        raise ValueError("请填写物体名称与用途")
    name, desc = raw["name"].strip(), raw.get("desc", "").strip()
    if not name or len(name) > 20 or len(desc) > 64:
        raise ValueError("请填写名称（最多20字），用途最多64字")
    shape, color = raw["shape"], raw["color"]
    if shape not in ("grid", "cylinder", "box") or color not in COLORS:
        raise ValueError("未知形状或颜色")
    w = number(raw["w"], 22, 80)
    d = w if shape == "cylinder" else number(raw["d"], 22, 80)
    h = number(raw["h"], 26, 72)
    grid = raw.get("grid", GRID) if shape == "grid" else GRID
    return dict(
        name=name,
        desc=desc,
        color=color,
        shape=shape,
        w=w,
        d=d,
        h=h,
        grid=grid,
        parts=solids(shape, w, d, h, grid),
        mass=number(raw["mass"], 25, 400),
        mu=number(raw["mu"], 0.35, 1.5),
        x=number(raw["x"], -353, 353),
        y=number(raw["y"], -245, 245),
        yaw=number(raw["yaw"], -180, 180),
    )


def preset(scene):
    return [
        item(
            dict(
                name=n,
                desc=t,
                color=c,
                shape=s,
                w=w,
                d=d,
                h=h,
                mass=m,
                x=x,
                y=y,
                yaw=a,
                mu=0.85,
            )
        )
        for n, t, c, s, w, d, h, m, x, y, a in SCENES[scene][2]
    ]


def radius(obj):
    return (
        obj["w"] / 2
        if obj["shape"] == "cylinder"
        else math.hypot(obj["w"], obj["d"]) / 2
    )


def check(obj, others):
    x, y = obj["x"], obj["y"]
    r = radius(obj)
    zone, height = surface(x, y)
    if height:
        a, b, _ = PLACES[zone]
        if abs(x - a) + r > 123 or abs(y - b) + r > 76:
            raise ValueError("放置点靠近边缘，请移到台内")
    elif y + r > 132:
        raise ValueError("物体与后排台面重叠，请向前移动")
    for other in others:
        if obj["name"] == other["name"]:
            raise ValueError("物体名称须唯一")
        if math.hypot(x - other["x"], y - other["y"]) < r + radius(other) + 6:
            raise ValueError("请远离" + other["name"] + "放置")


def scatter(items):
    placed = []
    for obj in sorted(items, key=radius, reverse=True):
        for _ in range(500):
            new = dict(
                obj,
                x=random.randint(-325, 325),
                y=random.randint(-215, 67),
                yaw=random.randint(-89, 89),
            )
            try:
                check(new, placed)
            except ValueError:
                continue
            if (
                all(
                    math.hypot(new["x"] - o["x"], new["y"] - o["y"]) > 119
                    for o in placed
                )
                and surface(new["x"], new["y"])[0] == "T"
            ):
                placed.append(new)
                break
        else:
            raise ValueError("空间不足，请减少物体后重试")
    return [next(p for p in placed if p["name"] == o["name"]) for o in items]
