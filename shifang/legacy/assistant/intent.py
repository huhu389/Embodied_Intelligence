"""Offline Chinese service requests, explicit preferences and clarification."""

import re
from dataclasses import dataclass

from shifang.legacy.assistant.tabletop import NAMES

ALIASES = (
    "水杯|杯子|白开水|温水|凉水|矿泉水|一杯水|杯水|水(?!果|饺|壶|瓶|洒|彩)",
    "牛奶|纯奶|牛乳|鲜奶|奶盒|牛奶盒",
    "面包|吐司|土司",
    "饼干|曲奇|小饼",
    "纸巾|餐巾纸|抽纸|纸盒|手纸|擦嘴|擦手|擦一下",
    "书本|看书|读书|读物|书籍|书(?!包|桌|架|签)",
)
GROUPS = {"喝": (0, 1), "吃": (2, 3), "日用": (4, 5)}
NEG = r"不要|别拿|别给|不拿|不想(?:要|吃|喝)?|不吃|不喝|不喜欢|不用|别动|不需要|不要动|不碰|不爱吃|不爱喝|不爱|除了|不放|不要给我"
HUNGRY = r"饿|饥|填肚子|肚子叫|垫垫肚子|垫肚子"
THIRSTY = r"渴|口干|嗓子干|补水"
DRINK = r"喝|饮料|饮品|解暑"
FOOD = r"吃|食物|零食|食品|点心|早餐|早点|下午茶"


@dataclass
class Request:
    kind: str
    items: tuple = ()
    message: str = ""
    choices: tuple = ()
    side: int | None = None


def matches(text):
    return sorted(
        (m.start(), i)
        for i, pattern in enumerate(ALIASES)
        for m in re.finditer(pattern, text)
    )


class Dialogue:
    def __init__(self):
        self.defaults = {"喝": 0, "吃": 2}
        self.pending = ()
        self.last = ()

    def parse(self, raw):
        t = re.sub(r"\s+", "", raw)
        if not t:
            return Request("say", message="可以告诉我你想要什么。")
        pending = self.pending
        self.pending = ()
        if re.search(
            r"取消|停下|停手|算了|别拿了|不用了|不需要了|^停$|^停止|^别动$|别整理|不要整理|不用整理",
            t,
        ):
            return Request("cancel")
        unavailable = re.search(
            r"咖啡|果汁|可乐|奶茶|茶水|苹果|水果|香蕉|薯片|蛋糕|三明治|汉堡|披萨|书包|手机",
            t,
        )
        if unavailable and not re.search(
            "不要|不吃|不喝|不想", t[: unavailable.start()]
        ):
            return Request(
                "say",
                message="桌上没有"
                + unavailable.group()
                + "。可以从下方的六件物品里选。",
            )
        if "偏好" in t and re.search("清空|重置|忘掉|恢复", t):
            self.defaults = {"喝": 0, "吃": 2}
            return Request("say", message="已恢复默认选择，口渴拿水杯，饿了拿面包。")
        if re.search("不渴|不饿|不口渴|不太饿|不太渴|不想吃东西|不想喝东西", t):
            t = re.sub("不渴|不饿|不口渴|不太饿|不太渴|不想吃东西|不想喝东西", "", t)
            if not matches(t) and not re.search(HUNGRY + "|" + THIRSTY, t):
                return Request("cancel")
        blocked = set()
        positives = []
        for pos, i in matches(t):
            before = re.split("，|,|。|但|改成|换成|而是|我想|还是要|改拿", t[:pos])[-1]
            if re.search("(?:" + NEG + ")[^，。]{0,4}$", before) or re.match(
                ".*?(过敏|不行|不要了)", t[pos : pos + 6]
            ):
                blocked.add(i)
            elif i not in positives:
                positives.append(i)
        if blocked:
            positives = [i for i in positives if i not in blocked]
        if re.search("以后|下次|记住|默认|偏好", t) and positives:
            for i in positives:
                if i < 4:
                    self.defaults["喝" if i < 2 else "吃"] = i
            return Request(
                "say",
                message="本次会话已记住。口渴拿"
                + NAMES[self.defaults["喝"]]
                + "，饿了拿"
                + NAMES[self.defaults["吃"]]
                + "。",
            )
        if re.search(
            "收拾|整理|归位|放回|收好|收起|还回|收回|收一下|放好|清理桌|清空桌", t
        ):
            if positives:
                return Request("home", tuple(positives))
            if "它" in t and self.last:
                return Request("home", self.last)
            return Request("home", tuple(i for i in range(6) if i not in blocked))
        if pending and not positives:
            for j, word in enumerate(("第一个|前者|^1$|第一个吧", "第二个|后者|^2$")):
                if j < len(pending) and re.search(word, t):
                    positives = [pending[j]]
            if re.search("随便|都行|都可以", t):
                positives = [pending[0]]
            elif re.search("都要|全要|两个都", t):
                positives = list(pending)
            elif blocked:
                positives = [i for i in pending if i not in blocked]
        if (
            not positives
            and self.last
            and ("它" in t or "刚才" in t or "放左边" in t or "放右边" in t)
        ):
            positives = list(self.last)
        if "或者" in t or "还是" in t:
            if len(positives) > 1:
                return self.ask(positives)
        for key, need, category in [("喝", THIRSTY, DRINK), ("吃", HUNGRY, FOOD)]:
            pool = GROUPS[key]
            if any(i in positives for i in pool):
                continue
            options = [i for i in pool if i not in blocked]
            if re.search(need, t):
                if not options:
                    return Request("say", message="没有符合要求的物品，请换一种需求。")
                pref = self.defaults[key]
                positives.append(pref if pref in options else options[0])
            elif (
                re.search(category, t)
                and not re.search(r"不想" + key + "|不" + key + "|不要" + key, t)
                and not positives
            ):
                if len(options) == 1:
                    positives += options
                elif options:
                    return self.ask(options)
        if not positives:
            if blocked:
                return Request("cancel")
            return Request(
                "say",
                message="桌上没有匹配的物品。可以说“我渴了”“拿点吃的”或“整理桌面”。",
            )
        if len(positives) > 2:
            return Request("say", message="取物区只有两个位置，请一次选一到两件。")
        side = (
            6
            if re.search("左边|左侧|左手", t)
            else 7
            if re.search("右边|右侧|右手", t)
            else None
        )
        self.last = tuple(positives)
        return Request("serve", self.last, side=side)

    def ask(self, options):
        self.pending = tuple(options)
        return Request(
            "say", message="想要哪一种？", choices=tuple(NAMES[i] for i in options)
        )
