"""Constrained rearrangement over occupied slots; A* cost is pick-place count."""

from heapq import heappop, heappush
from itertools import count


def targets(request, state):
    if request.kind == "home":
        return {i: i for i in request.items}
    free = [s for s in (6, 7) if s not in state]
    result = {}
    for i in request.items:
        choices = [request.side, state[i] if state[i] in (6, 7) else None, *free, 6, 7]
        result[i] = next(
            s for s in choices if s is not None and s not in result.values()
        )
    return result


def plan(initial, goals):
    """Only goals and their blockers may move. Prefer home to temporary slots."""

    def remaining(state):
        return sum(state[i] != slot for i, slot in goals.items())

    serial = count()
    queue = [(remaining(initial), 0, next(serial), initial, [])]
    seen = {initial: 0}
    while queue:
        _, cost, _, state, path = heappop(queue)
        if cost > seen[state]:
            continue
        if not remaining(state):
            return path
        moves = []
        for i, dest in goals.items():
            if state[i] == dest:
                continue
            if dest not in state:
                moves.append((i, dest))
            else:
                j = state.index(dest)
                for s in (j, 8, 9, *range(6)):
                    if s not in state and (
                        s not in goals.values() or goals.get(j) == s
                    ):
                        moves.append((j, s))
        for i, s in dict.fromkeys(moves):
            nxt = state[:i] + (s,) + state[i + 1 :]
            if seen.get(nxt, 999) <= cost + 1:
                continue
            seen[nxt] = cost + 1
            heappush(
                queue,
                (
                    cost + 1 + remaining(nxt),
                    cost + 1,
                    next(serial),
                    nxt,
                    path + [(i, s)],
                ),
            )
    raise ValueError("没有空位，请先腾出暂存位。")
