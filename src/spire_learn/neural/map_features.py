"""Path summaries over published Run map nodes and public edges."""

from collections import defaultdict
from functools import cache
from math import log2

MAP_EXTRA = 14
ROOMS = ("monster", "elite", "rest", "shop", "event", "treasure")


def subtree_summary(nodes, edges, start_row) -> tuple[float, ...]:
    """Return interleaved room-count bounds, burning reachability and log path count.

    A path includes its starting row. A subtree with no published path to a
    boss has zero room bounds and path count, but can still reach a burning elite.
    """
    by_row = {node["row"]: node for node in nodes if node.get("kind") not in (None, "padding")}
    children = defaultdict(set)
    for source, target in edges:
        if source in by_row and target in by_row:
            children[source].add(target)

    zeros = (0,) * len(ROOMS)

    @cache
    def visit(row):
        node = by_row[row]
        kind = node["kind"]
        if kind == "boss":
            return zeros, zeros, False, 1
        branches = [visit(child) for child in children[row]]
        burning = (kind == "elite" and node.get("burning") == 1) or any(branch[2] for branch in branches)
        complete = [branch for branch in branches if branch[3]]
        if not complete:
            return zeros, zeros, burning, 0
        if kind == "question":
            kind = "event"
        lows = tuple(min(branch[0][i] for branch in complete) + (kind == room) for i, room in enumerate(ROOMS))
        highs = tuple(max(branch[1][i] for branch in complete) + (kind == room) for i, room in enumerate(ROOMS))
        return lows, highs, burning, sum(branch[3] for branch in complete)

    if start_row not in by_row:
        return (0.0,) * MAP_EXTRA
    lows, highs, burning, count = visit(start_row)
    return (*(value / 10 for bounds in zip(lows, highs) for value in bounds), float(burning), log2(1 + count) / 10)
