"""Sliding-window search, tree search and the rules that accept or reject a match."""

import heapq
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

COARSE_INTERVALS = 8
DEFAULT_BUDGET = 30

Scorer = Callable[[int], float]


@dataclass(frozen=True)
class Rule:
    """Accept a window if its score, or its gain over the root score, reaches a value.

    The root score is the mean of the first probes in the tree search and of all scored windows
    in the sliding search. This total gain replaces a separate test at each parent-child step.
    """

    value: float
    use_gain: bool = False

    def accepts(self, score: float, root: float) -> bool:
        return score - (root if self.use_gain else 0.0) >= self.value


@dataclass(frozen=True)
class Result:
    """Chosen window, or None for "no match", and every window that was encoded."""

    window: int | None
    encoded: frozenset[int]


def sliding_search(score: Scorer, count: int, rule: Rule | None, step: int = 1) -> Result:
    """Score every window (or every step-th one) and judge the best."""
    scores = {index: score(index) for index in range(0, count, step)}
    return _judge_best(scores, rule, float(np.mean(list(scores.values()))))


def tree_search(
    score: Scorer, count: int, rule: Rule | None, budget: int = DEFAULT_BUDGET
) -> Result:
    """Open the interval with the best score seen so far until a window is accepted.

    The budget of encoded windows is checked before each step, and a step encodes at most two.
    Without a rule the whole budget is used.
    """
    edges = np.linspace(0, count, COARSE_INTERVALS + 1).round().astype(int).tolist()
    intervals = list(zip(edges[:-1], edges[1:], strict=True))
    probes = [low + part * (high - low) // 4 for low, high in intervals for part in (1, 3)]
    scores = {probe: score(probe) for probe in probes}
    root = float(np.mean(list(scores.values())))

    def entry(low: int, high: int) -> tuple[float, int, int]:
        if scores.keys().isdisjoint(range(low, high)):
            middle = (low + high) // 2
            scores[middle] = score(middle)
        return -max(scores[i] for i in range(low, high) if i in scores), low, high

    queue = sorted(entry(low, high) for low, high in intervals)
    while queue and len(scores) < budget:
        negative, low, high = heapq.heappop(queue)
        if high - low > 1:
            middle = (low + high) // 2
            heapq.heappush(queue, entry(low, middle))
            heapq.heappush(queue, entry(middle, high))
            continue
        neighbours = [index for index in (low - 1, low + 1) if 0 <= index < count]
        for index in neighbours:
            if index not in scores:
                heapq.heappush(queue, entry(index, index + 1))
        is_peak = all(scores[index] <= -negative for index in neighbours)
        if rule is not None and is_peak and rule.accepts(-negative, root):
            return Result(low, frozenset(scores))
    return _judge_best(scores, rule, root)


def _judge_best(scores: dict[int, float], rule: Rule | None, root: float) -> Result:
    best = max(scores, key=scores.__getitem__)
    accepted = rule is None or rule.accepts(scores[best], root)
    return Result(best if accepted else None, frozenset(scores))
