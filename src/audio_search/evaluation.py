"""Retrieval metrics, cost accounting and calibration of the acceptance rules."""

import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from audio_search.recordings import HOP_SECONDS, WINDOW_SECONDS
from audio_search.search import Result, Rule, Scorer

Span = tuple[float, float]
Search = Callable[[Scorer, int, Rule | None], Result]


@dataclass(frozen=True)
class Case:
    """One query on one recording, with the score and encoding time of every window."""

    recording: int
    span: Span | None
    scores: np.ndarray
    encode_times: np.ndarray


def overlap(window: int, span: Span) -> float:
    """Intersection over union of a window and a time span."""
    start = window * HOP_SECONDS
    end = start + WINDOW_SECONDS
    shared = max(0.0, min(end, span[1]) - max(start, span[0]))
    return shared / (WINDOW_SECONDS + span[1] - span[0] - shared)


def evaluate(cases: list[Case], search: Search, rule: Rule | None) -> dict[str, float]:
    """Run every query and count only the windows that this method encodes.

    Recall, wrong place and missed add up to one over the queries with a match. The shared cost
    assumes that queries on the same recording reuse each other's encoded windows.
    """
    values: dict[str, list[float]] = defaultdict(list)
    by_recording: dict[int, set[int]] = defaultdict(set)
    for case in cases:
        began = time.perf_counter()
        result = search(case.scores.item, len(case.scores), rule)
        elapsed = time.perf_counter() - began
        values["time_per_query"].append(elapsed + case.encode_times[list(result.encoded)].sum())
        by_recording[case.recording] |= result.encoded
        cost = len(result.encoded) * WINDOW_SECONDS
        values["encoded_seconds"].append(cost)
        answered = result.window is not None
        if case.span is None:
            values["encoded_seconds_absent"].append(cost)
            values["false_alarm"].append(answered)
        else:
            hit = answered and overlap(result.window, case.span) >= 0.5
            values["encoded_seconds_present"].append(cost)
            values["recall"].append(hit)
            values["wrong_place"].append(answered and not hit)
            values["missed"].append(not answered)
    report = {name: float(np.mean(entries)) for name, entries in values.items()}
    windows = sum(len(encoded) for encoded in by_recording.values())
    return {**report, "encoded_seconds_shared": windows * WINDOW_SECONDS / len(cases)}


def calibrate(cases: list[Case], search: Search, use_gain: bool) -> Rule:
    """Pick the value with the best mean of recall and correct rejection; ties take the middle."""
    rules = [Rule(float(value), use_gain) for value in np.linspace(0, 0.8, 81)]
    reports = [evaluate(cases, search, rule) for rule in rules]
    quality = np.array([(report["recall"] + 1 - report["false_alarm"]) / 2 for report in reports])
    best = np.flatnonzero(np.isclose(quality, quality.max()))
    return rules[best[len(best) // 2]]
