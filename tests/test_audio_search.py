"""Checks against independent references; no downloaded files are needed."""

import numpy as np
import pytest
from transformers import ClapFeatureExtractor

from audio_search.evaluation import Case, calibrate, evaluate, overlap
from audio_search.model import log_mel
from audio_search.recordings import (
    SAMPLE_RATE,
    SPLITS,
    WINDOW_COUNT,
    Recording,
    plan_recording,
    render,
)
from audio_search.search import Rule, sliding_search, tree_search

CLIPS = [
    (f"{fold}-{number}-{kind}", fold, f"class_{kind}")
    for fold in range(1, 6)
    for number in range(4)
    for kind in range(12)
]
CALIBRATION_FOLDS, TEST_FOLDS = SPLITS["calibration"][0], SPLITS["test"][0]


def test_perfect_scorer_finds_every_event_with_less_audio():
    costs = []
    for seed in range(40):
        for event in plan_recording(CLIPS, TEST_FOLDS, (seed,)).events:
            truth = [overlap(index, (event.start, event.end)) for index in range(WINDOW_COUNT)]
            result = tree_search(truth.__getitem__, WINDOW_COUNT, Rule(0.5), WINDOW_COUNT)
            assert result.window is not None and truth[result.window] >= 0.5
            assert len(result.encoded) < WINDOW_COUNT
            costs.append(len(result.encoded))
    assert np.mean(costs) < WINDOW_COUNT / 2


def test_full_searches_match_argmax_and_budget_holds():
    rng = np.random.default_rng(1)
    for scores in rng.normal(size=(30, WINDOW_COUNT)):
        assert sliding_search(scores.item, WINDOW_COUNT, None).window == scores.argmax()
        full = tree_search(scores.item, WINDOW_COUNT, None, WINDOW_COUNT)
        assert full.window == scores.argmax()
        limited = tree_search(scores.item, WINDOW_COUNT, Rule(99.0), budget=30)
        assert limited.window is None and 30 <= len(limited.encoded) <= 31


def test_overlap_matches_counting_on_a_fine_grid():
    grid = np.arange(0, 60, 0.001) + 0.0005
    for start, length in np.random.default_rng(0).uniform((0, 8), (40, 14), (50, 2)):
        window = (grid > 20) & (grid < 30)
        event = (grid > start) & (grid < start + length)
        expected = (window & event).sum() / (window | event).sum()
        assert overlap(4, (start, start + length)) == pytest.approx(expected, abs=2e-3)


def test_calibration_and_test_recordings_share_no_clip():
    def used(folds: set[int]) -> set[str]:
        plans = [plan_recording(CLIPS, folds, (seed,)) for seed in range(20)]
        return {name for plan in plans for event in plan.events for name in event.clips}

    assert CALIBRATION_FOLDS.isdisjoint(TEST_FOLDS)
    assert used(CALIBRATION_FOLDS).isdisjoint(used(TEST_FOLDS))


def test_rendered_events_sit_at_the_stated_times_and_repeat_with_the_seed():
    def load(name: str) -> np.ndarray:
        noise = np.random.default_rng(int(name.split("-")[2])).normal(size=2 * SAMPLE_RATE)
        return np.concatenate([noise, np.zeros(SAMPLE_RATE)])

    plan = plan_recording(CLIPS, TEST_FOLDS, (3,))
    assert plan == plan_recording(CLIPS, TEST_FOLDS, (3,))
    assert plan.queries[-1][0] not in {event.category for event in plan.events}
    audio = render(plan, load)
    np.testing.assert_array_equal(audio, render(plan, load))
    changed = audio != render(Recording(plan.seed, (), ()), load)
    times = np.arange(len(audio)) / SAMPLE_RATE
    expected = np.any([(times >= e.start) & (times < e.end) for e in plan.events], axis=0)
    assert np.mean(changed != expected) < 1e-4


def test_log_mel_matches_the_reference_feature_extractor():
    wave = np.random.default_rng(2).normal(scale=0.1, size=10 * SAMPLE_RATE).astype(np.float32)
    extractor = ClapFeatureExtractor()
    expected = extractor(wave, sampling_rate=SAMPLE_RATE, return_tensors="np")["input_features"]
    actual = log_mel(wave, extractor.mel_filters).numpy()
    np.testing.assert_allclose(actual, expected[0, 0], atol=0.02)


def test_metrics_and_calibration_on_hand_made_cases():
    def case(recording: int, height: float, span: tuple | None) -> Case:
        scores = np.full(WINDOW_COUNT, 0.1)
        scores[4] = height
        return Case(recording, span, scores, np.ones(WINDOW_COUNT))

    found, misplaced = case(0, 0.6, (20.0, 30.0)), case(0, 0.6, (100.0, 110.0))
    missed, absent = case(1, 0.2, (20.0, 30.0)), case(1, 0.3, None)
    report = evaluate([found, misplaced, missed, absent], sliding_search, Rule(0.4))
    for name in ("recall", "wrong_place", "missed"):
        assert report[name] == pytest.approx(1 / 3)
    assert report["false_alarm"] == 0
    assert (report["encoded_seconds"], report["encoded_seconds_shared"]) == (590, 295)
    assert report["time_per_query"] == pytest.approx(59, abs=0.1)
    assert 0.3 < calibrate([found, absent], sliding_search, use_gain=False).value <= 0.6
