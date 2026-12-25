"""Composed five-minute recordings with known event times, built from labelled sound clips."""

import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile
from scipy import fft, signal

SAMPLE_RATE = 48_000
RECORDING_SECONDS, WINDOW_SECONDS, HOP_SECONDS = 300, 10, 5
WINDOW_COUNT = (RECORDING_SECONDS - WINDOW_SECONDS) // HOP_SECONDS + 1
EVENTS, MATCHING_QUERIES, CLIPS_PER_EVENT = 6, 3, 3
EVENT_SECONDS, SNR_DB, NOISE_LEVEL = (8.0, 14.0), (0.0, 15.0), 0.01
SPLITS = {"calibration": ({1, 2}, 10), "test": ({3, 4, 5}, 20)}  # clip folds, recordings

ClipRow = tuple[str, int, str]  # name, fold, category
ClipLoader = Callable[[str], np.ndarray]


@dataclass(frozen=True)
class Event:
    category: str
    start: float
    end: float
    snr_db: float
    clips: tuple[str, ...]


@dataclass(frozen=True)
class Recording:
    """Plan of a recording; a query without a matching event is paired with None."""

    seed: tuple[int, ...]
    events: tuple[Event, ...]
    queries: tuple[tuple[str, Event | None], ...]


def open_clips(folder: Path) -> tuple[list[ClipRow], ClipLoader]:
    """Return the clip list and a loader that gives 48 kHz audio by name."""
    table = pq.read_table(folder, columns=["filename", "fold", "category", "audio"])
    columns = [table[name].to_pylist() for name in ("filename", "fold", "category")]
    position = {name: index for index, name in enumerate(columns[0])}

    def load(name: str) -> np.ndarray:
        data = table["audio"][position[name]].as_py()["bytes"]
        wave, rate = soundfile.read(io.BytesIO(data), dtype="float32")
        return signal.resample_poly(wave, SAMPLE_RATE, rate)

    return list(zip(*columns, strict=True)), load


def plan_recording(clips: list[ClipRow], folds: set[int], seed: tuple[int, ...]) -> Recording:
    """Choose events and queries, using only clips from the given folds."""
    rng = np.random.default_rng(seed)
    categories = sorted({category for _, _, category in clips})
    order = rng.permutation(len(categories))[: EVENTS + 1]
    *chosen, absent = [categories[index] for index in order]
    slot = RECORDING_SECONDS / EVENTS
    events = []
    for number, category in enumerate(chosen):
        length = rng.uniform(*EVENT_SECONDS)
        start = number * slot + rng.uniform(0, slot - length)
        names = sorted(name for name, fold, kind in clips if kind == category and fold in folds)
        picks = tuple(rng.choice(names, CLIPS_PER_EVENT, replace=False).tolist())
        events.append(Event(category, start, start + length, rng.uniform(*SNR_DB), picks))
    asked = [events[index] for index in rng.choice(EVENTS, MATCHING_QUERIES, replace=False)]
    return Recording(seed, tuple(events), (*((e.category, e) for e in asked), (absent, None)))


def render(recording: Recording, load: ClipLoader) -> np.ndarray:
    """Mix the planned events into pink background noise (flat below 20 Hz)."""
    size = RECORDING_SECONDS * SAMPLE_RATE
    real, imaginary = np.random.default_rng((*recording.seed, 1)).normal(size=(2, size // 2 + 1))
    bins = np.maximum(np.arange(size // 2 + 1), 20 * RECORDING_SECONDS)
    audio = NOISE_LEVEL * _unit_level(fft.irfft((real + 1j * imaginary) / np.sqrt(bins), size))
    for event in recording.events:
        begin, end = round(event.start * SAMPLE_RATE), round(event.end * SAMPLE_RATE)
        joined = np.concatenate([_unit_level(_trim(load(name))) for name in event.clips])
        gain = NOISE_LEVEL * 10 ** (event.snr_db / 20)
        audio[begin:end] += gain * np.resize(joined, end - begin)
    return np.clip(audio, -1, 1).astype(np.float32)


def split_windows(audio: np.ndarray) -> np.ndarray:
    """Return the overlapping windows of a recording, one per row."""
    view = np.lib.stride_tricks.sliding_window_view(audio, WINDOW_SECONDS * SAMPLE_RATE)
    return view[:: HOP_SECONDS * SAMPLE_RATE]


def _trim(wave: np.ndarray) -> np.ndarray:
    """Remove the digital silence that pads short clips."""
    loud = np.flatnonzero(np.abs(wave) > 1e-3 * np.abs(wave).max())
    return wave[loud[0] : loud[-1] + 1]


def _unit_level(wave: np.ndarray) -> np.ndarray:
    return wave / np.sqrt(np.mean(np.square(wave)))
