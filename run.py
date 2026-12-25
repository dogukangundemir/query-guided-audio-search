"""Reproduce every result: python run.py"""

import json
import platform
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

from audio_search import recordings as rec
from audio_search.evaluation import Case, calibrate, evaluate
from audio_search.model import ClapEncoder
from audio_search.search import DEFAULT_BUDGET, Rule, sliding_search, tree_search

ROOT = Path(__file__).parent
SEED = 7
FIXED_THRESHOLD = 0.3


def processor_name() -> str:
    """Name from the Linux processor file, or from the platform module on other systems."""
    source = Path("/proc/cpuinfo")
    lines = source.read_text().splitlines() if source.exists() else []
    names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
    return names[0] if names else platform.processor() or "unknown"


def build_cases(split: str, clips: list, load: rec.ClipLoader, encoder: ClapEncoder) -> list[Case]:
    """Compose the recordings of a split and score all windows for all queries."""
    folds, count = rec.SPLITS[split]
    cases = []
    for number in range(count):
        plan = rec.plan_recording(clips, folds, (SEED, min(folds), number))
        vectors, times = [], []
        for window in rec.split_windows(rec.render(plan, load)):
            began = time.perf_counter()
            vectors.append(encoder.embed_audio(window))
            times.append(time.perf_counter() - began)
        texts = [f"This is a sound of {name.replace('_', ' ')}." for name, _ in plan.queries]
        scores = encoder.embed_text(texts) @ np.stack(vectors).T
        for (_, event), row in zip(plan.queries, scores, strict=True):
            span = (event.start, event.end) if event else None
            cases.append(Case(number, span, row, np.array(times)))
        print(f"{split} recording {number + 1}/{count} encoded", flush=True)
    return cases


def draw(sweeps: dict[str, list[dict]], methods: dict[str, dict], path: Path) -> None:
    figure = Figure(figsize=(7, 4.2), layout="constrained")
    axes = figure.subplots()
    lines = [(name, points, "o-") for name, points in sweeps.items()]
    marks = [(name, [methods[name]], style) for name, style in zip(methods, "^v<DPX", strict=True)]
    for name, points, style in lines + marks:
        cost = [point["encoded_seconds_present"] for point in points]
        axes.plot(cost, [point["recall"] for point in points], style, label=name)
    axes.set(xlabel="Encoded audio per query with a match (seconds)", ylim=(0, 1))
    axes.set_ylabel("Recall at overlap 0.5")
    axes.grid(alpha=0.3)
    axes.legend(fontsize=7)
    figure.savefig(path, dpi=150)


def main() -> None:
    began = time.perf_counter()
    clips, load = rec.open_clips(ROOT / "assets/ashraq--esc50/data")
    encoder = ClapEncoder(ROOT / "assets/laion--clap-htsat-fused")
    encoder.embed_audio(np.zeros(rec.WINDOW_SECONDS * rec.SAMPLE_RATE))
    calibration = build_cases("calibration", clips, load, encoder)
    test = build_cases("test", clips, load, encoder)

    methods = {}
    for name, search in {"Sliding window": sliding_search, "Tree search": tree_search}.items():
        rules = {
            "fixed threshold": Rule(FIXED_THRESHOLD),
            "calibrated threshold": calibrate(calibration, search, use_gain=False),
            "calibrated gain": calibrate(calibration, search, use_gain=True),
        }
        for label, rule in rules.items():
            row = {"rule_value": rule.value, **evaluate(test, search, rule)}
            methods[f"{name}, {label}"] = row
            print(f"{name}, {label}:", {key: round(value, 3) for key, value in row.items()})

    sweeps = {
        "Tree search, no rule, growing budget": [
            {"budget": size, **evaluate(test, partial(tree_search, budget=size), None)}
            for size in (16, 20, 25, 30, 35, 40, 45, 50, 55, rec.WINDOW_COUNT)
        ],
        "Sliding window, no rule, hop 20 to 5 s": [
            {"step": step, **evaluate(test, partial(sliding_search, step=step), None)}
            for step in (4, 3, 2, 1)
        ],
    }
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    draw(sweeps, methods, folder / "recall_vs_audio.png")
    report = {
        "processor": processor_name(),
        "threads": torch.get_num_threads(),
        "seed": SEED,
        "recordings": {name: count for name, (_, count) in rec.SPLITS.items()},
        "tree_budget_windows": DEFAULT_BUDGET,
        "methods": methods,
        "sweeps": sweeps,
        "run_seconds": time.perf_counter() - began,
    }
    (folder / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Finished in {report['run_seconds']:.0f} s on {report['processor']}")


if __name__ == "__main__":
    main()
