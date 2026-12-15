"""Benchmark TensorRT FP32 and FP16 classifiers on saved Jetson landmarks."""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from .benchmark_models import LANDMARK_COLUMNS, load_rows, process_rss_mb
from .tensorrt_classifier import TensorRTClassifier


def build_parser():
    parser = argparse.ArgumentParser(description="Benchmark TensorRT classifiers.")
    parser.add_argument(
        "--data", type=Path, default=Path("data/jetson_validation_session.csv")
    )
    parser.add_argument(
        "--fp32-engine",
        type=Path,
        default=Path("models/gesture_classifier_fp32.engine"),
    )
    parser.add_argument(
        "--fp16-engine",
        type=Path,
        default=Path("models/gesture_classifier_fp16.engine"),
    )
    parser.add_argument("--timed-runs", type=int, default=1000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/jetson/tensorrt_classifier_benchmark.csv"),
    )
    return parser


def points(row):
    values = [float(row[column]) for column in LANDMARK_COLUMNS]
    return [values[index : index + 3] for index in range(0, len(values), 3)]


def benchmark(name, engine, rows, timed_runs):
    classifier = TensorRTClassifier(engine)
    samples = [(points(row), row["handedness"]) for row in rows]
    try:
        for index in range(100):
            landmarks, handedness = samples[index % len(samples)]
            classifier(landmarks, handedness)
        timings = []
        for index in range(timed_runs):
            landmarks, handedness = samples[index % len(samples)]
            started = time.perf_counter()
            classifier(landmarks, handedness)
            timings.append((time.perf_counter() - started) * 1000.0)
        return {
            "device": "jetson",
            "backend": name,
            "timed_runs": timed_runs,
            "latency_ms_mean": statistics.mean(timings),
            "latency_ms_median": statistics.median(timings),
            "latency_ms_p95": float(np.percentile(np.asarray(timings), 95)),
            "ram_mb": process_rss_mb(),
        }
    finally:
        classifier.close()


def main():
    args = build_parser().parse_args()
    if args.timed_runs < 1000:
        raise ValueError("--timed-runs must be at least 1000.")
    rows = load_rows(args.data)
    results = [
        benchmark("tensorrt_fp32", args.fp32_engine, rows, args.timed_runs),
        benchmark("tensorrt_fp16", args.fp16_engine, rows, args.timed_runs),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
