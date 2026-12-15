"""Benchmark rule-based, PyTorch, and ONNX gesture classifiers on a laptop."""

import argparse
import csv
import gc
import importlib.util
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch

from .classifier_factory import create_classifier
from .smoothing import GestureSmoother


BACKENDS = ("rule_based", "pytorch", "onnx")
LABELS = ["Open Palm", "Fist", "none"]
LANDMARK_COLUMNS = [
    "{}{}".format(axis, index)
    for index in range(21)
    for axis in ("x", "y", "z")
]
CSV_COLUMNS = [
    "device",
    "backend",
    "scope",
    "accuracy",
    "macro_f1",
    "false_trigger_rate",
    "clf_latency_ms_mean",
    "clf_latency_ms_median",
    "clf_latency_ms_p95",
    "mediapipe_latency_ms_mean",
    "mediapipe_latency_ms_std",
    "pipeline_latency_ms_mean",
    "pipeline_latency_ms_std",
    "fps",
    "fps_std",
    "ram_mb",
]

try:
    import psutil
except ImportError:
    psutil = None

try:
    import resource
except ImportError:
    resource = None


class RuleBasedBackend:
    """Adapt the unchanged rule classifier to the benchmark interface."""

    def __init__(self) -> None:
        path = Path(__file__).resolve().parents[2] / "gesture" / "gesture_classifier.py"
        specification = importlib.util.spec_from_file_location("benchmark_rule_classifier", path)
        if specification is None or specification.loader is None:
            raise RuntimeError(f"Could not load rule classifier: {path}")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        self.classify_gesture = module.classify_gesture
        self._confidence = 1.0

    def __call__(self, points, handedness=None) -> str:
        return self.classify_gesture(points)

    def get_confidence(self) -> float:
        return self._confidence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark gesture classifiers.")
    parser.add_argument("--data", type=Path, default=Path("data/test_session.csv"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--timed-runs", type=int, default=1000)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=BACKENDS,
        default=list(BACKENDS),
        help="Backends to run (default: rule_based pytorch onnx)",
    )
    parser.add_argument(
        "--device",
        choices=("laptop", "jetson"),
        default="laptop",
        help="Device label written to every result row",
    )
    parser.add_argument("--output", type=Path, default=Path("results/benchmark_laptop.csv"))
    parser.add_argument(
        "--details-output",
        type=Path,
        default=Path("results/benchmark_details.json"),
    )
    parser.add_argument(
        "--environment-output",
        type=Path,
        default=Path("results/benchmark_environment.json"),
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Skip webcam/video measurement and leave pipeline fields empty",
    )
    return parser


def create_backend(name: str):
    if name == "rule_based":
        return RuleBasedBackend()
    return create_classifier(name)


def row_points(row: dict) -> np.ndarray:
    values = np.asarray([float(row[column]) for column in LANDMARK_COLUMNS], dtype=np.float32)
    return values.reshape(21, 3)


def external_label(label: str) -> str:
    return "Unknown" if label == "none" else label


def load_rows(path: Path) -> List[dict]:
    """Load a collector CSV without requiring training dependencies."""
    if not path.exists():
        raise FileNotFoundError("Dataset does not exist: {}".format(path))
    with path.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {
            "session_id",
            "label",
            "handedness",
            "timestamp",
        }.union(LANDMARK_COLUMNS)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Dataset has unexpected columns: {}".format(path))
        rows = list(reader)
    if not rows:
        raise ValueError("Dataset is empty: {}".format(path))
    unknown = sorted({row["label"] for row in rows} - set(LABELS))
    if unknown:
        raise ValueError("Unknown labels in {}: {}".format(path, unknown))
    return rows


def classification_metrics(targets, predictions, label_names) -> Dict[str, object]:
    """Return accuracy, macro F1, and per-class metrics without scikit-learn."""
    if len(targets) != len(predictions):
        raise ValueError("targets and predictions must have equal length.")
    report = {}
    f1_values = []
    correct = 0
    for target, prediction in zip(targets, predictions):
        if target == prediction:
            correct += 1
    for label in label_names:
        true_positive = sum(
            target == label and prediction == label
            for target, prediction in zip(targets, predictions)
        )
        false_positive = sum(
            target != label and prediction == label
            for target, prediction in zip(targets, predictions)
        )
        false_negative = sum(
            target == label and prediction != label
            for target, prediction in zip(targets, predictions)
        )
        support = sum(target == label for target in targets)
        precision = (
            float(true_positive) / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            float(true_positive) / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        report[label] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": float(support),
        }
        f1_values.append(f1)
    accuracy = float(correct) / len(targets) if targets else 0.0
    report["accuracy"] = accuracy
    report["macro avg"] = {
        "precision": float(
            statistics.mean(report[label]["precision"] for label in label_names)
        ),
        "recall": float(
            statistics.mean(report[label]["recall"] for label in label_names)
        ),
        "f1-score": float(statistics.mean(f1_values)),
        "support": float(sum(report[label]["support"] for label in label_names)),
    }
    return {
        "accuracy": accuracy,
        "macro_f1": report["macro avg"]["f1-score"],
        "classification_report": report,
    }


def percentile_95(values: Sequence[float]) -> float:
    return float(np.percentile(np.asarray(values), 95))


def classifier_latency(
    backend,
    samples: Sequence[Tuple[np.ndarray, str]],
    timed_runs: int,
) -> Dict[str, float]:
    if timed_runs < 1000:
        raise ValueError("--timed-runs must be at least 1000.")
    for index in range(100):
        points, handedness = samples[index % len(samples)]
        backend(points, handedness)
    timings = []
    for index in range(timed_runs):
        points, handedness = samples[index % len(samples)]
        started = time.perf_counter()
        backend(points, handedness)
        timings.append((time.perf_counter() - started) * 1000.0)
    return {
        "mean": float(statistics.mean(timings)),
        "median": float(statistics.median(timings)),
        "p95": percentile_95(timings),
    }


def smoothed_false_trigger_rate(
    rows: Sequence[dict], labels: Sequence[str], confidences: Sequence[float]
) -> float:
    predictions = ["Unknown"] * len(rows)
    sessions = sorted({row["session_id"] for row in rows}, key=int)
    for session_id in sessions:
        indices = sorted(
            [index for index, row in enumerate(rows) if row["session_id"] == session_id],
            key=lambda index: float(rows[index]["timestamp"]),
        )
        smoother = GestureSmoother(0.80, window_size=7, hand_lost_frames=3)
        for index in indices:
            predictions[index] = smoother.update(labels[index], confidences[index])
    none_indices = [index for index, row in enumerate(rows) if row["label"] == "none"]
    return float(
        np.mean([predictions[index] != "Unknown" for index in none_indices])
    )


def evaluate_scopes(rows: Sequence[dict], predictions: Sequence[str]) -> Dict[str, dict]:
    targets = [external_label(row["label"]) for row in rows]
    scopes = {
        "3class": list(range(len(rows))),
        "gestures_only": [index for index, row in enumerate(rows) if row["label"] != "none"],
    }
    results = {}
    for scope, indices in scopes.items():
        scope_targets = [targets[index] for index in indices]
        scope_predictions = [predictions[index] for index in indices]
        if scope == "3class":
            label_names = ["Open Palm", "Fist", "Unknown"]
        else:
            label_names = ["Open Palm", "Fist"]
        results[scope] = classification_metrics(
            scope_targets, scope_predictions, label_names
        )
    return results


def pipeline_benchmark(
    backend,
    duration: float,
    camera_index: int,
    video: Optional[Path],
) -> Dict[str, float]:
    if duration <= 0.0:
        raise ValueError("--duration must be positive.")
    capture = cv2.VideoCapture(str(video) if video is not None else camera_index)
    if not capture.isOpened():
        capture.release()
        source = video if video is not None else f"webcam {camera_index}"
        raise RuntimeError(f"Could not open pipeline source: {source}")
    hands_module = mp.solutions.hands
    media_timings = []
    pipeline_timings = []
    frame_count = 0
    started = time.perf_counter()
    hands = hands_module.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    try:
        while time.perf_counter() - started < duration:
            frame_started = time.perf_counter()
            success, frame = capture.read()
            if not success or frame is None:
                if video is not None:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                raise RuntimeError("Webcam stopped returning frames during benchmark.")
            media_started = time.perf_counter()
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            media_timings.append((time.perf_counter() - media_started) * 1000.0)
            if results.multi_hand_landmarks:
                for index, hand in enumerate(results.multi_hand_landmarks):
                    handedness = None
                    if results.multi_handedness and index < len(results.multi_handedness):
                        handedness = results.multi_handedness[index].classification[0].label
                    points = np.asarray(
                        [[point.x, point.y, point.z] for point in hand.landmark],
                        dtype=np.float32,
                    )
                    backend(points, handedness)
            pipeline_timings.append((time.perf_counter() - frame_started) * 1000.0)
            frame_count += 1
    finally:
        hands.close()
        capture.release()
    elapsed = time.perf_counter() - started
    if not pipeline_timings:
        raise RuntimeError("Pipeline benchmark processed no frames.")
    return {
        "mediapipe_latency_ms_mean": float(statistics.mean(media_timings)),
        "pipeline_latency_ms_mean": float(statistics.mean(pipeline_timings)),
        "fps": frame_count / elapsed,
        "frames": frame_count,
        "elapsed_seconds": elapsed,
    }


def cpu_model() -> str:
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def total_ram_gb() -> float:
    """Return system RAM via psutil or Linux procfs."""
    if psutil is not None:
        return psutil.virtual_memory().total / (1024.0 ** 3)
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kib = float(line.split()[1])
                return total_kib / (1024.0 ** 2)
    raise RuntimeError("Could not determine total RAM without psutil or /proc/meminfo.")


def process_rss_mb() -> float:
    """Return current process RSS via psutil, procfs, or resource."""
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2)
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kib = float(line.split()[1])
                return rss_kib / 1024.0
    if resource is not None:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return rss / 1024.0
    raise RuntimeError("Could not determine RSS without psutil, procfs, or resource.")


def environment_info() -> Dict[str, object]:
    try:
        import onnxruntime

        onnxruntime_version = onnxruntime.__version__
    except ImportError:
        onnxruntime_version = "unavailable"
    return {
        "cpu_model": cpu_model(),
        "ram_gb": total_ram_gb(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "onnxruntime_version": onnxruntime_version,
        "opencv_version": cv2.__version__,
        "mediapipe_version": getattr(mp, "__version__", "unknown"),
    }


def aggregate_pipeline(runs: Sequence[Dict[str, float]]) -> Dict[str, object]:
    """Aggregate repeated pipeline runs with population standard deviation."""
    if not runs:
        return {
            "mediapipe_latency_ms_mean": None,
            "mediapipe_latency_ms_std": None,
            "pipeline_latency_ms_mean": None,
            "pipeline_latency_ms_std": None,
            "fps": None,
            "fps_std": None,
            "runs": [],
        }
    media = [run["mediapipe_latency_ms_mean"] for run in runs]
    pipeline = [run["pipeline_latency_ms_mean"] for run in runs]
    fps_values = [run["fps"] for run in runs]
    return {
        "mediapipe_latency_ms_mean": float(statistics.mean(media)),
        "mediapipe_latency_ms_std": float(statistics.pstdev(media)),
        "pipeline_latency_ms_mean": float(statistics.mean(pipeline)),
        "pipeline_latency_ms_std": float(statistics.pstdev(pipeline)),
        "fps": float(statistics.mean(fps_values)),
        "fps_std": float(statistics.pstdev(fps_values)),
        "runs": list(runs),
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.repetitions <= 0:
        raise ValueError("--repetitions must be positive.")
    rows = load_rows(args.data)
    samples = [(row_points(row), row["handedness"]) for row in rows]
    csv_rows = []
    details = {
        "dataset": str(args.data),
        "samples": len(rows),
        "note": "The rule-based classifier has no real none class; Unknown is used as its none-compatible output.",
        "backends": {},
        "pipeline_run_order": [],
    }
    backend_objects = {}
    selected_backends = tuple(args.backends)
    for backend_name in selected_backends:
        gc.collect()
        backend = create_backend(backend_name)
        backend_objects[backend_name] = backend
        predictions = []
        confidences = []
        for points, handedness in samples:
            predictions.append(backend(points, handedness))
            confidences.append(backend.get_confidence())
        scope_metrics = evaluate_scopes(rows, predictions)
        false_trigger_rate = smoothed_false_trigger_rate(rows, predictions, confidences)
        latency = classifier_latency(backend, samples, args.timed_runs)
        ram_mb = process_rss_mb()
        details["backends"][backend_name] = {
            "scopes": scope_metrics,
            "false_trigger_rate": false_trigger_rate,
            "classifier_latency_ms": latency,
            "pipeline": None,
            "ram_mb": ram_mb,
        }
        print(
            f"{backend_name}: 3class accuracy={scope_metrics['3class']['accuracy']:.4f}, "
            f"gestures-only accuracy={scope_metrics['gestures_only']['accuracy']:.4f}, "
            f"false-trigger={false_trigger_rate:.4f}"
        )

    pipeline_runs = {backend_name: [] for backend_name in selected_backends}
    if not args.skip_pipeline:
        random_generator = random.Random(42)
        for repetition in range(args.repetitions):
            order = list(selected_backends)
            random_generator.shuffle(order)
            details["pipeline_run_order"].append(
                {"repetition": repetition + 1, "order": order}
            )
            for backend_name in order:
                print(
                    f"Pipeline repetition {repetition + 1}/{args.repetitions}: "
                    f"{backend_name}"
                )
                pipeline_runs[backend_name].append(
                    pipeline_benchmark(
                        backend_objects[backend_name],
                        args.duration,
                        args.camera,
                        args.video,
                    )
                )

    for backend_name in selected_backends:
        backend_details = details["backends"][backend_name]
        pipeline = aggregate_pipeline(pipeline_runs[backend_name])
        backend_details["pipeline"] = pipeline
        for scope, metrics in backend_details["scopes"].items():
            csv_rows.append(
                {
                    "device": args.device,
                    "backend": backend_name,
                    "scope": scope,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "false_trigger_rate": backend_details["false_trigger_rate"],
                    "clf_latency_ms_mean": backend_details["classifier_latency_ms"]["mean"],
                    "clf_latency_ms_median": backend_details["classifier_latency_ms"]["median"],
                    "clf_latency_ms_p95": backend_details["classifier_latency_ms"]["p95"],
                    "mediapipe_latency_ms_mean": pipeline["mediapipe_latency_ms_mean"],
                    "mediapipe_latency_ms_std": pipeline["mediapipe_latency_ms_std"],
                    "pipeline_latency_ms_mean": pipeline["pipeline_latency_ms_mean"],
                    "pipeline_latency_ms_std": pipeline["pipeline_latency_ms_std"],
                    "fps": pipeline["fps"],
                    "fps_std": pipeline["fps_std"],
                    "ram_mb": backend_details["ram_mb"],
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)
    args.details_output.write_text(json.dumps(details, indent=2), encoding="utf-8")
    args.environment_output.write_text(
        json.dumps(environment_info(), indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
