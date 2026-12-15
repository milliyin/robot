"""Report-only analysis of saved Jetson validation landmarks."""

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .command_gate import GestureCommandGate
from .false_command_inspection import CONNECTIONS, finger_summary, points_from_row
from .model import GestureClassifierModel
from .preprocessing import normalize
from .smoothing import GestureSmoother
from .train_classifier import LABELS, load_rows, row_fingerprint, rows_to_arrays


THRESHOLDS = tuple(np.arange(0.50, 0.951, 0.05).round(2))
GESTURE_LABELS = {0: "Open Palm", 1: "Fist"}


def build_parser():
    parser = argparse.ArgumentParser(description="Analyze saved Jetson validation data.")
    parser.add_argument(
        "--data", type=Path, default=Path("data/jetson_validation_session.csv")
    )
    parser.add_argument(
        "--training-data", type=Path, default=Path("data/gesture_dataset.csv")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/jetson/analysis")
    )
    parser.add_argument("--inspect-count", type=int, default=40)
    parser.add_argument(
        "--model", type=Path, default=Path("models/gesture_classifier.pth")
    )
    parser.add_argument(
        "--metadata", type=Path, default=Path("models/metadata.json")
    )
    return parser


def model_probabilities(features, model_path, metadata_path):
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = GestureClassifierModel(metadata["input_dim"], len(metadata["labels"]))
    try:
        state = torch.load(
            model_path, map_location="cpu", weights_only=True
        )
    except TypeError:
        state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(features)), dim=1).numpy()


def threshold_predictions(probabilities, threshold):
    predictions = probabilities.argmax(axis=1)
    predictions = predictions.copy()
    predictions[probabilities.max(axis=1) < threshold] = 2
    return predictions


def threshold_metrics(targets, probabilities, threshold):
    predictions = threshold_predictions(probabilities, threshold)
    gesture_mask = targets != 2
    none_mask = targets == 2
    exact_gesture_recall = float(
        np.mean(predictions[gesture_mask] == targets[gesture_mask])
    )
    gesture_acceptance_recall = float(np.mean(predictions[gesture_mask] != 2))
    none_recall = float(np.mean(predictions[none_mask] == 2))
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(predictions == targets)),
        "gesture_exact_recall": exact_gesture_recall,
        "gesture_acceptance_recall": gesture_acceptance_recall,
        "none_recall": none_recall,
        "none_to_gesture_error_rate": 1.0 - none_recall,
        "gesture_to_none_miss_rate": float(np.mean(predictions[gesture_mask] == 2)),
    }


def save_threshold_sweep(output_dir, targets, probabilities):
    rows = [
        threshold_metrics(targets, probabilities, threshold)
        for threshold in THRESHOLDS
    ]
    with (output_dir / "confidence_threshold_sweep.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [row["threshold"] for row in rows],
        [row["none_recall"] for row in rows],
        marker="o",
        label="none recall",
        color="#009E73",
    )
    axis.plot(
        [row["threshold"] for row in rows],
        [row["gesture_exact_recall"] for row in rows],
        marker="s",
        label="exact gesture recall",
        color="#0072B2",
    )
    axis.plot(
        [row["threshold"] for row in rows],
        [row["accuracy"] for row in rows],
        marker="^",
        label="accuracy",
        color="#D55E00",
    )
    axis.axvline(0.80, linestyle="--", color="#666666", label="frozen default")
    axis.set(
        xlabel="Maximum-softmax confidence threshold",
        ylabel="Rate",
        ylim=(0.0, 1.02),
        title="Nano validation confidence trade-off (reporting only)",
    )
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "confidence_threshold_tradeoff.png", dpi=300)
    figure.savefig(output_dir / "confidence_threshold_tradeoff.svg")
    plt.close(figure)
    return rows


def accepted_training_rows(path):
    return [
        row
        for row in load_rows(path)
        if int(row["session_id"]) in (1, 2, 6, 7)
    ]


def nearest_neighbours(query, rows, features, count=5):
    query_feature = normalize(points_from_row(query), query["handedness"])
    distances = np.linalg.norm(features - query_feature[None, :], axis=1)
    order = np.argsort(distances)[:count]
    return [
        {
            "session_id": rows[int(index)]["session_id"],
            "label": rows[int(index)]["label"],
            "distance": float(distances[index]),
        }
        for index in order
    ]


def render_landmarks(row, probabilities, frame_index, output_path):
    landmarks = normalize(points_from_row(row), row["handedness"]).reshape(21, 3)
    figure, axis = plt.subplots(figsize=(5, 5))
    for start, end in CONNECTIONS:
        axis.plot(
            [landmarks[start, 0], landmarks[end, 0]],
            [-landmarks[start, 1], -landmarks[end, 1]],
            color="#0072B2",
            linewidth=2,
        )
    axis.scatter(landmarks[:, 0], -landmarks[:, 1], color="#D55E00", s=24)
    axis.set_title(
        "Nano frame {}: true none\nOpen={:.3f}, Fist={:.3f}, none={:.3f}".format(
            frame_index, probabilities[0], probabilities[1], probabilities[2]
        )
    )
    axis.set_xlabel("Normalized x")
    axis.set_ylabel("Normalized -y")
    axis.axis("equal")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def inspect_false_frames(output_dir, rows, targets, probabilities, training_data, count):
    inspection_dir = output_dir / "none_false_frames"
    if inspection_dir.exists():
        shutil.rmtree(inspection_dir)
    inspection_dir.mkdir(parents=True)
    predictions = probabilities.argmax(axis=1)
    candidates = [
        (float(probabilities[index, predictions[index]]), index)
        for index in range(len(rows))
        if targets[index] == 2 and predictions[index] != 2
    ]
    candidates.sort(reverse=True)
    with (inspection_dir / "all_false_frames.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "frame",
                "timestamp",
                "handedness",
                "predicted",
                "confidence",
                "open_palm_probability",
                "fist_probability",
                "none_probability",
                "extended_fingers",
            ]
        )
        for confidence, index in candidates:
            prediction = int(np.argmax(probabilities[index]))
            fingers = finger_summary(points_from_row(rows[index]))
            writer.writerow(
                [
                    index,
                    rows[index]["timestamp"],
                    rows[index]["handedness"],
                    LABELS[prediction],
                    confidence,
                    probabilities[index, 0],
                    probabilities[index, 1],
                    probabilities[index, 2],
                    ";".join(
                        finger
                        for finger, values in fingers.items()
                        if values["extended"]
                    ),
                ]
            )
    training_rows = accepted_training_rows(training_data)
    training_features = np.stack(
        [normalize(points_from_row(row), row["handedness"]) for row in training_rows]
    )
    reports = []
    for rank, (confidence, index) in enumerate(candidates[:count], start=1):
        row = rows[index]
        prediction = int(predictions[index])
        fingers = finger_summary(points_from_row(row))
        neighbours = nearest_neighbours(row, training_rows, training_features)
        filename = "rank_{:02d}_frame_{}_{}.png".format(
            rank, index, LABELS[prediction].replace(" ", "_")
        )
        render_landmarks(row, probabilities[index], index, inspection_dir / filename)
        reports.append(
            {
                "rank": rank,
                "frame": index,
                "timestamp": row["timestamp"],
                "handedness": row["handedness"],
                "predicted": LABELS[prediction],
                "confidence": confidence,
                "open_palm_probability": float(probabilities[index, 0]),
                "fist_probability": float(probabilities[index, 1]),
                "none_probability": float(probabilities[index, 2]),
                "extended_fingers": [
                    finger for finger, values in fingers.items() if values["extended"]
                ],
                "nearest_training_samples": neighbours,
                "image": filename,
            }
        )
    (inspection_dir / "inspection.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )
    with (inspection_dir / "inspection.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        fields = [
            "rank",
            "frame",
            "timestamp",
            "handedness",
            "predicted",
            "confidence",
            "open_palm_probability",
            "fist_probability",
            "none_probability",
            "extended_fingers",
            "nearest_labels",
            "nearest_sessions",
            "image",
        ]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for report in reports:
            writer.writerow(
                {
                    **{key: report[key] for key in fields if key in report},
                    "extended_fingers": ";".join(report["extended_fingers"]),
                    "nearest_labels": ";".join(
                        item["label"] for item in report["nearest_training_samples"]
                    ),
                    "nearest_sessions": ";".join(
                        item["session_id"]
                        for item in report["nearest_training_samples"]
                    ),
                }
            )
    return reports, len(candidates)


def command_replay(rows, probabilities):
    smoother = GestureSmoother(0.80, window_size=7, hand_lost_frames=3)
    gate = GestureCommandGate(300.0, rearm_ms=1000.0)
    commands = []
    start_time = float(rows[0]["timestamp"])
    for index, (row, probs) in enumerate(zip(rows, probabilities)):
        prediction = int(np.argmax(probs))
        label = "Unknown" if prediction == 2 else LABELS[prediction]
        smoothed = smoother.update(label, float(np.max(probs)))
        now_ms = (float(row["timestamp"]) - start_time) * 1000.0
        emitted = gate.update(smoothed, now_ms)
        if emitted:
            commands.append(
                {
                    "frame": index,
                    "timestamp": row["timestamp"],
                    "true_label": row["label"],
                    "emitted_gesture": emitted,
                }
            )
    none_duration = sum(row["label"] == "none" for row in rows) / 27.873
    false_commands = sum(command["true_label"] == "none" for command in commands)
    return {
        "settings": {
            "threshold": 0.80,
            "window_n": 7,
            "hold_ms": 300,
            "rearm_ms": 1000,
        },
        "limitations": "Detected-hand landmark CSV has no explicit no-hand frames; re-arm by absence cannot be replayed.",
        "commands": commands,
        "commands_emitted": len(commands),
        "false_commands": false_commands,
        "estimated_none_minutes": none_duration / 60.0,
        "false_commands_per_minute": false_commands / (none_duration / 60.0),
    }


def main():
    args = build_parser().parse_args()
    rows = load_rows(args.data)
    rows.sort(key=lambda row: float(row["timestamp"]))
    features, targets = rows_to_arrays(rows)
    probabilities = model_probabilities(features, args.model, args.metadata)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sweep = save_threshold_sweep(args.output_dir, targets, probabilities)
    reports, total_false = inspect_false_frames(
        args.output_dir,
        rows,
        targets,
        probabilities,
        args.training_data,
        args.inspect_count,
    )
    commands = command_replay(rows, probabilities)
    (args.output_dir / "command_replay.json").write_text(
        json.dumps(commands, indent=2), encoding="utf-8"
    )
    summary = {
        "device": "jetson",
        "model": str(args.model),
        "samples": len(rows),
        "threshold_sweep": sweep,
        "raw_none_to_gesture_frames": total_false,
        "inspected_frames": len(reports),
        "top40_predicted_labels": dict(Counter(report["predicted"] for report in reports)),
        "command_replay": commands,
        "runtime_defaults_changed": False,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
