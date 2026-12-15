"""Select smoothing defaults using all-class validation sessions only."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from .model import GestureClassifierModel
from .smoothing import GestureSmoother
from .train_classifier import (
    INPUT_DIM,
    LABELS,
    load_rows,
    row_fingerprint,
    rows_to_arrays,
    train_fixed_epochs,
)


THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95)
WINDOW_SIZES = (1, 3, 5, 7)
HAND_LOST_FRAMES = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sweep gesture smoothing settings.")
    parser.add_argument("--data", type=Path, default=Path("data/gesture_dataset.csv"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test_session.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/smoothing_sweep_heldout.csv"),
    )
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--augment-mode",
        choices=("on", "off"),
        default="on",
        help="Use augmentation while training each held-out sweep model",
    )
    parser.add_argument(
        "--replay-output",
        type=Path,
        default=Path("results/session1_validation_replay.csv"),
    )
    return parser


def smooth_predictions(
    labels: Sequence[str],
    confidences: Sequence[float],
    threshold: float,
    window_size: int,
) -> List[str]:
    """Apply smoothing to an ordered validation recording."""
    smoother = GestureSmoother(threshold, window_size, HAND_LOST_FRAMES)
    return [
        smoother.update(label, confidence)
        for label, confidence in zip(labels, confidences)
    ]


def calculate_metrics(targets: Sequence[str], predictions: Sequence[str]) -> Dict[str, float]:
    """Calculate accuracy and safety-oriented smoothing error rates."""
    targets_array = np.asarray(targets)
    predictions_array = np.asarray(predictions)
    none_mask = targets_array == "Unknown"
    gesture_mask = ~none_mask
    false_trigger_rate = float(
        np.mean(predictions_array[none_mask] != "Unknown")
    )
    gesture_miss_rate = float(
        np.mean(predictions_array[gesture_mask] == "Unknown")
    )
    return {
        "accuracy": float(accuracy_score(targets_array, predictions_array)),
        "none_to_gesture_false_trigger_rate": false_trigger_rate,
        "gesture_to_none_miss_rate": gesture_miss_rate,
    }


def main() -> int:
    args = build_parser().parse_args()
    rows = load_rows(args.data)
    held_out_fingerprints = {
        row_fingerprint(row) for row in load_rows(args.test_data)
    }
    training_pool = [
        row for row in rows if row_fingerprint(row) not in held_out_fingerprints
    ]
    training_pool.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    sessions = sorted({int(row["session_id"]) for row in training_pool})
    all_class_sessions = [
        session
        for session in sessions
        if {row["label"] for row in training_pool if int(row["session_id"]) == session}
        == set(LABELS)
    ]
    for session in sessions:
        labels = {
            row["label"] for row in training_pool if int(row["session_id"]) == session
        }
        missing = sorted(set(LABELS) - labels)
        if missing:
            print(
                f"WARNING WARNING WARNING: session {session} is not eligible for "
                f"smoothing validation; missing {missing}."
            )
    if not all_class_sessions:
        raise ValueError("No leakage-free validation session contains all classes.")

    features, targets = rows_to_arrays(training_pool)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_outputs = []
    for validation_session in all_class_sessions:
        train_indices = np.asarray(
            [
                index
                for index, row in enumerate(training_pool)
                if int(row["session_id"]) != validation_session
            ]
        )
        validation_indices = np.asarray(
            [
                index
                for index, row in enumerate(training_pool)
                if int(row["session_id"]) == validation_session
            ]
        )
        state = train_fixed_epochs(
            features[train_indices],
            targets[train_indices],
            device,
            args.epochs,
            args.batch_size,
            augment=args.augment_mode == "on",
        )
        model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            probabilities = torch.softmax(
                model(torch.from_numpy(features[validation_indices]).to(device)), dim=1
            ).cpu().numpy()
        predicted_indices = probabilities.argmax(axis=1)
        fold_outputs.append(
            {
                "session": validation_session,
                "epochs": args.epochs,
                "targets": [
                    "Unknown" if LABELS[index] == "none" else LABELS[index]
                    for index in targets[validation_indices]
                ],
                "labels": [
                    "Unknown" if LABELS[index] == "none" else LABELS[index]
                    for index in predicted_indices
                ],
                "confidences": probabilities.max(axis=1).tolist(),
            }
        )
        print(
            f"Validation session {validation_session}: {len(validation_indices)} rows, "
            f"model trained without it for fixed {args.epochs} epochs."
        )

    results = []
    for threshold in THRESHOLDS:
        for window_size in WINDOW_SIZES:
            targets_combined = []
            predictions_combined = []
            for fold in fold_outputs:
                predictions = smooth_predictions(
                    fold["labels"], fold["confidences"], threshold, window_size
                )
                targets_combined.extend(fold["targets"])
                predictions_combined.extend(predictions)
            metrics = calculate_metrics(targets_combined, predictions_combined)
            results.append(
                {
                    "confidence_threshold": threshold,
                    "window_size_n": window_size,
                    "hand_lost_frames_m": HAND_LOST_FRAMES,
                    "accuracy": metrics["accuracy"],
                    "none_to_gesture_false_trigger_rate": metrics[
                        "none_to_gesture_false_trigger_rate"
                    ],
                    "gesture_to_none_miss_rate": metrics[
                        "gesture_to_none_miss_rate"
                    ],
                    "added_latency_frames": window_size - 1,
                    "validation_sessions": ";".join(
                        str(fold["session"]) for fold in fold_outputs
                    ),
                }
            )

    reasonable = [
        row for row in results if row["gesture_to_none_miss_rate"] <= 0.10
    ]
    candidates = reasonable or results
    recommended = min(
        candidates,
        key=lambda row: (
            row["none_to_gesture_false_trigger_rate"],
            row["gesture_to_none_miss_rate"],
            -row["accuracy"],
            row["added_latency_frames"],
        ),
    )
    for row in results:
        row["recommended"] = row is recommended

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    replay_rows = []
    for fold in fold_outputs:
        session_rows = [
            row
            for row in training_pool
            if int(row["session_id"]) == fold["session"]
        ]
        for row, target, label, confidence in zip(
            session_rows,
            fold["targets"],
            fold["labels"],
            fold["confidences"],
        ):
            replay_rows.append(
                {
                    "session_id": fold["session"],
                    "timestamp": row["timestamp"],
                    "target": target,
                    "predicted_label": label,
                    "confidence": confidence,
                }
            )
    args.replay_output.parent.mkdir(parents=True, exist_ok=True)
    with args.replay_output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(replay_rows[0]))
        writer.writeheader()
        writer.writerows(replay_rows)
    print(json.dumps(results, indent=2))
    print("RECOMMENDED:", json.dumps(recommended, indent=2))
    print(
        "M=3 is retained as a safety timeout; detected-hand CSVs contain no "
        "missing-hand runs and cannot estimate M."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
