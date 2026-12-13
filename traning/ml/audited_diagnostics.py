"""Generate validation-only smoothing and command diagnostics for audited retraining."""

import csv
import json
from pathlib import Path

import numpy as np

from .command_gate import GestureCommandGate
from .smoothing import GestureSmoother
from .train_classifier import LABELS


THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95)
WINDOWS = (1, 3, 5, 7)
FPS = 22.0


def external(index):
    label = LABELS[int(index)]
    return "Unknown" if label == "none" else label


def smooth_fold(labels, confidences, threshold, window):
    smoother = GestureSmoother(threshold, window, 3)
    return [smoother.update(label, confidence) for label, confidence in zip(labels, confidences)]


def frame_metrics(targets, predictions):
    correct = np.asarray(targets) == np.asarray(predictions)
    none_mask = np.asarray(targets) == "Unknown"
    gesture_mask = ~none_mask
    return {
        "accuracy": float(correct.mean()),
        "none_to_gesture_false_trigger_rate": float(np.mean(np.asarray(predictions)[none_mask] != "Unknown")),
        "gesture_to_none_miss_rate": float(np.mean(np.asarray(predictions)[gesture_mask] == "Unknown")),
    }


def segments(targets):
    result = []
    start = 0
    for index in range(1, len(targets) + 1):
        if index == len(targets) or targets[index] != targets[start]:
            result.append((targets[start], start, index - 1))
            start = index
    return result


def command_metrics(folds, threshold, window, hold_ms=300.0):
    false_commands = 0
    none_frames = 0
    gesture_segments = 0
    missed_segments = 0
    delays = []
    commands = 0
    for fold in folds:
        smoother = GestureSmoother(threshold, window, 3)
        gate = GestureCommandGate(hold_ms)
        emitted = []
        for index, (label, confidence) in enumerate(zip(fold["labels"], fold["confidences"])):
            gesture = smoother.update(label, confidence)
            command = gate.update(gesture, index * 1000.0 / FPS)
            if command is not None:
                emitted.append((index, command))
        commands += len(emitted)
        none_frames += sum(target == "Unknown" for target in fold["targets"])
        false_commands += sum(fold["targets"][index] == "Unknown" for index, _ in emitted)
        for target, start, end in segments(fold["targets"]):
            if target == "Unknown":
                continue
            gesture_segments += 1
            matches = [index for index, command in emitted if start <= index <= end and command == target]
            if matches:
                delays.append(matches[0] - start)
            else:
                missed_segments += 1
    none_minutes = none_frames / FPS / 60.0
    return {
        "false_commands": false_commands,
        "false_commands_per_minute": false_commands / none_minutes if none_minutes else 0.0,
        "gesture_segments": gesture_segments,
        "gesture_segments_without_command": missed_segments,
        "mean_delay_frames": float(np.mean(delays)) if delays else None,
        "mean_delay_ms": float(np.mean(delays) * 1000.0 / FPS) if delays else None,
        "commands_emitted": commands,
    }


def main():
    root = Path("results/audited")
    payload = json.loads((root / "fold_predictions.json").read_text(encoding="utf-8"))
    folds = []
    for session, values in sorted(payload.items(), key=lambda item: int(item[0])):
        probabilities = np.asarray(values["probabilities"], dtype=np.float32)
        prediction_indices = probabilities.argmax(1)
        folds.append(
            {
                "session": int(session),
                "targets": [external(index) for index in values["targets"]],
                "labels": [external(index) for index in prediction_indices],
                "confidences": probabilities.max(1).tolist(),
            }
        )
    sweep = []
    for threshold in THRESHOLDS:
        for window in WINDOWS:
            targets = []
            predictions = []
            for fold in folds:
                targets.extend(fold["targets"])
                predictions.extend(smooth_fold(fold["labels"], fold["confidences"], threshold, window))
            metrics = frame_metrics(targets, predictions)
            sweep.append({"confidence_threshold": threshold, "window_size_n": window, "added_latency_frames": window - 1, **metrics})
    reasonable = [row for row in sweep if row["gesture_to_none_miss_rate"] <= 0.10]
    candidates = reasonable or sweep
    selected = min(candidates, key=lambda row: (row["none_to_gesture_false_trigger_rate"], row["gesture_to_none_miss_rate"], -row["accuracy"], row["added_latency_frames"]))
    for row in sweep:
        row["recommended"] = row is selected
    with (root / "smoothing_sweep.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(sweep[0]))
        writer.writeheader()
        writer.writerows(sweep)
    commands = command_metrics(folds, selected["confidence_threshold"], selected["window_size_n"])
    result = {"selected": selected, "command_metrics": commands, "validation_sessions": [fold["session"] for fold in folds]}
    (root / "command_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
