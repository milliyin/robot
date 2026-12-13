"""Measure command-level behavior on an ordered validation replay."""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

from .command_gate import GestureCommandGate
from .smoothing import GestureSmoother


FPS = 22.0
COMMAND_THRESHOLDS = (0.80, 0.85, 0.90, 0.95)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure validation command behavior.")
    parser.add_argument(
        "--replay",
        type=Path,
        default=Path("results/session1_validation_replay.csv"),
    )
    parser.add_argument(
        "--threshold-output",
        type=Path,
        default=Path("results/command_threshold_sweep.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/command_metrics.json"),
    )
    return parser


def label_segments(targets: Sequence[str]) -> List[Dict[str, object]]:
    """Return contiguous true-label segments in replay order."""
    segments = []
    start = 0
    for index in range(1, len(targets) + 1):
        if index == len(targets) or targets[index] != targets[start]:
            segments.append(
                {"label": targets[start], "start": start, "end": index - 1}
            )
            start = index
    return segments


def measure(
    targets: Sequence[str],
    labels: Sequence[str],
    confidences: Sequence[float],
    min_hold_ms: float,
    command_threshold: float = 0.80,
    session_ids: Sequence[str] = (),
) -> Dict[str, object]:
    """Replay smoothing and hold logic at 22 FPS and aggregate command metrics."""
    smoother = GestureSmoother(command_threshold, window_size=7, hand_lost_frames=3)
    gate = GestureCommandGate(min_hold_ms)
    command_frames = []
    for index, (label, confidence) in enumerate(zip(labels, confidences)):
        if index and session_ids and session_ids[index] != session_ids[index - 1]:
            smoother = GestureSmoother(
                command_threshold, window_size=7, hand_lost_frames=3
            )
            gate.reset()
        smoothed = smoother.update(label, confidence)
        emitted = gate.update(smoothed, index * 1000.0 / FPS)
        if emitted is not None:
            command_frames.append(
                {
                    "frame": index,
                    "gesture": emitted,
                    "true_label": targets[index],
                    "reason": (
                        f"{emitted} remained the command-smoothed output for at least "
                        f"{min_hold_ms:.0f} ms after threshold {command_threshold:.2f}"
                    ),
                }
            )

    segments = label_segments(targets)
    none_frames = sum(1 for target in targets if target == "Unknown")
    false_commands = sum(
        1 for command in command_frames if command["true_label"] == "Unknown"
    )
    none_minutes = none_frames / FPS / 60.0
    gesture_segments = [segment for segment in segments if segment["label"] != "Unknown"]
    missed_segments = 0
    delays = []
    for segment in gesture_segments:
        matching = [
            index
            for command in command_frames
            for index in [command["frame"]]
            if segment["start"] <= index <= segment["end"]
            and command["gesture"] == segment["label"]
        ]
        if not matching:
            missed_segments += 1
        else:
            delays.append(matching[0] - int(segment["start"]))
    return {
        "min_hold_ms": min_hold_ms,
        "command_threshold": command_threshold,
        "fps_assumption": FPS,
        "false_commands": false_commands,
        "true_none_minutes": none_minutes,
        "false_commands_per_minute": false_commands / none_minutes if none_minutes else 0.0,
        "gesture_segments": len(gesture_segments),
        "gesture_segments_without_command": missed_segments,
        "mean_command_delay_frames": sum(delays) / len(delays) if delays else None,
        "median_command_delay_frames": sorted(delays)[len(delays) // 2] if delays else None,
        "max_command_delay_frames": max(delays) if delays else None,
        "mean_command_delay_ms": (
            sum(delays) / len(delays) * 1000.0 / FPS if delays else None
        ),
        "all_command_delays_frames": delays,
        "commands_emitted": len(command_frames),
        "timeline": command_frames,
    }


def main() -> int:
    args = build_parser().parse_args()
    with args.replay.open("r", newline="", encoding="utf-8") as replay_file:
        rows = list(csv.DictReader(replay_file))
    rows.sort(key=lambda row: float(row["timestamp"]))
    targets = [row["target"] for row in rows]
    labels = [row["predicted_label"] for row in rows]
    confidences = [float(row["confidence"]) for row in rows]
    session_ids = [row["session_id"] for row in rows]
    results = {
        "replay_sorted_by_timestamp": True,
        "without_hold": measure(
            targets, labels, confidences, 0.0, session_ids=session_ids
        ),
        "with_300ms_hold": measure(
            targets, labels, confidences, 300.0, session_ids=session_ids
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    threshold_rows = []
    for threshold in COMMAND_THRESHOLDS:
        metrics = measure(
            targets,
            labels,
            confidences,
            300.0,
            command_threshold=threshold,
            session_ids=session_ids,
        )
        threshold_rows.append(
            {
                "command_threshold": threshold,
                "false_commands_per_minute": metrics["false_commands_per_minute"],
                "gesture_segments": metrics["gesture_segments"],
                "gesture_segments_without_command": metrics[
                    "gesture_segments_without_command"
                ],
                "mean_command_delay_frames": metrics["mean_command_delay_frames"],
                "mean_command_delay_ms": metrics["mean_command_delay_ms"],
                "commands_emitted": metrics["commands_emitted"],
            }
        )
    with args.threshold_output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
