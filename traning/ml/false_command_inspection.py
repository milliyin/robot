"""Inspect persistent false commands without tuning model behavior."""

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

from .onnx_classifier import DEFAULT_MODELS_DIR
from .preprocessing import normalize
from .train_classifier import LABELS, LANDMARK_COLUMNS, load_rows, row_fingerprint


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "false_command_frames"
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
FINGERS = {
    "thumb": (4, 3),
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}


def points_from_row(row: dict) -> np.ndarray:
    values = np.asarray([float(row[column]) for column in LANDMARK_COLUMNS], dtype=np.float32)
    return values.reshape(21, 3)


def finger_summary(points: np.ndarray) -> Dict[str, Dict[str, object]]:
    wrist = points[0, :2]
    result = {}
    for finger, (tip_index, joint_index) in FINGERS.items():
        tip_distance = float(np.linalg.norm(points[tip_index, :2] - wrist))
        joint_distance = float(np.linalg.norm(points[joint_index, :2] - wrist))
        ratio = tip_distance / joint_distance if joint_distance > 1e-8 else 0.0
        result[finger] = {
            "tip_to_joint_distance_ratio": ratio,
            "extended": ratio > 1.12,
        }
    return result


def probabilities(session: ort.InferenceSession, row: dict) -> np.ndarray:
    features = normalize(points_from_row(row), row["handedness"])[None, :]
    logits = session.run(["logits"], {"landmarks": features})[0][0]
    shifted = logits - logits.max()
    return np.exp(shifted) / np.exp(shifted).sum()


def plot_landmarks(row: dict, title: str, path: Path) -> None:
    points = normalize(points_from_row(row), row["handedness"]).reshape(21, 3)
    figure, axis = plt.subplots(figsize=(5, 5))
    for start, end in CONNECTIONS:
        axis.plot(
            [points[start, 0], points[end, 0]],
            [-points[start, 1], -points[end, 1]],
            color="#0072B2",
            linewidth=2,
        )
    axis.scatter(points[:, 0], -points[:, 1], color="#D55E00", s=22)
    for index, point in enumerate(points):
        axis.text(point[0], -point[1], str(index), fontsize=6)
    axis.set_title(title)
    axis.set_xlabel("Normalized x")
    axis.set_ylabel("Normalized -y")
    axis.axis("equal")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def nearest_neighbours(
    query_row: dict,
    training_rows: Sequence[dict],
    training_features: np.ndarray,
    count: int = 5,
) -> List[dict]:
    query = normalize(points_from_row(query_row), query_row["handedness"])
    distances = np.linalg.norm(training_features - query[None, :], axis=1)
    query_key = row_fingerprint(query_row)
    order = np.argsort(distances)
    neighbours = []
    for index in order:
        row = training_rows[int(index)]
        if row_fingerprint(row) == query_key:
            continue
        neighbours.append(
            {
                "session_id": row["session_id"],
                "label": row["label"],
                "handedness": row["handedness"],
                "timestamp": row["timestamp"],
                "distance": float(distances[index]),
            }
        )
        if len(neighbours) == count:
            break
    return neighbours


def inspect_event(
    name: str,
    rows: Sequence[dict],
    center_frame: int,
    model: ort.InferenceSession,
    training_rows: Sequence[dict],
    training_features: np.ndarray,
) -> List[dict]:
    reports = []
    for frame in range(max(0, center_frame - 3), min(len(rows), center_frame + 4)):
        row = rows[frame]
        probs = probabilities(model, row)
        feature = normalize(points_from_row(row), row["handedness"])
        report = {
            "event": name,
            "frame": frame,
            "session_id": row["session_id"],
            "timestamp": row["timestamp"],
            "true_label": row["label"],
            "handedness": row["handedness"],
            "probabilities": {
                label: float(probs[index]) for index, label in enumerate(LABELS)
            },
            "normalized_summary": {
                "mean": float(feature.mean()),
                "std": float(feature.std()),
                "min": float(feature.min()),
                "max": float(feature.max()),
                "l2_norm": float(np.linalg.norm(feature)),
            },
            "fingers": finger_summary(points_from_row(row)),
            "nearest_training_samples": nearest_neighbours(
                row, training_rows, training_features
            ),
        }
        reports.append(report)
        plot_landmarks(
            row,
            f"{name}: frame {frame}, true={row['label']}",
            OUTPUT_DIR / f"{name}_frame_{frame}.png",
        )
    return reports


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_rows = load_rows(ROOT / "data" / "gesture_dataset.csv")
    training_rows.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    training_features = np.stack(
        [normalize(points_from_row(row), row["handedness"]) for row in training_rows]
    )
    session1 = [row for row in training_rows if row["session_id"] == "1"]
    viewed_test = load_rows(ROOT / "data" / "test_session.csv")
    viewed_test.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    model = ort.InferenceSession(
        str(DEFAULT_MODELS_DIR / "gesture_classifier.onnx"),
        providers=["CPUExecutionProvider"],
    )
    reports = []
    reports.extend(
        inspect_event(
            "session1_false_open_palm",
            session1,
            1288,
            model,
            training_rows,
            training_features,
        )
    )
    reports.extend(
        inspect_event(
            "viewed_test_false_fist",
            viewed_test,
            614,
            model,
            training_rows,
            training_features,
        )
    )
    (OUTPUT_DIR / "inspection.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8"
    )
    with (OUTPUT_DIR / "inspection.csv").open("w", newline="", encoding="utf-8") as output:
        fieldnames = [
            "event", "frame", "session_id", "timestamp", "true_label", "handedness",
            "open_palm_probability", "fist_probability", "none_probability",
            "extended_fingers", "nearest_labels", "nearest_sessions",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for report in reports:
            writer.writerow(
                {
                    "event": report["event"],
                    "frame": report["frame"],
                    "session_id": report["session_id"],
                    "timestamp": report["timestamp"],
                    "true_label": report["true_label"],
                    "handedness": report["handedness"],
                    "open_palm_probability": report["probabilities"]["Open Palm"],
                    "fist_probability": report["probabilities"]["Fist"],
                    "none_probability": report["probabilities"]["none"],
                    "extended_fingers": ";".join(
                        finger for finger, values in report["fingers"].items()
                        if values["extended"]
                    ),
                    "nearest_labels": ";".join(
                        item["label"] for item in report["nearest_training_samples"]
                    ),
                    "nearest_sessions": ";".join(
                        item["session_id"] for item in report["nearest_training_samples"]
                    ),
                }
            )
    print(f"Wrote {len(reports)} frame inspections to {OUTPUT_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
