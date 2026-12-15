"""Generate Jetson validation confusion matrices without scikit-learn."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .benchmark_models import LANDMARK_COLUMNS, load_rows
from .ml_classifier import MLClassifier
from .tensorrt_classifier import TensorRTClassifier


LABELS = ["Open Palm", "Fist", "none"]


def build_parser():
    parser = argparse.ArgumentParser(description="Generate Jetson confusion matrices.")
    parser.add_argument(
        "--data", type=Path, default=Path("data/jetson_validation_session.csv")
    )
    parser.add_argument(
        "--backend", choices=("pytorch", "tensorrt"), default="pytorch"
    )
    parser.add_argument("--engine", type=Path)
    parser.add_argument(
        "--model", type=Path, default=Path("models/gesture_classifier.pth")
    )
    parser.add_argument(
        "--metadata", type=Path, default=Path("models/metadata.json")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/jetson")
    )
    return parser


def points(row):
    values = [float(row[column]) for column in LANDMARK_COLUMNS]
    return [values[index : index + 3] for index in range(0, len(values), 3)]


def create_classifier(backend, engine, model, metadata):
    if backend == "pytorch":
        return MLClassifier(model, metadata)
    if engine is None:
        raise ValueError("--engine is required for the TensorRT backend.")
    return TensorRTClassifier(engine)


def confusion(rows, classifier):
    matrix = np.zeros((3, 3), dtype=np.int64)
    label_index = {label: index for index, label in enumerate(LABELS)}
    external_index = {"Open Palm": 0, "Fist": 1, "Unknown": 2}
    for row in rows:
        actual = label_index[row["label"]]
        predicted = external_index[classifier(points(row), row["handedness"])]
        matrix[actual, predicted] += 1
    return matrix


def none_binary(matrix):
    """Rows: true gesture/none; columns: predicted gesture/none."""
    return np.asarray(
        [
            [int(matrix[:2, :2].sum()), int(matrix[:2, 2].sum())],
            [int(matrix[2, :2].sum()), int(matrix[2, 2])],
        ],
        dtype=np.int64,
    )


def save_csv(path, matrix, row_labels, column_labels):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["true/predicted"] + list(column_labels))
        for label, row in zip(row_labels, matrix):
            writer.writerow([label] + [int(value) for value in row])


def render(path, matrix, row_labels, column_labels, title):
    cell_width = 240
    cell_height = 130
    left = 220
    top = 120
    width = left + cell_width * len(column_labels) + 30
    height = top + cell_height * len(row_labels) + 60
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    maximum = max(1, int(matrix.max()))
    cv2.putText(image, title, (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    for column, label in enumerate(column_labels):
        cv2.putText(image, label, (left + column * cell_width + 12, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for row, label in enumerate(row_labels):
        y = top + row * cell_height
        cv2.putText(image, label, (15, y + cell_height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        row_total = int(matrix[row].sum())
        for column in range(len(column_labels)):
            x = left + column * cell_width
            value = int(matrix[row, column])
            intensity = int(245 - 170 * value / maximum)
            cv2.rectangle(image, (x, y), (x + cell_width, y + cell_height), (255, intensity, intensity), -1)
            cv2.rectangle(image, (x, y), (x + cell_width, y + cell_height), (80, 80, 80), 1)
            percentage = 100.0 * value / row_total if row_total else 0.0
            text = "{} ({:.1f}%)".format(value, percentage)
            cv2.putText(image, text, (x + 30, y + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.imwrite(str(path), image)


def main():
    args = build_parser().parse_args()
    rows = load_rows(args.data)
    classifier = create_classifier(
        args.backend, args.engine, args.model, args.metadata
    )
    try:
        matrix = confusion(rows, classifier)
    finally:
        if hasattr(classifier, "close"):
            classifier.close()
    binary = none_binary(matrix)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "validation_{}".format(args.backend)
    save_csv(
        args.output_dir / (prefix + "_confusion_matrix.csv"),
        matrix,
        LABELS,
        LABELS,
    )
    save_csv(
        args.output_dir / (prefix + "_none_confusion_matrix.csv"),
        binary,
        ["gesture", "none"],
        ["gesture", "none"],
    )
    render(
        args.output_dir / (prefix + "_confusion_matrix.png"),
        matrix,
        LABELS,
        LABELS,
        "Jetson validation: Open Palm / Fist / none",
    )
    render(
        args.output_dir / (prefix + "_none_confusion_matrix.png"),
        binary,
        ["gesture", "none"],
        ["gesture", "none"],
        "Jetson validation: none rejection",
    )
    result = {
        "device": "jetson",
        "backend": args.backend,
        "class_order": LABELS,
        "confusion_matrix": matrix.tolist(),
        "none_binary_class_order": ["gesture", "none"],
        "none_binary_confusion_matrix": binary.tolist(),
        "none_to_gesture_errors": int(binary[1, 0]),
        "none_support": int(binary[1].sum()),
        "none_to_gesture_error_rate": float(binary[1, 0]) / int(binary[1].sum()),
    }
    (args.output_dir / (prefix + "_confusion_matrix.json")).write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
