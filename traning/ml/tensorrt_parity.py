"""Compare TensorRT engines with accepted PyTorch on saved landmarks."""

import argparse
import json
from pathlib import Path

from .benchmark_models import LANDMARK_COLUMNS, load_rows
from .ml_classifier import MLClassifier
from .tensorrt_classifier import TensorRTClassifier


def build_parser():
    parser = argparse.ArgumentParser(description="Compare TensorRT prediction parity.")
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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/jetson/tensorrt_parity.json"),
    )
    return parser


def points(row):
    values = [float(row[column]) for column in LANDMARK_COLUMNS]
    return [values[index : index + 3] for index in range(0, len(values), 3)]


def main():
    args = build_parser().parse_args()
    rows = load_rows(args.data)
    pytorch = MLClassifier()
    engines = {
        "fp32": TensorRTClassifier(args.fp32_engine),
        "fp16": TensorRTClassifier(args.fp16_engine),
    }
    matches = {name: 0 for name in engines}
    disagreements = {name: [] for name in engines}
    try:
        for index, row in enumerate(rows):
            landmarks = points(row)
            expected = pytorch(landmarks, row["handedness"])
            for name, classifier in engines.items():
                actual = classifier(landmarks, row["handedness"])
                if actual == expected:
                    matches[name] += 1
                elif len(disagreements[name]) < 20:
                    disagreements[name].append(
                        {
                            "row": index,
                            "session_id": row["session_id"],
                            "true_label": row["label"],
                            "pytorch": expected,
                            "tensorrt": actual,
                        }
                    )
    finally:
        for classifier in engines.values():
            classifier.close()
    result = {
        "device": "jetson",
        "samples": len(rows),
        "reference": "accepted pytorch model",
        "engines": {
            name: {
                "matches": matches[name],
                "agreement": float(matches[name]) / len(rows),
                "first_disagreements": disagreements[name],
            }
            for name in engines
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["engines"]["fp32"]["agreement"] != 1.0:
        raise AssertionError("FP32 TensorRT agreement is not 100%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
