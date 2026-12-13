"""Create timestamp-ordered classifier replay data for reporting."""

import argparse
import csv
from pathlib import Path

from .onnx_classifier import OnnxClassifier
from .train_classifier import LANDMARK_COLUMNS, load_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create an ONNX model replay CSV.")
    parser.add_argument("--data", type=Path, default=Path("data/test_session.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/viewed_test_replay.csv"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.data.name == "fresh_test_session.csv":
        raise ValueError("fresh_test_session.csv must not be read before authorization.")
    rows = load_rows(args.data)
    rows.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    classifier = OnnxClassifier()
    output_rows = []
    for row in rows:
        values = [float(row[column]) for column in LANDMARK_COLUMNS]
        points = [values[index : index + 3] for index in range(0, len(values), 3)]
        label = classifier(points, row["handedness"])
        output_rows.append(
            {
                "session_id": row["session_id"],
                "timestamp": row["timestamp"],
                "target": "Unknown" if row["label"] == "none" else row["label"],
                "predicted_label": label,
                "confidence": classifier.get_confidence(),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote {len(output_rows)} viewed-test replay rows to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
