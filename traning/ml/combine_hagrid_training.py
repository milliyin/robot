"""Combine original training data with HaGRID hard negatives into a copy."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .collect_dataset import CSV_COLUMNS, read_rows


def build_parser():
    parser = argparse.ArgumentParser(description="Combine HaGRID augmentation data.")
    parser.add_argument(
        "--base", type=Path, default=Path("data/gesture_dataset.csv")
    )
    parser.add_argument(
        "--hagrid", type=Path, default=Path("data/hagrid_none_landmarks.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/gesture_dataset_hagrid.csv")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("results/hagrid/combined_summary.json")
    )
    return parser


def main():
    args = build_parser().parse_args()
    base = list(read_rows(args.base))
    hagrid = list(read_rows(args.hagrid))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(base)
        writer.writerows(hagrid)
    summary = {
        "base_rows": len(base),
        "hagrid_rows": len(hagrid),
        "combined_rows": len(base) + len(hagrid),
        "base_counts": dict(Counter(row["label"] for row in base)),
        "hagrid_counts": dict(Counter(row["label"] for row in hagrid)),
        "combined_counts": dict(
            Counter(row["label"] for row in base + hagrid)
        ),
        "source_files_modified": False,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
