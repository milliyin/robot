"""Relabel fully extended none hands as Open Palm in copied datasets."""

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from .collect_dataset import CSV_COLUMNS
from .false_command_inspection import CONNECTIONS, finger_summary, points_from_row
from .preprocessing import normalize
from .train_classifier import load_rows


SEED = 42
TRAINING_SESSIONS = {1, 2, 6, 7}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Relabel fully extended none hands in a dataset copy."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--review-count", type=int, default=40)
    parser.add_argument(
        "--training-sessions-only",
        action="store_true",
        help="Relabel only sessions 1,2,6,7 and leave viewed sessions untouched.",
    )
    return parser


def is_fully_extended(row):
    fingers = finger_summary(points_from_row(row))
    return all(values["extended"] for values in fingers.values()), fingers


def render(row, csv_row, output):
    points = normalize(points_from_row(row), row["handedness"]).reshape(21, 3)
    figure, axis = plt.subplots(figsize=(5, 5))
    for start, end in CONNECTIONS:
        axis.plot(
            [points[start, 0], points[end, 0]],
            [-points[start, 1], -points[end, 1]],
            color="#0072B2",
            linewidth=2,
        )
    axis.scatter(points[:, 0], -points[:, 1], color="#D55E00", s=24)
    axis.set_title(
        "CSV row {}: none -> Open Palm\nall five extension checks true".format(
            csv_row
        )
    )
    axis.set_xlabel("Normalized x")
    axis.set_ylabel("Normalized -y")
    axis.axis("equal")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=300)
    plt.close(figure)


def main():
    args = build_parser().parse_args()
    if args.data.name == "fresh_test_session.csv":
        raise ValueError("fresh_test_session.csv is forbidden.")
    rows = load_rows(args.data)
    changed = []
    before = Counter(row["label"] for row in rows)
    for csv_row, row in enumerate(rows, start=2):
        session = int(row["session_id"])
        if args.training_sessions_only and session not in TRAINING_SESSIONS:
            continue
        if row["label"] != "none":
            continue
        fully_extended, fingers = is_fully_extended(row)
        if not fully_extended:
            continue
        changed.append(
            {
                "csv_row": csv_row,
                "session_id": session,
                "timestamp": row["timestamp"],
                "handedness": row["handedness"],
                "old_label": "none",
                "new_label": "Open Palm",
                "finger_ratios": {
                    finger: values["tip_to_joint_distance_ratio"]
                    for finger, values in fingers.items()
                },
            }
        )
        row["label"] = "Open Palm"
    after = Counter(row["label"] for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if args.review_dir.exists():
        shutil.rmtree(args.review_dir)
    args.review_dir.mkdir(parents=True)
    rng = random.Random(SEED)
    review = list(changed)
    rng.shuffle(review)
    review = review[: min(args.review_count, len(review))]
    original_rows = load_rows(args.data)
    review_rows = []
    for rank, item in enumerate(review, start=1):
        row = original_rows[item["csv_row"] - 2]
        filename = "rank_{:02d}_session_{}_row_{}.png".format(
            rank, item["session_id"], item["csv_row"]
        )
        render(row, item["csv_row"], args.review_dir / filename)
        review_rows.append(
            {
                "rank": rank,
                "session_id": item["session_id"],
                "csv_row": item["csv_row"],
                "timestamp": item["timestamp"],
                "handedness": item["handedness"],
                "image": filename,
                "decision": "auto_change",
            }
        )
    with (args.review_dir / "review.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(review_rows[0]) if review_rows else ["decision"])
        writer.writeheader()
        writer.writerows(review_rows)
    summary = {
        "source": str(args.data),
        "output": str(args.output),
        "source_modified": False,
        "rule": "current label none and all five finger extension ratios > 1.12 => Open Palm",
        "training_sessions_only": args.training_sessions_only,
        "changed_rows": len(changed),
        "changed_by_session": dict(Counter(str(item["session_id"]) for item in changed)),
        "before_counts": dict(before),
        "after_counts": dict(after),
        "reviewed_rows": len(review_rows),
        "seed": SEED,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.review_dir / "all_changes.json").write_text(
        json.dumps(changed, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
