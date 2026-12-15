"""Assign provisional geometry labels with an explicit discard band."""

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .false_command_inspection import CONNECTIONS
from .preprocessing import normalize
from .train_classifier import LANDMARK_COLUMNS, load_rows


TIPS = (8, 12, 16, 20)
MCPS = (5, 9, 13, 17)
SEED = 42


def build_parser():
    parser = argparse.ArgumentParser(description="Provisional MediaPipe rule labeler.")
    parser.add_argument(
        "--data", type=Path, default=Path("data/jetson_validation_session.csv")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/rule_labeled.csv")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("results/rule_labeler/summary.json")
    )
    parser.add_argument(
        "--review-dir", type=Path, default=Path("results/rule_labeler/review")
    )
    parser.add_argument("--review-per-class", type=int, default=10)
    parser.add_argument("--finger-low", type=float, default=1.4)
    parser.add_argument("--finger-high", type=float, default=1.6)
    parser.add_argument("--thumb-low", type=float, default=0.5)
    parser.add_argument("--thumb-high", type=float, default=0.8)
    parser.add_argument(
        "--thumb-policy",
        choices=("metadata", "required"),
        default="metadata",
        help="Record thumb state only, or require it in the class decision",
    )
    return parser


def distance(points, first, second):
    return float(np.linalg.norm(points[first] - points[second]))


def classify_state(value, low, high):
    if value > high:
        return "E"
    if value < low:
        return "C"
    return "B"


def label_features(
    features,
    finger_low,
    finger_high,
    thumb_low,
    thumb_high,
    thumb_policy="metadata",
):
    points = np.asarray(features, dtype=np.float64).reshape(21, 3)
    scores = [
        distance(points, tip, 0) / max(distance(points, mcp, 0), 1e-6)
        for tip, mcp in zip(TIPS, MCPS)
    ]
    thumb = distance(points, 4, 5) / max(distance(points, 5, 17), 1e-6)
    states = [
        classify_state(score, finger_low, finger_high) for score in scores
    ]
    thumb_state = classify_state(thumb, thumb_low, thumb_high)
    decision_states = states + [thumb_state] if thumb_policy == "required" else states
    if "B" in decision_states:
        label = "discard"
    else:
        extended = decision_states.count("E")
        required_extended = len(decision_states)
        label = (
            "Open Palm"
            if extended == required_extended
            else "Fist"
            if extended == 0
            else "none"
        )
    return label, scores, thumb, states + [thumb_state]


def raw_points(row):
    return np.asarray(
        [float(row[column]) for column in LANDMARK_COLUMNS], dtype=np.float32
    ).reshape(21, 3)


def render(row, title, output):
    points = normalize(raw_points(row), row["handedness"]).reshape(21, 3)
    figure, axis = plt.subplots(figsize=(5, 5))
    for start, end in CONNECTIONS:
        axis.plot(
            [points[start, 0], points[end, 0]],
            [-points[start, 1], -points[end, 1]],
            color="#0072B2",
            linewidth=2,
        )
    axis.scatter(points[:, 0], -points[:, 1], color="#D55E00", s=24)
    axis.set_title(title)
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
    if not (
        args.finger_low < args.finger_high and args.thumb_low < args.thumb_high
    ):
        raise ValueError("Low thresholds must be below high thresholds.")
    rows = load_rows(args.data)
    output_rows = []
    counts = Counter()
    agreement = Counter()
    for index, row in enumerate(rows):
        features = normalize(raw_points(row), row["handedness"])
        label, scores, thumb, states = label_features(
            features,
            args.finger_low,
            args.finger_high,
            args.thumb_low,
            args.thumb_high,
            args.thumb_policy,
        )
        counts[label] += 1
        agreement[(row["label"], label)] += 1
        output_rows.append(
            {
                **row,
                "human_label": row["label"],
                "rule_label": label,
                "index_score": scores[0],
                "middle_score": scores[1],
                "ring_score": scores[2],
                "pinky_score": scores[3],
                "thumb_score": thumb,
                "finger_states": "".join(states),
                "source_row": index + 2,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(output_rows[0])
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    if args.review_dir.exists():
        shutil.rmtree(args.review_dir)
    args.review_dir.mkdir(parents=True)
    rng = random.Random(SEED)
    review_rows = []
    for label in ("Open Palm", "Fist", "none"):
        candidates = [row for row in output_rows if row["rule_label"] == label]
        rng.shuffle(candidates)
        for rank, row in enumerate(candidates[: args.review_per_class], start=1):
            filename = "{}_rank_{:02d}_row_{}.png".format(
                label.replace(" ", "_"), rank, row["source_row"]
            )
            render(
                row,
                "Rule={} | Human={} | states={}".format(
                    label, row["human_label"], row["finger_states"]
                ),
                args.review_dir / filename,
            )
            review_rows.append(
                {
                    "rule_label": label,
                    "rank": rank,
                    "source_row": row["source_row"],
                    "human_label": row["human_label"],
                    "finger_states": row["finger_states"],
                    "image": filename,
                    "review_decision": "",
                }
            )
    with (args.review_dir / "review.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    total = len(rows)
    summary = {
        "source": str(args.data),
        "output": str(args.output),
        "source_modified": False,
        "thresholds": {
            "finger_low": args.finger_low,
            "finger_high": args.finger_high,
            "thumb_low": args.thumb_low,
            "thumb_high": args.thumb_high,
            "thumb_policy": args.thumb_policy,
        },
        "counts": dict(counts),
        "fractions": {label: count / total for label, count in counts.items()},
        "discard_fraction": counts["discard"] / total,
        "agreement_counts": {
            "{} -> {}".format(human, rule): count
            for (human, rule), count in sorted(agreement.items())
        },
        "review_examples": len(review_rows),
        "seed": SEED,
        "warning": "Thresholds are provisional; do not retrain until counts and rendered examples are approved.",
        "thumb_finding": "Thumb score did not separate human Open Palm and Fist; default policy records it as metadata only.",
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
