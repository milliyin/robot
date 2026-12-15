"""Create a rule-labelled training copy while excluding ambiguous frames."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .collect_dataset import CSV_COLUMNS
from .preprocessing import normalize
from .rule_labeler import label_features, raw_points
from .train_classifier import load_rows


TRAINING_SESSIONS = {1, 2, 6, 7}


def build_parser():
    parser = argparse.ArgumentParser(description="Prepare rule-labelled training copy.")
    parser.add_argument("--data", type=Path, default=Path("data/gesture_dataset.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/gesture_dataset_rule_training.csv")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("results/rule_retrained/training_copy_summary.json")
    )
    parser.add_argument("--finger-low", type=float, default=1.4)
    parser.add_argument("--finger-high", type=float, default=1.6)
    return parser


def main():
    args = build_parser().parse_args()
    rows = load_rows(args.data)
    kept = []
    discarded = []
    transitions = Counter()
    counts = defaultdict(Counter)
    for csv_row, row in enumerate(rows, start=2):
        session = int(row["session_id"])
        if session not in TRAINING_SESSIONS:
            continue
        features = normalize(raw_points(row), row["handedness"])
        rule_label, _, _, states = label_features(
            features,
            args.finger_low,
            args.finger_high,
            0.5,
            0.8,
            "metadata",
        )
        transitions[(session, row["label"], rule_label)] += 1
        if rule_label == "discard":
            discarded.append(
                {
                    "csv_row": csv_row,
                    "session_id": session,
                    "human_label": row["label"],
                    "finger_states": "".join(states),
                }
            )
            continue
        copied = dict(row)
        copied["label"] = rule_label
        kept.append(copied)
        counts[session][rule_label] += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(kept)
    summary = {
        "source": str(args.data),
        "output": str(args.output),
        "source_modified": False,
        "sessions": sorted(TRAINING_SESSIONS),
        "finger_low": args.finger_low,
        "finger_high": args.finger_high,
        "thumb_policy": "metadata",
        "kept_rows": len(kept),
        "discarded_rows": len(discarded),
        "counts_by_session": {
            str(session): dict(counts[session]) for session in sorted(counts)
        },
        "all_class_sessions": [
            session
            for session in sorted(counts)
            if set(counts[session]) == {"Open Palm", "Fist", "none"}
        ],
        "transition_counts": [
            {
                "session": session,
                "human_label": human,
                "rule_label": rule,
                "rows": count,
            }
            for (session, human, rule), count in sorted(transitions.items())
        ],
        "discarded_examples": discarded[:100],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if len(summary["all_class_sessions"]) < 2:
        raise ValueError(
            "Rule-labelled copy has fewer than two all-class sessions: {}".format(
                summary["all_class_sessions"]
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
