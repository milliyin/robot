"""Apply approved audit groups to a copied dataset only."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description="Apply approved label groups to a copy.")
    parser.add_argument("--source", type=Path, default=Path("data/gesture_dataset.csv"))
    parser.add_argument("--proposals", type=Path, default=Path("results/label_audit_proposals.csv"))
    parser.add_argument("--review", type=Path, default=Path("results/label_audit/review/review.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/gesture_dataset_audited.csv"))
    parser.add_argument("--summary", type=Path, default=Path("results/label_audit/applied_groups.json"))
    return parser


def main():
    args = build_parser().parse_args()
    if args.source.name == "fresh_test_session.csv":
        raise ValueError("fresh_test_session.csv is forbidden.")
    with args.review.open(newline="", encoding="utf-8") as source:
        review_rows = list(csv.DictReader(source))
    invalid = [row for row in review_rows if row["decision"] not in ("keep", "change")]
    if invalid:
        raise ValueError("Every review decision must be keep or change.")
    grouped = {}
    for row in review_rows:
        key = (row["session"], row["old"], row["new"])
        grouped.setdefault(key, set()).add(row["decision"])
    mixed = {key: values for key, values in grouped.items() if len(values) != 1}
    if mixed:
        raise ValueError("Mixed decisions require manual resolution: {}".format(mixed))
    approved = {key for key, values in grouped.items() if values == {"change"}}
    approved = {key for key in approved if not (key[1] == "none" and key[2] == "Fist")}

    with args.proposals.open(newline="", encoding="utf-8") as source:
        proposals = list(csv.DictReader(source))
    changes = {}
    applied_counts = Counter()
    for proposal in proposals:
        key = (proposal["session_id"], proposal["current_label"], proposal["proposed_label"])
        if key in approved:
            csv_row = int(proposal["csv_row"])
            changes[csv_row] = proposal["proposed_label"]
            applied_counts[key] += 1

    with args.source.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        rows = list(reader)
    before = Counter(row["label"] for row in rows)
    for csv_row, row in enumerate(rows, start=2):
        if csv_row in changes:
            row["label"] = changes[csv_row]
    after = Counter(row["label"] for row in rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "source": str(args.source),
        "output": str(args.output),
        "source_modified": False,
        "total_rows": len(rows),
        "applied_rows": len(changes),
        "before_counts": dict(before),
        "after_counts": dict(after),
        "applied_groups": [
            {"session": key[0], "old": key[1], "new": key[2], "rows": count}
            for key, count in sorted(applied_counts.items())
        ],
        "protected_groups": ["none -> Fist"],
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
