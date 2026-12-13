"""Propose landmark-label corrections without modifying source datasets."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .train_classifier import LANDMARK_COLUMNS, load_rows


FINGER_JOINTS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}
EXTENSION_RATIO = 1.12


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dry-run gesture label audit.")
    parser.add_argument("--data", type=Path, default=Path("data/gesture_dataset.csv"))
    parser.add_argument("--sessions", type=int, nargs="+", default=[1, 2, 6, 7])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/label_audit_proposals.csv"),
    )
    return parser


def points_from_row(row: dict) -> np.ndarray:
    values = np.asarray(
        [float(row[column]) for column in LANDMARK_COLUMNS], dtype=np.float32
    )
    return values.reshape(21, 3)


def geometric_label(points: np.ndarray) -> Tuple[str, Dict[str, float]]:
    """Apply the unchanged non-thumb finger-distance rule with evidence."""
    wrist = points[0, :2]
    ratios = {}
    extended = 0
    for name, (tip_index, joint_index) in FINGER_JOINTS.items():
        tip_distance = float(np.linalg.norm(points[tip_index, :2] - wrist))
        joint_distance = float(np.linalg.norm(points[joint_index, :2] - wrist))
        ratio = tip_distance / joint_distance if joint_distance > 1e-8 else 0.0
        ratios[name] = ratio
        if ratio > EXTENSION_RATIO:
            extended += 1
    if extended == 4:
        return "Open Palm", ratios
    if extended == 0:
        return "Fist", ratios
    return "none", ratios


def audit(rows: Sequence[dict], sessions: Sequence[int]) -> List[dict]:
    """Return dry-run proposals for requested sessions."""
    requested = set(sessions)
    proposals = []
    for csv_row_index, row in enumerate(rows, start=2):
        session = int(row["session_id"])
        if session not in requested:
            continue
        proposed, ratios = geometric_label(points_from_row(row))
        if proposed == row["label"]:
            continue
        extended = [name for name, ratio in ratios.items() if ratio > EXTENSION_RATIO]
        proposals.append(
            {
                "csv_row": csv_row_index,
                "session_id": session,
                "timestamp": row["timestamp"],
                "handedness": row["handedness"],
                "current_label": row["label"],
                "proposed_label": proposed,
                "extended_non_thumb_count": len(extended),
                "extended_fingers": ";".join(extended),
                "index_ratio": ratios["index"],
                "middle_ratio": ratios["middle"],
                "ring_ratio": ratios["ring"],
                "pinky_ratio": ratios["pinky"],
                "reason": (
                    "all four non-thumb fingers exceed ratio 1.12"
                    if proposed == "Open Palm"
                    else "no non-thumb finger exceeds ratio 1.12"
                    if proposed == "Fist"
                    else "one to three non-thumb fingers exceed ratio 1.12"
                ),
            }
        )
    return proposals


def main() -> int:
    args = build_parser().parse_args()
    if args.data.name == "fresh_test_session.csv":
        raise ValueError("fresh_test_session.csv must not be read before authorization.")
    rows = load_rows(args.data)
    proposals = audit(rows, args.sessions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if proposals:
        with args.output.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(proposals[0]))
            writer.writeheader()
            writer.writerows(proposals)
    else:
        args.output.write_text("", encoding="utf-8")

    current_counts = defaultdict(Counter)
    selected_rows = defaultdict(int)
    for row in rows:
        session = int(row["session_id"])
        if session in set(args.sessions):
            current_counts[session][row["label"]] += 1
            selected_rows[session] += 1
    proposal_counts = defaultdict(Counter)
    for proposal in proposals:
        proposal_counts[proposal["session_id"]][
            "{} -> {}".format(
                proposal["current_label"], proposal["proposed_label"]
            )
        ] += 1

    print("DRY RUN ONLY: no dataset was modified.")
    for session in args.sessions:
        print(
            "Session {}: rows={}, labels={}, proposals={}".format(
                session,
                selected_rows[session],
                dict(current_counts[session]),
                sum(proposal_counts[session].values()),
            )
        )
        for transition, count in sorted(proposal_counts[session].items()):
            print("  {}: {}".format(transition, count))
    print("Total proposals:", len(proposals))
    print("Proposal file:", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
