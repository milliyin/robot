"""Create a stratified, rendered review sample from dry-run relabel proposals."""

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from .preprocessing import normalize
from .train_classifier import LANDMARK_COLUMNS, load_rows


SEED = 42
VIEWED_TEST_SESSIONS = {3, 4}
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create label-audit review samples.")
    parser.add_argument(
        "--data", type=Path, default=Path("data/gesture_dataset.csv")
    )
    parser.add_argument(
        "--proposals",
        type=Path,
        default=Path("results/label_audit_proposals.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/label_audit/review"),
    )
    parser.add_argument("--per-group", type=int, default=25)
    return parser


def points_from_row(row: dict) -> np.ndarray:
    values = np.asarray(
        [float(row[column]) for column in LANDMARK_COLUMNS], dtype=np.float32
    )
    return values.reshape(21, 3)


def stratified_sample(
    proposals: Sequence[dict], per_group: int, seed: int = SEED
) -> Tuple[List[dict], Dict[Tuple[int, str, str], int]]:
    """Sample deterministically within each session/transition group."""
    if per_group <= 0:
        raise ValueError("per_group must be positive.")
    groups = defaultdict(list)
    for proposal in proposals:
        session = int(proposal["session_id"])
        if session in VIEWED_TEST_SESSIONS:
            raise ValueError(
                "Viewed test sessions 3 and 4 must never appear in relabel proposals."
            )
        key = (session, proposal["current_label"], proposal["proposed_label"])
        groups[key].append(proposal)
    rng = random.Random(seed)
    selected = []
    populations = {}
    for key in sorted(groups):
        candidates = list(groups[key])
        populations[key] = len(candidates)
        rng.shuffle(candidates)
        selected.extend(candidates[: min(per_group, len(candidates))])
    selected.sort(
        key=lambda item: (
            int(item["session_id"]),
            item["current_label"],
            item["proposed_label"],
            int(item["csv_row"]),
        )
    )
    return selected, populations


def render(row: dict, proposal: dict, path: Path) -> None:
    points = normalize(points_from_row(row), row["handedness"]).reshape(21, 3)
    figure, axis = plt.subplots(figsize=(5, 5))
    for start, end in CONNECTIONS:
        axis.plot(
            [points[start, 0], points[end, 0]],
            [-points[start, 1], -points[end, 1]],
            color="#0072B2",
            linewidth=2,
        )
    axis.scatter(points[:, 0], -points[:, 1], color="#D55E00", s=25)
    for index, point in enumerate(points):
        axis.text(point[0], -point[1], str(index), fontsize=6)
    axis.set_title(
        "Session {session}, CSV row {row}\n{old} -> {new}; hand={hand}".format(
            session=proposal["session_id"],
            row=proposal["csv_row"],
            old=proposal["current_label"],
            new=proposal["proposed_label"],
            hand=row["handedness"],
        )
    )
    axis.set_xlabel("Normalized x")
    axis.set_ylabel("Normalized -y")
    axis.axis("equal")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def exclusion_options(proposals: Sequence[dict]) -> List[dict]:
    """Report optional exclusions without changing or relabeling any row."""
    transition_counts = Counter(
        (proposal["current_label"], proposal["proposed_label"])
        for proposal in proposals
    )
    none_to_fist = transition_counts[("none", "Fist")]
    none_to_gesture = sum(
        count
        for (old, new), count in transition_counts.items()
        if old == "none" and new in ("Open Palm", "Fist")
    )
    gesture_to_none = sum(
        count
        for (old, new), count in transition_counts.items()
        if old in ("Open Palm", "Fist") and new == "none"
    )
    return [
        {
            "option": "exclude_none_to_fist",
            "rows": none_to_fist,
            "description": "Loose fists/claw hands remain labeled none but are excluded from training.",
            "default": "off",
        },
        {
            "option": "exclude_all_none_to_gesture",
            "rows": none_to_gesture,
            "description": "All none rows geometrically resembling Open Palm or Fist are excluded.",
            "default": "off",
        },
        {
            "option": "exclude_gesture_to_none",
            "rows": gesture_to_none,
            "description": "Gesture-labelled transition/partial poses are excluded instead of relabeled.",
            "default": "off",
        },
        {
            "option": "exclude_all_proposals",
            "rows": len(proposals),
            "description": "Every rule-disagreement proposal is excluded from training.",
            "default": "off",
        },
    ]


def main() -> int:
    args = build_parser().parse_args()
    if args.data.name == "fresh_test_session.csv":
        raise ValueError("fresh_test_session.csv must not be read before authorization.")
    rows = load_rows(args.data)
    rows_by_csv_row = {index: row for index, row in enumerate(rows, start=2)}
    with args.proposals.open("r", newline="", encoding="utf-8") as proposal_file:
        proposals = list(csv.DictReader(proposal_file))
    selected, populations = stratified_sample(proposals, args.per_group)

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    review_rows = []
    for proposal in selected:
        csv_row = int(proposal["csv_row"])
        row = rows_by_csv_row[csv_row]
        filename = "s{session}_row{row}_{old}_to_{new}.png".format(
            session=proposal["session_id"],
            row=csv_row,
            old=proposal["current_label"].replace(" ", "_"),
            new=proposal["proposed_label"].replace(" ", "_"),
        )
        render(row, proposal, args.output_dir / filename)
        review_rows.append(
            {
                "session": proposal["session_id"],
                "row": csv_row,
                "old": proposal["current_label"],
                "new": proposal["proposed_label"],
                "decision": "",
            }
        )

    review_path = args.output_dir / "review.csv"
    with review_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=["session", "row", "old", "new", "decision"]
        )
        writer.writeheader()
        writer.writerows(review_rows)

    group_rows = []
    for key in sorted(populations):
        group_rows.append(
            {
                "session": key[0],
                "old": key[1],
                "new": key[2],
                "proposal_population": populations[key],
                "review_sample": min(args.per_group, populations[key]),
            }
        )
    with (args.output_dir / "group_counts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(group_rows[0]))
        writer.writeheader()
        writer.writerows(group_rows)

    options = exclusion_options(proposals)
    with (args.output_dir / "exclusion_options.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(options[0]))
        writer.writeheader()
        writer.writerows(options)
    (args.output_dir / "summary.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "source_proposals": len(proposals),
                "review_rows": len(review_rows),
                "groups": group_rows,
                "exclusion_options": options,
                "viewed_test_sessions_excluded": [3, 4],
                "none_to_fist_default_action": "keep label none; do not relabel",
                "datasets_modified": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Created {} review rows across {} groups.".format(len(review_rows), len(group_rows)))
    print("Review CSV:", review_path)
    print("No dataset was modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
