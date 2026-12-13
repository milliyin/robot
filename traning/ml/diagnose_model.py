"""Diagnose dataset balance and current model errors by recording session."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .model import GestureClassifierModel
from .train_classifier import LABELS, evaluate, load_rows, rows_to_arrays, seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diagnose the current gesture model.")
    parser.add_argument("--data", type=Path, default=Path("data/gesture_dataset.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/gesture_classifier.pth"))
    parser.add_argument("--metadata", type=Path, default=Path("models/metadata.json"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    seed_everything()
    rows = load_rows(args.data)
    features, targets = rows_to_arrays(rows)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    model = GestureClassifierModel(metadata["input_dim"], len(metadata["labels"]))
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.eval()

    counts = defaultdict(Counter)
    handedness_counts = defaultdict(Counter)
    for row in rows:
        session_id = int(row["session_id"])
        counts[session_id][row["label"]] += 1
        handedness_counts[session_id][row["handedness"]] += 1

    print("PER-SESSION COUNTS")
    for session_id in sorted(counts):
        label_text = ", ".join(f"{label}={counts[session_id][label]}" for label in LABELS)
        hand_text = ", ".join(
            f"{hand}={count}" for hand, count in sorted(handedness_counts[session_id].items())
        )
        print(f"session {session_id}: {label_text}; {hand_text}")

    print("\nPER-SESSION CURRENT MODEL METRICS")
    session_metrics = {}
    for session_id in sorted(counts):
        indices = np.array(
            [index for index, row in enumerate(rows) if int(row["session_id"]) == session_id]
        )
        metrics = evaluate(model, features[indices], targets[indices], torch.device("cpu"))
        macro_f1 = metrics["classification_report"]["macro avg"]["f1-score"]
        session_metrics[session_id] = metrics["accuracy"]
        print(
            f"session {session_id}: accuracy={metrics['accuracy']:.6f}, "
            f"macro_f1={macro_f1:.6f}"
        )
    worst_accuracy = min(session_metrics.values())
    worst_sessions = [
        session_id for session_id, accuracy in session_metrics.items() if accuracy == worst_accuracy
    ]
    print(f"Worst session(s): {worst_sessions} at accuracy={worst_accuracy:.6f}")

    print("\nNORMALIZED FEATURE STATISTICS")
    for label_index, label in enumerate(LABELS):
        class_features = features[targets == label_index]
        per_feature_means = class_features.mean(axis=0)
        per_feature_stds = class_features.std(axis=0)
        print(
            f"{label}: samples={len(class_features)}, overall_mean={class_features.mean():.6f}, "
            f"overall_std={class_features.std():.6f}, "
            f"mean_feature_mean={per_feature_means.mean():.6f}, "
            f"mean_feature_std={per_feature_stds.mean():.6f}"
        )

    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(features)), dim=1).numpy()
    none_index = LABELS.index("none")
    open_palm_index = LABELS.index("Open Palm")
    candidates = [
        (probabilities[index, open_palm_index], index)
        for index, target in enumerate(targets)
        if target == none_index
    ]
    candidates.sort(reverse=True)
    print("\n20 NONE SAMPLES MOST CONFIDENTLY PREDICTED AS OPEN PALM")
    for rank, (confidence, index) in enumerate(candidates[:20], start=1):
        predicted_label = LABELS[int(probabilities[index].argmax())]
        print(
            f"{rank:02d}: session={rows[index]['session_id']}, row_index={index + 2}, "
            f"open_palm_confidence={confidence:.6f}, predicted={predicted_label}, "
            f"handedness={rows[index]['handedness']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
