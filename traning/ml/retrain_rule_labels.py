"""Train a separate rule-label candidate and evaluate on human Nano labels."""

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .model import GestureClassifierModel
from .train_classifier import (
    INPUT_DIM,
    LABELS,
    load_rows,
    rows_to_arrays,
    seed_everything,
    train_fixed_epochs,
    train_with_validation,
)


def build_parser():
    parser = argparse.ArgumentParser(description="Retrain rule-labelled candidate.")
    parser.add_argument(
        "--data", type=Path, default=Path("data/gesture_dataset_rule_training.csv")
    )
    parser.add_argument(
        "--nano-test", type=Path, default=Path("data/jetson_validation_session.csv")
    )
    parser.add_argument(
        "--model-dir", type=Path, default=Path("models/rule_retrained")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/rule_retrained")
    )
    parser.add_argument("--epochs", type=int, default=100)
    return parser


def probabilities(model, features, device):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(features).to(device)), dim=1).cpu().numpy()


def metrics(targets, probabilities):
    predictions = probabilities.argmax(1)
    report = classification_report(
        targets,
        predictions,
        labels=range(3),
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=range(3)
        ).tolist(),
        "none_to_gesture_error_rate": float(np.mean(predictions[targets == 2] != 2)),
    }, predictions


def evaluate_state(state, features, targets, device):
    model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
    model.load_state_dict(state)
    probs = probabilities(model, features, device)
    result, predictions = metrics(targets, probs)
    return result, predictions, probs


def load_accepted_state(device):
    try:
        return torch.load(
            "models/gesture_classifier.pth", map_location=device, weights_only=True
        )
    except TypeError:
        return torch.load("models/gesture_classifier.pth", map_location=device)


def main():
    args = build_parser().parse_args()
    if args.nano_test.name == "fresh_test_session.csv":
        raise ValueError("fresh_test_session.csv is forbidden.")
    seed_everything()
    rows = load_rows(args.data)
    rows.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    sessions = sorted({int(row["session_id"]) for row in rows})
    labels_by_session = {
        session: {row["label"] for row in rows if int(row["session_id"]) == session}
        for session in sessions
    }
    eligible = [session for session in sessions if labels_by_session[session] == set(LABELS)]
    if len(eligible) < 2:
        raise ValueError("Need at least two all-class sessions: {}".format(eligible))
    features, targets = rows_to_arrays(rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = []
    best_epochs = []
    for held_out in eligible:
        train_index = np.asarray(
            [index for index, row in enumerate(rows) if int(row["session_id"]) != held_out]
        )
        validation_index = np.asarray(
            [index for index, row in enumerate(rows) if int(row["session_id"]) == held_out]
        )
        state, best_epoch = train_with_validation(
            features[train_index],
            targets[train_index],
            features[validation_index],
            targets[validation_index],
            device,
            args.epochs,
            64,
            True,
        )
        fold_metrics, _, _ = evaluate_state(
            state, features[validation_index], targets[validation_index], device
        )
        folds.append({"validation_session": held_out, "best_epoch": best_epoch, **fold_metrics})
        best_epochs.append(best_epoch)
        print(
            "Fold {}: accuracy={:.4f}, macro_f1={:.4f}, epoch={}".format(
                held_out,
                fold_metrics["accuracy"],
                fold_metrics["macro_f1"],
                best_epoch,
            )
        )
    selected_epochs = max(1, round(statistics.median(best_epochs)))
    final_state = train_fixed_epochs(
        features, targets, device, selected_epochs, 64, True
    )
    nano_rows = load_rows(args.nano_test)
    nano_features, nano_targets = rows_to_arrays(nano_rows)
    accepted_metrics, accepted_predictions, _ = evaluate_state(
        load_accepted_state(device), nano_features, nano_targets, device
    )
    candidate_metrics, candidate_predictions, candidate_probs = evaluate_state(
        final_state, nano_features, nano_targets, device
    )
    summary = {
        "seed": 42,
        "training_data": str(args.data),
        "nano_test": str(args.nano_test),
        "training_sessions": sessions,
        "loso_validation_sessions": eligible,
        "selected_epochs": selected_epochs,
        "loso": {
            "folds": folds,
            "accuracy_mean": float(statistics.mean(fold["accuracy"] for fold in folds)),
            "accuracy_std": float(statistics.pstdev(fold["accuracy"] for fold in folds)),
            "macro_f1_mean": float(statistics.mean(fold["macro_f1"] for fold in folds)),
            "macro_f1_std": float(statistics.pstdev(fold["macro_f1"] for fold in folds)),
        },
        "nano_human_labels_reporting_only": {
            "accepted_model": accepted_metrics,
            "rule_retrained_candidate": candidate_metrics,
            "delta_accuracy": candidate_metrics["accuracy"] - accepted_metrics["accuracy"],
            "delta_macro_f1": candidate_metrics["macro_f1"] - accepted_metrics["macro_f1"],
            "delta_none_to_gesture_error_rate": candidate_metrics["none_to_gesture_error_rate"] - accepted_metrics["none_to_gesture_error_rate"],
        },
        "accepted_model_unchanged": True,
    }
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(final_state, args.model_dir / "gesture_classifier.pth")
    metadata = {
        "labels": LABELS,
        "input_dim": INPUT_DIM,
        "seed": 42,
        "selected_epochs": selected_epochs,
        "training_sessions": sessions,
        "validation_sessions": eligible,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "label_source": "provisional rule labels; discard excluded",
    }
    (args.model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.output_dir / "nano_predictions.npz",
        targets=nano_targets,
        accepted_predictions=accepted_predictions,
        candidate_predictions=candidate_predictions,
        candidate_probabilities=candidate_probs,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
