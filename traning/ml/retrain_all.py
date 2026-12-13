"""Retrain and evaluate the audited dataset without tuning on viewed test data."""

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .model import GestureClassifierModel
from .train_classifier import (
    INPUT_DIM,
    LABELS,
    evaluate,
    load_rows,
    row_fingerprint,
    rows_to_arrays,
    seed_everything,
    train_fixed_epochs,
    train_with_validation,
)


def build_parser():
    parser = argparse.ArgumentParser(description="Retrain all audited training sessions.")
    parser.add_argument("--data", type=Path, default=Path("data/gesture_dataset_audited.csv"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test_session.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/audited"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/audited"))
    parser.add_argument("--epochs", type=int, default=100)
    return parser


def probabilities(model, features, device):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(features).to(device)), dim=1).cpu().numpy()


def metrics_from_probabilities(targets, probs):
    predictions = probs.argmax(1)
    report = classification_report(targets, predictions, labels=range(3), target_names=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(targets, predictions, labels=range(3)).tolist(),
        "none_to_gesture_error_rate": float(np.mean(predictions[targets == 2] != 2)),
    }, predictions


def main():
    args = build_parser().parse_args()
    if args.test_data.name == "fresh_test_session.csv":
        raise ValueError("fresh_test_session.csv is forbidden without final-eval authorization.")
    seed_everything()
    rows = load_rows(args.data)
    test_rows = load_rows(args.test_data)
    test_fingerprints = {row_fingerprint(row) for row in test_rows}
    training_rows = [row for row in rows if row_fingerprint(row) not in test_fingerprints]
    training_rows.sort(key=lambda row: (int(row["session_id"]), float(row["timestamp"])))
    sessions = sorted({int(row["session_id"]) for row in training_rows})
    session_labels = {session: {row["label"] for row in training_rows if int(row["session_id"]) == session} for session in sessions}
    eligible = [session for session in sessions if session_labels[session] == set(LABELS)]
    if len(eligible) < 2:
        raise ValueError("Need at least two all-class sessions for LOSO CV; found {}".format(eligible))
    features, targets = rows_to_arrays(training_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = []
    fold_predictions = {}
    best_epochs = []
    for validation_session in eligible:
        train_indices = np.asarray([index for index, row in enumerate(training_rows) if int(row["session_id"]) != validation_session])
        validation_indices = np.asarray([index for index, row in enumerate(training_rows) if int(row["session_id"]) == validation_session])
        state, best_epoch = train_with_validation(features[train_indices], targets[train_indices], features[validation_indices], targets[validation_indices], device, args.epochs, 64, True)
        model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
        model.load_state_dict(state)
        probs = probabilities(model, features[validation_indices], device)
        fold_metrics, predictions = metrics_from_probabilities(targets[validation_indices], probs)
        folds.append({"validation_session": validation_session, "best_epoch": best_epoch, **fold_metrics})
        fold_predictions[str(validation_session)] = {
            "indices": validation_indices.tolist(),
            "targets": targets[validation_indices].tolist(),
            "predictions": predictions.tolist(),
            "probabilities": probs.tolist(),
        }
        best_epochs.append(best_epoch)
        print("Fold {}: accuracy={:.4f}, macro_f1={:.4f}, epoch={}".format(validation_session, fold_metrics["accuracy"], fold_metrics["macro_f1"], best_epoch))
    selected_epochs = max(1, round(statistics.median(best_epochs)))
    state = train_fixed_epochs(features, targets, device, selected_epochs, 64, True)
    model = GestureClassifierModel(INPUT_DIM, len(LABELS)).to(device)
    model.load_state_dict(state)
    train_probs = probabilities(model, features, device)
    train_metrics, train_predictions = metrics_from_probabilities(targets, train_probs)
    test_features, test_targets = rows_to_arrays(test_rows)
    test_probs = probabilities(model, test_features, device)
    test_metrics, test_predictions = metrics_from_probabilities(test_targets, test_probs)
    current = json.loads((Path("results") / "metrics.json").read_text(encoding="utf-8"))
    before = {
        "accuracy": current["test"]["accuracy"],
        "macro_f1": current["test"]["classification_report"]["macro avg"]["f1-score"],
        "none_to_gesture_error_rate": 1.0 - current["test"]["classification_report"]["none"]["recall"],
    }
    summary = {
        "seed": 42,
        "data": str(args.data),
        "training_sessions": sessions,
        "eligible_loso_sessions": eligible,
        "selected_epochs": selected_epochs,
        "loso": {
            "folds": folds,
            "accuracy_mean": float(statistics.mean(fold["accuracy"] for fold in folds)),
            "accuracy_std": float(statistics.pstdev(fold["accuracy"] for fold in folds)),
            "macro_f1_mean": float(statistics.mean(fold["macro_f1"] for fold in folds)),
            "macro_f1_std": float(statistics.pstdev(fold["macro_f1"] for fold in folds)),
        },
        "train": train_metrics,
        "viewed_test_reporting_only": test_metrics,
        "before_current_model": before,
        "delta": {
            "accuracy": test_metrics["accuracy"] - before["accuracy"],
            "macro_f1": test_metrics["macro_f1"] - before["macro_f1"],
            "none_to_gesture_error_rate": test_metrics["none_to_gesture_error_rate"] - before["none_to_gesture_error_rate"],
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.model_dir / "gesture_classifier.pth")
    metadata = {
        "labels": LABELS,
        "input_dim": INPUT_DIM,
        "normalization": {
            "wrist_origin": 0,
            "scale_landmark_pair": [0, 9],
            "mirror_left": True,
        },
        "torch_version": torch.__version__,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "training_sessions": sessions,
        "loso_validation_sessions": eligible,
        "selected_epochs": selected_epochs,
        "source_data": str(args.data),
        "viewed_test_metrics": test_metrics,
    }
    (args.model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (args.output_dir / "retrain_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.output_dir / "predictions.npz",
        train_targets=targets,
        train_predictions=train_predictions,
        train_probabilities=train_probs,
        test_targets=test_targets,
        test_predictions=test_predictions,
        test_probabilities=test_probs,
        train_sessions=np.asarray([int(row["session_id"]) for row in training_rows]),
        test_sessions=np.asarray([int(row["session_id"]) for row in test_rows]),
    )
    (args.output_dir / "fold_predictions.json").write_text(json.dumps(fold_predictions), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
