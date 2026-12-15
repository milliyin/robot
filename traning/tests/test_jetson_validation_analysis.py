import unittest

import numpy as np
from pathlib import Path

from ml.jetson_validation_analysis import (
    build_parser,
    threshold_metrics,
    threshold_predictions,
)


class JetsonValidationAnalysisTest(unittest.TestCase):
    def test_accepts_separate_candidate_model(self):
        args = build_parser().parse_args(
            ["--model", "models/candidate.pth", "--metadata", "models/candidate.json"]
        )

        self.assertEqual(args.model, Path("models/candidate.pth"))
        self.assertEqual(args.metadata, Path("models/candidate.json"))

    def test_threshold_converts_low_confidence_to_none(self):
        probabilities = np.asarray(
            [[0.60, 0.20, 0.20], [0.45, 0.40, 0.15], [0.10, 0.10, 0.80]]
        )

        predictions = threshold_predictions(probabilities, 0.50)

        np.testing.assert_array_equal(predictions, [0, 2, 2])

    def test_threshold_metrics_report_gesture_and_none_recall(self):
        targets = np.asarray([0, 1, 2, 2])
        probabilities = np.asarray(
            [
                [0.90, 0.05, 0.05],
                [0.10, 0.80, 0.10],
                [0.60, 0.10, 0.30],
                [0.10, 0.10, 0.80],
            ]
        )

        metrics = threshold_metrics(targets, probabilities, 0.70)

        self.assertEqual(metrics["gesture_exact_recall"], 1.0)
        self.assertEqual(metrics["none_recall"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
