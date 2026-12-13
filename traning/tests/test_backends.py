import csv
import unittest
from pathlib import Path

from ml.ml_classifier import MLClassifier
from ml.onnx_classifier import OnnxClassifier
from ml.smoothing import GestureSmoother
from ml.train_classifier import LANDMARK_COLUMNS


ROOT = Path(__file__).resolve().parents[1]


def load_sample():
    with (ROOT / "data" / "test_session.csv").open(encoding="utf-8") as csv_file:
        row = next(csv.DictReader(csv_file))
    values = [float(row[column]) for column in LANDMARK_COLUMNS]
    points = [values[index : index + 3] for index in range(0, len(values), 3)]
    return row, points


class BackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.row, cls.points = load_sample()

    def test_pytorch_and_onnx_return_compatible_labels(self) -> None:
        pytorch = MLClassifier()
        onnx = OnnxClassifier()

        pytorch_label = pytorch(self.points, self.row["handedness"])
        onnx_label = onnx(self.points, self.row["handedness"])

        self.assertEqual(pytorch_label, onnx_label)
        self.assertIn(pytorch_label, {"Open Palm", "Fist", "Unknown"})
        self.assertGreaterEqual(pytorch.get_confidence(), 0.0)
        self.assertLessEqual(pytorch.get_confidence(), 1.0)
        self.assertAlmostEqual(
            pytorch.get_confidence(), onnx.get_confidence(), places=5
        )

    def test_smoothing_threshold_vote_and_hand_loss(self) -> None:
        smoother = GestureSmoother(0.8, window_size=3, hand_lost_frames=2)

        self.assertEqual(smoother.update("Open Palm", 0.4), "Unknown")
        self.assertEqual(smoother.update("Open Palm", 0.9), "Unknown")
        self.assertEqual(smoother.update("Open Palm", 0.9), "Open Palm")
        self.assertEqual(smoother.hand_lost(), "Open Palm")
        self.assertEqual(smoother.hand_lost(), "Unknown")


if __name__ == "__main__":
    unittest.main()
