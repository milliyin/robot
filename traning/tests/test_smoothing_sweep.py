import unittest

from ml.smoothing_sweep import build_parser, calculate_metrics, smooth_predictions


class SmoothingSweepTest(unittest.TestCase):
    def test_augmentation_can_be_disabled_for_candidate_replay(self) -> None:
        args = build_parser().parse_args(["--augment-mode", "off"])

        self.assertEqual(args.augment_mode, "off")

    def test_calculates_safety_rates(self) -> None:
        targets = ["Unknown", "Unknown", "Open Palm", "Fist"]
        predictions = ["Unknown", "Fist", "Unknown", "Fist"]

        metrics = calculate_metrics(targets, predictions)

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["none_to_gesture_false_trigger_rate"], 0.5)
        self.assertEqual(metrics["gesture_to_none_miss_rate"], 0.5)

    def test_window_adds_unknown_warmup_frames(self) -> None:
        predictions = smooth_predictions(
            ["Open Palm", "Open Palm", "Open Palm"],
            [0.9, 0.9, 0.9],
            threshold=0.8,
            window_size=3,
        )

        self.assertEqual(predictions, ["Unknown", "Unknown", "Open Palm"])


if __name__ == "__main__":
    unittest.main()
