import unittest

from ml.benchmark_models import (
    aggregate_pipeline,
    build_parser,
    classification_metrics,
    environment_info,
    evaluate_scopes,
    process_rss_mb,
    total_ram_gb,
)


class BenchmarkModelsTest(unittest.TestCase):
    def test_environment_handles_missing_mediapipe_version(self) -> None:
        had_version = hasattr(__import__("mediapipe"), "__version__")
        environment = environment_info()

        self.assertIn("mediapipe_version", environment)
        if not had_version:
            self.assertEqual(environment["mediapipe_version"], "unknown")

    def test_ram_helpers_return_positive_values_without_psutil_requirement(self) -> None:
        self.assertGreater(total_ram_gb(), 0.0)
        self.assertGreater(process_rss_mb(), 0.0)

    def test_defaults_preserve_all_laptop_backends(self) -> None:
        args = build_parser().parse_args([])

        self.assertEqual(args.backends, ["rule_based", "pytorch", "onnx"])
        self.assertEqual(args.device, "laptop")

    def test_accepts_jetson_pytorch_only(self) -> None:
        args = build_parser().parse_args(
            ["--backends", "rule_based", "pytorch", "--device", "jetson"]
        )

        self.assertEqual(args.backends, ["rule_based", "pytorch"])
        self.assertEqual(args.device, "jetson")

    def test_reports_three_class_and_gesture_only_scopes(self) -> None:
        rows = [
            {"label": "Open Palm"},
            {"label": "Fist"},
            {"label": "none"},
        ]

        metrics = evaluate_scopes(rows, ["Open Palm", "Fist", "Open Palm"])

        self.assertEqual(metrics["gestures_only"]["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["3class"]["accuracy"], 2.0 / 3.0)

    def test_lightweight_classification_metrics(self) -> None:
        metrics = classification_metrics(
            ["Open Palm", "Open Palm", "Fist", "Unknown"],
            ["Open Palm", "Fist", "Fist", "Open Palm"],
            ["Open Palm", "Fist", "Unknown"],
        )

        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["classification_report"]["Open Palm"]["support"], 2.0)
        self.assertAlmostEqual(
            metrics["classification_report"]["Open Palm"]["precision"], 0.5
        )
        self.assertAlmostEqual(
            metrics["classification_report"]["Fist"]["recall"], 1.0
        )
        self.assertIn("macro avg", metrics["classification_report"])

    def test_aggregates_pipeline_mean_and_std(self) -> None:
        result = aggregate_pipeline(
            [
                {
                    "mediapipe_latency_ms_mean": 10.0,
                    "pipeline_latency_ms_mean": 20.0,
                    "fps": 30.0,
                },
                {
                    "mediapipe_latency_ms_mean": 12.0,
                    "pipeline_latency_ms_mean": 24.0,
                    "fps": 28.0,
                },
            ]
        )

        self.assertEqual(result["mediapipe_latency_ms_mean"], 11.0)
        self.assertEqual(result["mediapipe_latency_ms_std"], 1.0)
        self.assertEqual(result["pipeline_latency_ms_mean"], 22.0)
        self.assertEqual(result["pipeline_latency_ms_std"], 2.0)
        self.assertEqual(result["fps"], 29.0)
        self.assertEqual(result["fps_std"], 1.0)


if __name__ == "__main__":
    unittest.main()
