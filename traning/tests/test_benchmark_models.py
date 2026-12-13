import unittest

from ml.benchmark_models import aggregate_pipeline, evaluate_scopes


class BenchmarkModelsTest(unittest.TestCase):
    def test_reports_three_class_and_gesture_only_scopes(self) -> None:
        rows = [
            {"label": "Open Palm"},
            {"label": "Fist"},
            {"label": "none"},
        ]

        metrics = evaluate_scopes(rows, ["Open Palm", "Fist", "Open Palm"])

        self.assertEqual(metrics["gestures_only"]["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["3class"]["accuracy"], 2.0 / 3.0)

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
