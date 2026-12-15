import unittest

from ml.jetson_pipeline_benchmark import build_parser


class JetsonPipelineCliTest(unittest.TestCase):
    def test_supports_onnx_and_fixed_frame_count(self):
        args = build_parser().parse_args(
            [
                "--backend",
                "onnx",
                "--video",
                "input.avi",
                "--max-frames",
                "600",
                "--output",
                "result.json",
            ]
        )

        self.assertEqual(args.backend, "onnx")
        self.assertEqual(args.max_frames, 600)


if __name__ == "__main__":
    unittest.main()
