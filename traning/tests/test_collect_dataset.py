import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ml.collect_dataset import (
    append_sample,
    build_parser,
    next_session_id,
    print_summary,
    read_rows,
)


LANDMARKS = [(float(index), float(index + 1), float(index + 2)) for index in range(21)]


class CollectDatasetTest(unittest.TestCase):
    def test_camera_source_defaults_to_usb_and_accepts_csi(self) -> None:
        defaults = build_parser().parse_args([])
        csi = build_parser().parse_args(
            ["--camera-source", "csi", "--sensor-id", "2"]
        )

        self.assertEqual(defaults.camera_source, "usb")
        self.assertEqual(csi.camera_source, "csi")
        self.assertEqual(csi.sensor_id, 2)

    def test_appends_samples_and_advances_session(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "gesture_dataset.csv"

            append_sample(path, 1, "Open Palm", "Right", 1.0, LANDMARKS)
            append_sample(path, 2, "Fist", "Left", 2.0, LANDMARKS)

            rows = list(read_rows(path))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["label"], "Open Palm")
            self.assertEqual(rows[1]["label"], "Fist")
            self.assertEqual(next_session_id(path), 3)

    def test_summary_groups_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "gesture_dataset.csv"
            append_sample(path, 1, "none", "Left", 1.0, LANDMARKS)
            append_sample(path, 1, "none", "Left", 2.0, LANDMARKS)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                print_summary(path)

            self.assertIn("1,none,Left,2", output.getvalue())


if __name__ == "__main__":
    unittest.main()
