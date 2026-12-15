import unittest

from unittest import mock

from ml.camera_capture import NativeGstCapture, csi_pipeline, open_capture


class CameraCaptureTest(unittest.TestCase):
    def test_csi_pipeline_uses_argus_and_requested_sensor(self) -> None:
        pipeline = csi_pipeline(sensor_id=1, framerate=21)

        self.assertIn("nvarguscamerasrc sensor-id=1", pipeline)
        self.assertIn("framerate=(fraction)21/1", pipeline)
        self.assertIn("appsink name=sink", pipeline)

    def test_csi_source_uses_native_gstreamer_capture(self) -> None:
        with mock.patch(
            "ml.camera_capture.NativeGstCapture", autospec=True
        ) as capture_type:
            capture = open_capture("csi", sensor_id=2)

        capture_type.assert_called_once_with(sensor_id=2)
        self.assertIs(capture, capture_type.return_value)

    def test_native_capture_exposes_opencv_compatible_methods(self) -> None:
        self.assertTrue(callable(NativeGstCapture.read))
        self.assertTrue(callable(NativeGstCapture.release))
        self.assertTrue(callable(NativeGstCapture.isOpened))


if __name__ == "__main__":
    unittest.main()
