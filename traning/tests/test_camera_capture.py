import unittest

from ml.camera_capture import csi_pipeline


class CameraCaptureTest(unittest.TestCase):
    def test_csi_pipeline_uses_argus_and_requested_sensor(self) -> None:
        pipeline = csi_pipeline(sensor_id=1, framerate=21)

        self.assertIn("nvarguscamerasrc sensor-id=1", pipeline)
        self.assertIn("framerate=(fraction)21/1", pipeline)
        self.assertIn("appsink", pipeline)


if __name__ == "__main__":
    unittest.main()
