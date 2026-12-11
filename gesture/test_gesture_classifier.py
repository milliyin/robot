import unittest

from gesture_classifier import classify_gesture
from detection_cycle import DetectionCycle


FINGER_JOINTS = ((8, 6), (12, 10), (16, 14), (20, 18))


def make_hand(extended_count):
    points = [(0.0, 0.0, 0.0) for _ in range(21)]
    for finger_number, (tip_index, pip_index) in enumerate(FINGER_JOINTS):
        points[pip_index] = (0.0, 1.0, 0.0)
        tip_distance = 2.0 if finger_number < extended_count else 0.5
        points[tip_index] = (0.0, tip_distance, 0.0)
    return points


class GestureClassifierTest(unittest.TestCase):
    def test_classifies_supported_and_unknown_gestures(self):
        cases = [(4, "Open Palm"), (0, "Fist"), (2, "Unknown")]
        for extended_count, expected in cases:
            with self.subTest(extended_count=extended_count):
                self.assertEqual(classify_gesture(make_hand(extended_count)), expected)

    def test_rejects_invalid_landmark_count(self):
        with self.assertRaisesRegex(ValueError, "21 hand landmarks"):
            classify_gesture([])


class DetectionCycleTest(unittest.TestCase):
    def test_waits_before_first_detection(self):
        cycle = DetectionCycle(100.0)

        self.assertEqual(cycle.remaining_seconds(100.0), 10)
        self.assertFalse(cycle.update(109.9))
        self.assertEqual(cycle.mode, DetectionCycle.WAITING)
        self.assertTrue(cycle.update(110.0))
        self.assertEqual(cycle.mode, DetectionCycle.READY)

    def test_latches_first_gesture_and_waits_before_next(self):
        cycle = DetectionCycle(0.0)
        cycle.update(10.0)

        self.assertTrue(cycle.record("Fist", 11.0))
        self.assertEqual(cycle.detected_gesture, "Fist")
        self.assertFalse(cycle.record("Open Palm", 12.0))
        self.assertEqual(cycle.remaining_seconds(12.0), 9)
        self.assertFalse(cycle.update(20.9))
        self.assertTrue(cycle.update(21.0))
        self.assertEqual(cycle.mode, DetectionCycle.READY)
        self.assertIsNone(cycle.detected_gesture)

    def test_restarts_cooldown_after_robot_sequence_finishes(self):
        cycle = DetectionCycle(0.0)
        cycle.update(10.0)
        cycle.record("Open Palm", 11.0)

        cycle.restart_cooldown(25.0)

        self.assertEqual(cycle.remaining_seconds(25.0), 10)
        self.assertFalse(cycle.update(34.9))
        self.assertTrue(cycle.update(35.0))


if __name__ == "__main__":
    unittest.main()
