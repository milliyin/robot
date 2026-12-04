import unittest

from gesture_classifier import classify_gesture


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


if __name__ == "__main__":
    unittest.main()
