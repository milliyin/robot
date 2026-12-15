import unittest

import numpy as np

from ml.rule_labeler import classify_state, label_features


class RuleLabelerTest(unittest.TestCase):
    def test_state_thresholds(self):
        self.assertEqual(classify_state(1.7, 1.3, 1.6), "E")
        self.assertEqual(classify_state(1.2, 1.3, 1.6), "C")
        self.assertEqual(classify_state(1.4, 1.3, 1.6), "B")

    def test_borderline_finger_discards_frame(self):
        points = np.zeros((21, 3), dtype=np.float64)
        points[5] = (0.0, 1.0, 0.0)
        points[9] = (0.0, 1.0, 0.0)
        points[13] = (0.0, 1.0, 0.0)
        points[17] = (0.0, 1.0, 0.0)
        points[8] = (0.0, 1.4, 0.0)
        points[12] = (0.0, 1.8, 0.0)
        points[16] = (0.0, 1.8, 0.0)
        points[20] = (0.0, 1.8, 0.0)
        points[4] = (1.0, 1.0, 0.0)

        label, _, _, states = label_features(points.reshape(-1), 1.3, 1.6, 0.5, 0.8)

        self.assertEqual(label, "discard")
        self.assertIn("B", states)

    def test_metadata_thumb_does_not_block_closed_fist(self):
        points = np.zeros((21, 3), dtype=np.float64)
        for tip, joint in ((8, 5), (12, 9), (16, 13), (20, 17)):
            points[joint] = (0.0, 1.0, 0.0)
            points[tip] = (0.0, 0.5, 0.0)
        points[5] = (0.0, 1.0, 0.0)
        points[17] = (1.0, 1.0, 0.0)
        points[4] = (0.0, 2.0, 0.0)

        label, _, _, states = label_features(
            points.reshape(-1), 1.4, 1.6, 0.5, 0.8, "metadata"
        )

        self.assertEqual(label, "Fist")
        self.assertEqual(len(states), 5)


if __name__ == "__main__":
    unittest.main()
