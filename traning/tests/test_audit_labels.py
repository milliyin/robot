import unittest

import numpy as np

from ml.audit_labels import geometric_label


FINGER_JOINTS = ((8, 6), (12, 10), (16, 14), (20, 18))


def make_hand(extended_count: int) -> np.ndarray:
    points = np.zeros((21, 3), dtype=np.float32)
    for finger_number, (tip_index, joint_index) in enumerate(FINGER_JOINTS):
        points[joint_index] = (0.0, 1.0, 0.0)
        points[tip_index] = (
            0.0,
            2.0 if finger_number < extended_count else 0.5,
            0.0,
        )
    return points


class AuditLabelsTest(unittest.TestCase):
    def test_matches_existing_rule_geometry(self) -> None:
        self.assertEqual(geometric_label(make_hand(4))[0], "Open Palm")
        self.assertEqual(geometric_label(make_hand(0))[0], "Fist")
        self.assertEqual(geometric_label(make_hand(2))[0], "none")


if __name__ == "__main__":
    unittest.main()
