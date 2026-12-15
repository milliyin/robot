import unittest

import numpy as np

from ml.relabel_extended_open_hands import is_fully_extended


class RelabelExtendedOpenHandsTest(unittest.TestCase):
    def test_requires_all_five_extension_checks(self):
        points = np.zeros((21, 3), dtype=np.float32)
        for tip, joint in ((4, 3), (8, 6), (12, 10), (16, 14), (20, 18)):
            points[joint] = (0.0, 1.0, 0.0)
            points[tip] = (0.0, 2.0, 0.0)
        row = {
            "handedness": "Right",
            **{
                "{}{}".format(axis, index): str(points[index, coordinate])
                for index in range(21)
                for coordinate, axis in enumerate(("x", "y", "z"))
            },
        }

        self.assertTrue(is_fully_extended(row)[0])
        row["y4"] = "0.5"
        self.assertFalse(is_fully_extended(row)[0])


if __name__ == "__main__":
    unittest.main()
