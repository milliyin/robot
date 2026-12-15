import unittest

import numpy as np

from ml.jetson_confusion_matrix import none_binary


class JetsonConfusionMatrixTest(unittest.TestCase):
    def test_none_binary_matrix_groups_both_gestures(self):
        matrix = np.asarray([[10, 2, 3], [1, 8, 4], [5, 6, 20]])

        binary = none_binary(matrix)

        np.testing.assert_array_equal(binary, [[21, 7], [11, 20]])


if __name__ == "__main__":
    unittest.main()
