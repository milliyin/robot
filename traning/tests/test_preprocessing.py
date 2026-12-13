import unittest

import numpy as np

from ml.preprocessing import normalize


def make_landmarks() -> np.ndarray:
    values = np.arange(63, dtype=np.float32).reshape(21, 3)
    values[:, 0] *= 0.01
    values[:, 1] *= 0.02
    values[:, 2] *= -0.005
    return values


class NormalizeTest(unittest.TestCase):
    def test_output_shape_dtype_and_wrist_origin(self) -> None:
        normalized = normalize(make_landmarks())

        self.assertEqual(normalized.shape, (63,))
        self.assertEqual(normalized.dtype, np.float32)
        np.testing.assert_array_equal(normalized[:3], np.zeros(3, dtype=np.float32))

    def test_translation_and_scale_invariance(self) -> None:
        landmarks = make_landmarks()
        transformed = landmarks * 3.5 + np.array([4.0, -2.0, 8.0], dtype=np.float32)

        np.testing.assert_allclose(
            normalize(landmarks), normalize(transformed), rtol=1e-5, atol=1e-6
        )

    def test_left_and_right_mirror_consistency(self) -> None:
        right = make_landmarks()
        left = right.copy()
        left[:, 0] = 2.0 * right[0, 0] - right[:, 0]

        np.testing.assert_allclose(
            normalize(right, handedness="Right"),
            normalize(left, handedness="Left"),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_rejects_zero_scale(self) -> None:
        landmarks = make_landmarks()
        landmarks[9] = landmarks[0]

        with self.assertRaisesRegex(ValueError, "zero wrist-to-MCP distance"):
            normalize(landmarks)


if __name__ == "__main__":
    unittest.main()
