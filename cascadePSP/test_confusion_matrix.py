import unittest

import numpy as np

from util.confusion_matrix import build_multiclass_confusion_matrix


class MulticlassConfusionMatrixTests(unittest.TestCase):
    def test_resolves_binary_outputs_into_four_classes(self):
        probabilities = {
            "Brush": np.array([[0.8, 0.8, 0.1, 0.2, 0.51]]),
            "Burr": np.array([[0.2, 0.9, 0.2, 0.1, 0.2]]),
            "Cast": np.array([[0.1, 0.1, 0.7, 0.49, 0.3]]),
        }
        targets = {
            "Brush": np.array([[1, 1, 0, 0, 0]]),
            "Burr": np.array([[0, 0, 1, 0, 0]]),
            "Cast": np.array([[0, 0, 0, 1, 0]]),
        }

        matrix = build_multiclass_confusion_matrix(probabilities, targets)

        np.testing.assert_array_equal(
            matrix,
            [[0, 1, 0, 0],
             [0, 1, 1, 0],
             [0, 0, 0, 1],
             [1, 0, 0, 0]],
        )

    def test_rejects_overlapping_ground_truth_masks(self):
        probabilities = {
            name: np.zeros((1, 1), dtype=np.float32)
            for name in ("Brush", "Burr", "Cast")
        }
        targets = {
            "Brush": np.array([[1]]),
            "Burr": np.array([[1]]),
            "Cast": np.array([[0]]),
        }

        with self.assertRaisesRegex(ValueError, "overlap"):
            build_multiclass_confusion_matrix(probabilities, targets)


if __name__ == "__main__":
    unittest.main()
