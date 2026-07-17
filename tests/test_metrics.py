import unittest

import numpy as np

from utils.LISA_4C.metrics import (
    compute_binary_metrics,
    mask_from_logits,
    merge_counts,
    summarize_classes,
)


class MetricsTest(unittest.TestCase):
    def test_sam_logits_use_zero_threshold(self):
        logits = np.array([-0.1, 0.0, 0.1])
        np.testing.assert_array_equal(mask_from_logits(logits), [False, False, True])

    def test_ignore_mask_excludes_padded_pixels(self):
        prediction = np.array([[1, 1], [0, 1]], dtype=bool)
        target = np.array([[1, 0], [0, 0]], dtype=bool)
        valid = np.array([[1, 0], [1, 0]], dtype=bool)

        result = compute_binary_metrics(prediction, target, valid_mask=valid)

        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["tn"], 1)
        self.assertEqual(result["iou"], 1.0)

    def test_zero_iou_class_remains_in_macro_average(self):
        per_class, macro = summarize_classes(
            {
                "building": {"tp": 2, "fp": 0, "fn": 0, "tn": 3},
                "car": {"tp": 0, "fp": 1, "fn": 1, "tn": 3},
            }
        )

        self.assertEqual(per_class["car"]["iou"], 0.0)
        self.assertAlmostEqual(macro["mIoU"], 0.5)

    def test_count_merging(self):
        merged = merge_counts(
            [
                {"tp": 1, "fp": 2, "fn": 3, "tn": 4},
                {"tp": 5, "fp": 6, "fn": 7, "tn": 8},
            ]
        )
        self.assertEqual(merged, {"tp": 6, "fp": 8, "fn": 10, "tn": 12})


if __name__ == "__main__":
    unittest.main()
