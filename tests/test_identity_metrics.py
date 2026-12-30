"""Small deterministic checks for verification and retrieval metrics."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_metrics import retrieval_metrics, tracking_metrics, verification_metrics  # noqa: E402


class IdentityMetricsTests(unittest.TestCase):
    def test_verification_metrics_for_separable_scores(self) -> None:
        result = verification_metrics([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], far_target=0.01)
        self.assertAlmostEqual(result["auc"], 1.0)
        self.assertAlmostEqual(result["eer"], 0.0)
        self.assertAlmostEqual(result["tar_at_far"], 1.0)
        self.assertAlmostEqual(result["actual_far"], 0.0)

    def test_retrieval_metrics_count_out_of_gallery_queries(self) -> None:
        scores = [
            [0.8, 0.7, 0.1],
            [0.9, 0.8, 0.7],
            [0.5, 0.2, 0.3],
        ]
        result = retrieval_metrics(scores, ["A", "A", "B"], ["A", "B", "C"])
        self.assertAlmostEqual(result["rank_1"], 0.5)
        self.assertAlmostEqual(result["rank_5"], 1.0)
        self.assertAlmostEqual(result["map"], 2.0 / 3.0)
        self.assertEqual(result["out_of_gallery_queries"], 1)

    def test_verification_metrics_handle_tied_scores(self) -> None:
        result = verification_metrics([0.5, 0.5], [1, 0], far_target=0.0)
        self.assertAlmostEqual(result["auc"], 0.5)
        self.assertAlmostEqual(result["eer"], 0.5)
        self.assertAlmostEqual(result["tar_at_far"], 0.0)

    def test_rejects_one_class_verification_and_empty_retrieval(self) -> None:
        with self.assertRaisesRegex(ValueError, "both genuine and impostor"):
            verification_metrics([0.5, 0.6], [1, 1])
        with self.assertRaisesRegex(ValueError, "in the gallery"):
            retrieval_metrics([[0.2]], ["A"], ["B"])

    def test_tracking_metrics_global_id_assignment_and_switches(self) -> None:
        result = tracking_metrics(
            [(0, "gt_a", "pred_1"), (0, "gt_b", "pred_2"),
             (1, "gt_a", "pred_2"), (1, "gt_b", "pred_1")],
            total_ground_truth_detections=4,
            total_predicted_detections=4,
        )
        self.assertAlmostEqual(result["idf1"], 0.5)
        self.assertEqual(result["id_switches"], 2)

    def test_tracking_metrics_counts_unmatched_detections(self) -> None:
        result = tracking_metrics(
            [(0, "gt_a", "pred_1"), (1, "gt_a", "pred_1")],
            total_ground_truth_detections=3,
            total_predicted_detections=3,
        )
        self.assertAlmostEqual(result["idf1"], 2.0 / 3.0)
        self.assertEqual(result["id_false_positives"], 1)
        self.assertEqual(result["id_false_negatives"], 1)


if __name__ == "__main__":
    unittest.main()
