"""Spatial box matching and track metric evaluation tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_track_evaluator import evaluate_track_records, match_boxes_by_iou  # noqa: E402


class IdentityTrackEvaluatorTests(unittest.TestCase):
    def test_box_matching_maximizes_match_count_before_iou_sum(self) -> None:
        matches = match_boxes_by_iou(
            [[0, 0, 10, 10], [3, 0, 13, 10]],
            [[1, 0, 11, 10], [0, 0, 5, 10]],
            iou_threshold=0.2,
        )
        self.assertEqual(len(matches), 2)
        self.assertEqual(set(matches), {(0, 1), (1, 0)})

    def test_evaluates_frame_records_and_unmatched_detections(self) -> None:
        ground_truth = [
            {"source_frame_index": 0, "track_id": "gt_a", "bbox_xyxy": [0, 0, 10, 10]},
            {"source_frame_index": 1, "track_id": "gt_a", "bbox_xyxy": [0, 0, 10, 10]},
            {"source_frame_index": 1, "track_id": "gt_b", "bbox_xyxy": [20, 0, 30, 10]},
        ]
        predictions = [
            {"frame_index": 0, "track_id": "pred_1", "bbox_xyxy": [0, 0, 10, 10]},
            {"frame_index": 1, "track_id": "pred_2", "bbox_xyxy": [0, 0, 10, 10]},
            {"frame_index": 1, "track_id": "pred_3", "bbox_xyxy": [20, 0, 30, 10]},
        ]
        result = evaluate_track_records(ground_truth, predictions, iou_threshold=0.5)
        self.assertAlmostEqual(result["idf1"], 2.0 / 3.0)
        self.assertEqual(result["id_switches"], 1)
        self.assertEqual(result["matched_detections"], 3)


if __name__ == "__main__":
    unittest.main()
