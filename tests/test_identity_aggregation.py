"""Track-level identity aggregation tests with synthetic embeddings."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_aggregation import TrackIdentityAggregator  # noqa: E402
from lqvc.identity_matcher import build_gallery_index  # noqa: E402


class TrackIdentityAggregationTests(unittest.TestCase):
    def test_aggregates_multiple_observations_to_one_gallery_result(self) -> None:
        gallery = build_gallery_index([[1.0, 0.0], [0.0, 1.0]], ["person_001", "person_002"])
        aggregator = TrackIdentityAggregator()
        aggregator.update("track_000001", 0, [1.0, 0.0])
        aggregator.update("track_000001", 7, [0.9, 0.1])
        results = aggregator.summaries(gallery, identity_threshold=0.8)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["predicted_identity_id"], "person_001")
        self.assertEqual(results[0]["observation_count"], 2)
        self.assertEqual(results[0]["span_frames"], 8)

    def test_anonymous_mode_does_not_emit_identity(self) -> None:
        aggregator = TrackIdentityAggregator()
        aggregator.update("track_000001", 3, [1.0, 0.0])
        result = aggregator.summaries()[0]
        self.assertIsNone(result["predicted_identity_id"])
        self.assertEqual(result["decision"], "track_only")

    def test_rejects_dimension_and_order_errors(self) -> None:
        aggregator = TrackIdentityAggregator()
        aggregator.update("track_000001", 3, [1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "dimension"):
            aggregator.update("track_000001", 4, [1.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            aggregator.update("track_000001", 2, [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
