"""Synthetic checks for cosine gallery matching; not face-recognition accuracy tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_matcher import build_gallery_index, match_embedding  # noqa: E402


class IdentityMatcherTests(unittest.TestCase):
    def test_matches_nearest_identity_with_multiple_gallery_samples(self) -> None:
        gallery = build_gallery_index(
            [[1.0, 0.0], [0.98, 0.2], [0.0, 1.0]],
            ["person_001", "person_001", "person_002"],
        )
        result = match_embedding([1.0, 0.0], gallery, threshold=0.9)
        self.assertEqual(result["predicted_identity_id"], "person_001")
        self.assertEqual(result["decision"], "match")
        self.assertGreater(result["similarity"], 0.99)

    def test_returns_unknown_below_explicit_threshold(self) -> None:
        gallery = build_gallery_index([[1.0, 0.0], [0.0, 1.0]], ["a", "b"])
        result = match_embedding([1.0, 1.0], gallery, threshold=0.9)
        self.assertEqual(result["predicted_identity_id"], "unknown")
        self.assertEqual(result["decision"], "unknown")
        self.assertAlmostEqual(result["similarity"], 2 ** -0.5)

    def test_rejects_invalid_embeddings_and_identity_lists(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-zero"):
            build_gallery_index([[0.0, 0.0]], ["person_001"])
        with self.assertRaisesRegex(ValueError, "finite"):
            build_gallery_index([[float("nan"), 1.0]], ["person_001"])
        with self.assertRaisesRegex(ValueError, "count"):
            build_gallery_index([[1.0, 0.0]], [])
        with self.assertRaisesRegex(ValueError, "'unknown'"):
            build_gallery_index([[1.0, 0.0]], ["unknown"])

    def test_rejects_query_dimension_and_threshold_errors(self) -> None:
        gallery = build_gallery_index([[1.0, 0.0]], ["person_001"])
        with self.assertRaisesRegex(ValueError, "dimension"):
            match_embedding([1.0, 0.0, 0.0], gallery, threshold=0.5)
        with self.assertRaisesRegex(ValueError, "threshold"):
            match_embedding([1.0, 0.0], gallery, threshold=1.1)


if __name__ == "__main__":
    unittest.main()
