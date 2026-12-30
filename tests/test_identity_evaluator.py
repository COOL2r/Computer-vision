"""Tests for sample-level face identity evaluation."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_evaluator import evaluate_identity_embeddings  # noqa: E402


class IdentityEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gallery = np.asarray([
            [1.0, 0.0],
            [0.98, 0.2],
            [0.0, 1.0],
        ], dtype=np.float32)
        self.gallery_ids = ["a", "a", "b"]
        self.queries = np.asarray([
            [1.0, 0.0],
            [0.0, 1.0],
            [0.7, 0.7],
        ], dtype=np.float32)
        self.query_ids = ["a", "b", "outside"]

    def test_returns_verification_and_sample_level_retrieval_metrics(self) -> None:
        result = evaluate_identity_embeddings(
            self.gallery, self.gallery_ids, self.queries, self.query_ids,
            far_target=0.0,
        )
        verification = result["verification"]
        retrieval = result["retrieval"]
        self.assertEqual(result["gallery_samples"], 3)
        self.assertEqual(result["gallery_identities"], 2)
        self.assertEqual(result["query_samples"], 3)
        self.assertEqual(verification["genuine_pairs"], 3)
        self.assertEqual(verification["impostor_pairs"], 6)
        self.assertEqual(retrieval["known_queries"], 2)
        self.assertEqual(retrieval["out_of_gallery_queries"], 1)
        self.assertEqual(retrieval["rank_1"], 1.0)
        self.assertEqual(retrieval["map"], 1.0)
        open_set = result["open_set_identification"]
        self.assertIsNotNone(open_set["threshold"])
        self.assertLessEqual(open_set["false_accept_rate"], 0.0)
        self.assertEqual(open_set["true_identification_rate"], 1.0)

    def test_uses_fixed_threshold_when_supplied(self) -> None:
        result = evaluate_identity_embeddings(
            self.gallery, self.gallery_ids, self.queries, self.query_ids,
            identity_threshold=0.8,
            verification_threshold=0.7,
        )
        self.assertEqual(result["open_set_identification"]["threshold"], 0.8)
        self.assertEqual(result["open_set_identification"]["false_accept_rate"], 0.0)
        self.assertEqual(result["verification"]["threshold"], 0.7)

    def test_rejects_embedding_dimension_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "dimensions must match"):
            evaluate_identity_embeddings(
                self.gallery, self.gallery_ids, np.ones((1, 3)), ["a"]
            )

    def test_rejects_threshold_outside_cosine_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "from -1 through 1"):
            evaluate_identity_embeddings(
                self.gallery, self.gallery_ids, self.queries[:2], self.query_ids[:2],
                identity_threshold=1.1,
            )


if __name__ == "__main__":
    unittest.main()
