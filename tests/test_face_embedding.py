"""Input validation checks for the optional OpenCV face embedding extractor."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.face_embedding import FaceEmbeddingExtractor  # noqa: E402


class FaceEmbeddingInputTests(unittest.TestCase):
    def test_accepts_uint8_bgr_frame(self) -> None:
        frame = np.zeros((32, 48, 3), dtype=np.uint8)[:, ::-1]
        validated = FaceEmbeddingExtractor._validate_frame(frame)
        self.assertEqual(validated.shape, (32, 48, 3))
        self.assertTrue(validated.flags.c_contiguous)

    def test_rejects_invalid_frame_dtype_and_shape(self) -> None:
        with self.assertRaisesRegex(ValueError, "uint8"):
            FaceEmbeddingExtractor._validate_frame(np.zeros((32, 32, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "shape"):
            FaceEmbeddingExtractor._validate_frame(np.zeros((32, 32), dtype=np.uint8))
        with self.assertRaisesRegex(TypeError, "NumPy BGR"):
            FaceEmbeddingExtractor._validate_frame(None)

    def test_rejects_invalid_model_threshold(self) -> None:
        with self.assertRaisesRegex(ValueError, "score_threshold"):
            FaceEmbeddingExtractor(score_threshold=1.1)


if __name__ == "__main__":
    unittest.main()
