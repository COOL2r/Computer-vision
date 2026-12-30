"""Synthetic checks for short-gap within-video embedding track association."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_tracker import EmbeddingTrackLinker  # noqa: E402


def detection(box: list[float], embedding: list[float]) -> dict:
    return {"bbox_xyxy": box, "detection_score": 0.9, "embedding": embedding}


class IdentityTrackLinkerTests(unittest.TestCase):
    def make_linker(self, max_gap_frames: int = 2) -> EmbeddingTrackLinker:
        return EmbeddingTrackLinker(
            embedding_threshold=0.8,
            iou_threshold=0.2,
            max_gap_frames=max_gap_frames,
            embedding_momentum=0.5,
        )

    def test_links_reordered_detections_by_embedding_and_overlap(self) -> None:
        linker = self.make_linker()
        first = linker.update(0, [
            detection([0, 0, 20, 20], [1, 0]),
            detection([50, 0, 70, 20], [0, 1]),
        ])
        second = linker.update(1, [
            detection([51, 0, 71, 20], [0, 1]),
            detection([1, 0, 21, 20], [1, 0]),
        ])
        self.assertEqual(second[0]["track_id"], first[1]["track_id"])
        self.assertEqual(second[1]["track_id"], first[0]["track_id"])
        self.assertNotIn("embedding", second[0])

    def test_retires_tracks_after_maximum_gap(self) -> None:
        linker = self.make_linker(max_gap_frames=1)
        first = linker.update(0, [detection([0, 0, 20, 20], [1, 0])])[0]
        linker.update(1, [])
        second = linker.update(2, [detection([0, 0, 20, 20], [1, 0])])[0]
        self.assertNotEqual(first["track_id"], second["track_id"])

    def test_reconnects_same_face_after_long_gap(self) -> None:
        linker = EmbeddingTrackLinker(
            embedding_threshold=0.8,
            iou_threshold=0.2,
            max_gap_frames=1,
            embedding_momentum=0.5,
            relink_embedding_threshold=0.9,
            relink_max_gap_frames=20,
            relink_margin=0.05,
        )
        first = linker.update(0, [detection([0, 0, 20, 20], [1, 0])])[0]
        linker.update(1, [])
        linker.update(2, [])
        reappeared = linker.update(8, [detection([80, 30, 100, 50], [1, 0])])[0]
        self.assertEqual(reappeared["track_id"], first["track_id"])
        self.assertEqual(linker.reconnection_count, 1)

    def test_does_not_reconnect_below_similarity_threshold(self) -> None:
        linker = EmbeddingTrackLinker(
            embedding_threshold=0.8,
            iou_threshold=0.2,
            max_gap_frames=0,
            relink_embedding_threshold=0.9,
            relink_max_gap_frames=20,
        )
        first = linker.update(0, [detection([0, 0, 20, 20], [1, 0])])[0]
        linker.update(1, [])
        reappeared = linker.update(4, [detection([0, 0, 20, 20], [0, 1])])[0]
        self.assertNotEqual(reappeared["track_id"], first["track_id"])
        self.assertEqual(linker.reconnection_count, 0)

    def test_rejects_ambiguous_dormant_identity_match(self) -> None:
        linker = EmbeddingTrackLinker(
            embedding_threshold=0.8,
            iou_threshold=0.2,
            max_gap_frames=0,
            relink_embedding_threshold=0.9,
            relink_max_gap_frames=20,
            relink_margin=0.05,
        )
        first_tracks = linker.update(0, [
            detection([0, 0, 20, 20], [1.0, 0.0]),
            detection([80, 0, 100, 20], [0.99, 0.1]),
        ])
        linker.update(1, [])
        reappeared = linker.update(3, [detection([20, 40, 40, 60], [1.0, 0.0])])[0]
        self.assertNotIn(reappeared["track_id"], {face["track_id"] for face in first_tracks})
        self.assertEqual(linker.reconnection_count, 0)

    def test_relink_gap_must_exceed_active_gap(self) -> None:
        with self.assertRaisesRegex(ValueError, "must exceed max_gap_frames"):
            EmbeddingTrackLinker(
                embedding_threshold=0.8,
                iou_threshold=0.2,
                max_gap_frames=5,
                relink_embedding_threshold=0.9,
                relink_max_gap_frames=5,
            )

    def test_rejects_non_increasing_frames_and_bad_detections(self) -> None:
        linker = self.make_linker()
        linker.update(3, [])
        with self.assertRaisesRegex(ValueError, "increase"):
            linker.update(3, [])
        with self.assertRaisesRegex(ValueError, "non-zero norm"):
            linker.update(4, [detection([0, 0, 20, 20], [0, 0])])

    def test_rejects_mixed_embedding_dimensions(self) -> None:
        linker = self.make_linker()
        with self.assertRaisesRegex(ValueError, "one dimension"):
            linker.update(0, [
                detection([0, 0, 20, 20], [1, 0]),
                detection([50, 0, 70, 20], [1, 0, 0]),
            ])


if __name__ == "__main__":
    unittest.main()
