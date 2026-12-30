"""Gallery manifest loading tests with a deterministic fake embedding extractor."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_gallery import extract_manifest_embeddings, load_gallery_index  # noqa: E402


class FakeExtractor:
    def __init__(self, face_count: int = 1) -> None:
        self.face_count = face_count

    def extract(self, frame_bgr: np.ndarray) -> list[dict[str, object]]:
        boxes = [[0, 0, 12, 12], [18, 0, 30, 12]]
        vectors = [[1.0, 0.0], [0.0, 1.0]]
        return [
            {"bbox_xyxy": boxes[index], "detection_score": 0.9,
             "embedding": np.asarray(vectors[index], dtype=np.float32)}
            for index in range(self.face_count)
        ]


def gallery_record(sample_id: str, identity_id: str, media_path: str) -> dict:
    return {
        "sample_id": sample_id,
        "media_id": sample_id,
        "media_path": media_path,
        "role": "gallery",
        "condition": "HQ",
        "qp": None,
        "scale": 1.0,
        "source_frame_index": None,
        "timestamp_sec": None,
        "identity_id": identity_id,
        "track_id": None,
        "bbox_xyxy": None,
        "split": "test",
        "tags": {},
    }


class IdentityGalleryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.data_root = self.root / "identity"
        self.gallery_dir = self.data_root / "gallery"
        self.gallery_dir.mkdir(parents=True)
        self.manifest = self.data_root / "annotations" / "manifest.jsonl"
        self.manifest.parent.mkdir()
        ok, encoded = cv2.imencode(".png", np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertTrue(ok)
        (self.gallery_dir / "person_001.png").write_bytes(encoded.tobytes())
        (self.gallery_dir / "person_002.png").write_bytes(encoded.tobytes())

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def write_records(self, *records: dict) -> None:
        self.manifest.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )

    def test_builds_index_from_gallery_records(self) -> None:
        self.write_records(
            gallery_record("g1", "person_001", "gallery/person_001.png"),
            gallery_record("g2", "person_002", "gallery/person_002.png"),
        )
        index, metadata = load_gallery_index(self.manifest, FakeExtractor(), self.data_root)
        self.assertEqual(index.identity_ids, ("person_001", "person_002"))
        self.assertEqual(metadata["gallery_samples"], 2)
        self.assertEqual(metadata["gallery_identities"], 2)

    def test_rejects_ambiguous_multi_face_gallery_without_bbox(self) -> None:
        self.write_records(gallery_record("g1", "person_001", "gallery/person_001.png"))
        with self.assertRaisesRegex(ValueError, "add bbox_xyxy"):
            load_gallery_index(self.manifest, FakeExtractor(face_count=2), self.data_root)

    def test_rejects_video_media_in_gallery(self) -> None:
        video_path = self.gallery_dir / "gallery_clip.mp4"
        video_path.write_bytes(b"placeholder")
        record = gallery_record("g1", "person_001", "gallery/gallery_clip.mp4")
        self.write_records(record)
        with self.assertRaisesRegex(ValueError, "must reference a still image"):
            load_gallery_index(self.manifest, FakeExtractor(), self.data_root)

    def test_embedding_loader_rejects_paths_outside_data_root(self) -> None:
        record = gallery_record("g1", "person_001", "../outside.png")
        with self.assertRaisesRegex(ValueError, "escapes data root"):
            extract_manifest_embeddings([record], FakeExtractor(), self.data_root)


if __name__ == "__main__":
    unittest.main()
