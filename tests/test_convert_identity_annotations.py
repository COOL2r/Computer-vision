"""Tests for annotation CSV to identity manifest conversion."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import convert_identity_annotations  # noqa: E402


class ConvertIdentityAnnotationsTests(unittest.TestCase):
    def test_converts_annotated_rows_and_skips_empty_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "annotation_template.csv"
            manifest_path = root / "annotations" / "manifest.jsonl"
            fields = [
                "sample_id", "media_id", "source_frame_index", "timestamp_sec_estimate",
                "frame_image", "media_path", "identity_id", "track_id", "bbox_x1",
                "bbox_y1", "bbox_x2", "bbox_y2", "condition", "split", "tags_json",
            ]
            rows = [
                {
                    "media_id": "clip01", "source_frame_index": "0", "condition": "LO",
                    "split": "validation", "tags_json": "{}",
                },
                {
                    "media_id": "clip01", "source_frame_index": "12",
                    "timestamp_sec_estimate": "0.5", "identity_id": "person_a",
                    "track_id": "clip01_track_1", "bbox_x1": "10", "bbox_y1": "5",
                    "bbox_x2": "30", "bbox_y2": "28", "condition": "LO",
                    "split": "validation", "tags_json": '{"pose":"frontal"}',
                },
            ]
            with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

            arguments = [
                "convert_identity_annotations.py",
                "--input", str(csv_path),
                "--output", str(manifest_path),
                "--data-root", str(root / "identity"),
                "--media-path", "videos/clip01_LO.mp4",
            ]
            with patch.object(sys, "argv", arguments):
                self.assertEqual(convert_identity_annotations.main(), 0)

            records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["sample_id"], "clip01_f00000012_LO_face00")
            self.assertEqual(records[0]["media_path"], "videos/clip01_LO.mp4")
            self.assertEqual(records[0]["qp"], 47)
            self.assertEqual(records[0]["scale"], 1.0)
            self.assertEqual(records[0]["bbox_xyxy"], [10.0, 5.0, 30.0, 28.0])
            self.assertEqual(records[0]["tags"], {"pose": "frontal"})

    def test_converts_still_gallery_rows_to_hq_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "gallery.csv"
            manifest_path = root / "gallery_manifest.jsonl"
            fields = [
                "sample_id", "media_id", "media_path", "identity_id", "split",
                "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "tags_json",
            ]
            with csv_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "media_id": "gallery_img_a", "media_path": "gallery/person_a.png",
                    "identity_id": "person_a", "split": "test", "tags_json": "{}",
                })

            arguments = [
                "convert_identity_annotations.py",
                "--role", "gallery",
                "--input", str(csv_path),
                "--output", str(manifest_path),
                "--data-root", str(root / "identity"),
            ]
            with patch.object(sys, "argv", arguments):
                self.assertEqual(convert_identity_annotations.main(), 0)

            record = json.loads(manifest_path.read_text(encoding="utf-8").strip())
            self.assertEqual(record["role"], "gallery")
            self.assertEqual(record["condition"], "HQ")
            self.assertIsNone(record["qp"])
            self.assertEqual(record["scale"], 1.0)
            self.assertIsNone(record["source_frame_index"])
            self.assertIsNone(record["track_id"])
            self.assertIsNone(record["bbox_xyxy"])

    def test_rejects_incomplete_face_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "annotation.csv"
            fields = [
                "media_id", "source_frame_index", "condition", "split", "identity_id",
                "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
            ]
            with csv_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "media_id": "clip01", "source_frame_index": "3", "condition": "HO",
                    "split": "test", "identity_id": "person_a", "track_id": "track_a",
                    "bbox_x1": "10", "bbox_y1": "10", "bbox_x2": "", "bbox_y2": "30",
                })
            with self.assertRaisesRegex(ValueError, "bbox_x2 is required"):
                convert_identity_annotations.convert_annotation_csv(
                    csv_path, media_path="videos/clip01.mp4"
                )


if __name__ == "__main__":
    unittest.main()
