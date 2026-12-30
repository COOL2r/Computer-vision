"""Unit checks for identity recognition manifest validation (CPU only)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_manifest import validate_manifest  # noqa: E402


def gallery_record(sample_id: str = "gallery_01") -> dict:
    return {
        "sample_id": sample_id,
        "media_id": "gallery_image_01",
        "media_path": "gallery/person_001.jpg",
        "role": "gallery",
        "condition": "HQ",
        "qp": None,
        "scale": 1.0,
        "source_frame_index": None,
        "timestamp_sec": None,
        "identity_id": "person_001",
        "track_id": None,
        "bbox_xyxy": None,
        "split": "test",
        "tags": {},
    }


def probe_record(sample_id: str = "clip01_f001_ld") -> dict:
    return {
        "sample_id": sample_id,
        "media_id": "clip01",
        "media_path": "videos/clip01_LD.mp4",
        "role": "probe",
        "condition": "LD",
        "qp": 47,
        "scale": 0.5,
        "source_frame_index": 1,
        "timestamp_sec": 0.04,
        "identity_id": "person_001",
        "track_id": "clip01_track_01",
        "bbox_xyxy": [10, 12, 70, 88],
        "split": "test",
        "tags": {"pose": "frontal"},
    }


class IdentityManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.manifest = self.root / "annotations" / "manifest.jsonl"
        self.data_root = self.root / "identity"
        self.manifest.parent.mkdir(parents=True)
        self.data_root.mkdir()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def write_records(self, *records: dict) -> None:
        self.manifest.write_text(
            "\n".join(json.dumps(record) for record in records) + "\n",
            encoding="utf-8",
        )

    def test_accepts_valid_gallery_and_probe_records(self) -> None:
        self.write_records(gallery_record(), probe_record())
        count, errors = validate_manifest(self.manifest, self.data_root)
        self.assertEqual(count, 2)
        self.assertEqual(errors, [])

    def test_reports_condition_mismatch_and_duplicate_sample_id(self) -> None:
        bad_probe = probe_record()
        bad_probe["qp"] = 37
        bad_probe["sample_id"] = "gallery_01"
        self.write_records(gallery_record(), bad_probe)
        _, errors = validate_manifest(self.manifest, self.data_root)
        self.assertTrue(any("requires qp=47" in error for error in errors))
        self.assertTrue(any("duplicate sample_id" in error for error in errors))

    def test_rejects_unsafe_or_missing_media_path_when_checking_files(self) -> None:
        record = probe_record()
        record["media_path"] = "../outside.mp4"
        self.write_records(record)
        _, errors = validate_manifest(self.manifest, self.data_root, check_files=True)
        self.assertTrue(any("must stay inside data/identity" in error for error in errors))
        self.assertTrue(any("escapes data root" in error for error in errors))

    def test_reports_malformed_json_and_invalid_record_types(self) -> None:
        self.manifest.write_text('{"sample_id":\n[]\n', encoding="utf-8")
        count, errors = validate_manifest(self.manifest, self.data_root)
        self.assertEqual(count, 1)
        self.assertTrue(any("invalid JSON" in error for error in errors))
        self.assertTrue(any("expected a JSON object" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
