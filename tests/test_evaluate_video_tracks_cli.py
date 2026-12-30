"""CLI checks for media and split isolation in video-track evaluation."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_video_tracks  # noqa: E402


def probe_record(sample_id: str, media_id: str, split: str = "test") -> dict:
    return {
        "sample_id": sample_id,
        "media_id": media_id,
        "media_path": f"videos/{media_id}.mp4",
        "role": "probe",
        "condition": "HO",
        "qp": 0,
        "scale": 1.0,
        "source_frame_index": 0,
        "timestamp_sec": 0.0,
        "identity_id": "person_a",
        "track_id": f"{media_id}_track_a",
        "bbox_xyxy": [0, 0, 10, 10],
        "split": split,
        "tags": {},
    }


class EvaluateVideoTracksCliTests(unittest.TestCase):
    def test_evaluates_only_requested_media_and_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.jsonl"
            predictions_path = root / "predictions.jsonl"
            output_path = root / "metrics.json"
            manifest_path.write_text("\n".join(json.dumps(record) for record in (
                probe_record("a_test", "clip_a"),
                probe_record("b_test", "clip_b"),
                probe_record("a_validation", "clip_a", "validation"),
            )) + "\n", encoding="utf-8")
            predictions_path.write_text(json.dumps({
                "media_id": "clip_a",
                "frame_index": 0,
                "bbox_xyxy": [0, 0, 10, 10],
                "track_id": "pred_track_1",
                "condition": "HO",
                "restoration_variant": "original",
            }) + "\n", encoding="utf-8")

            arguments = [
                "evaluate_video_tracks.py",
                "--manifest", str(manifest_path),
                "--predictions", str(predictions_path),
                "--media-id", "clip_a",
                "--condition", "HO",
                "--split", "test",
                "--iou-threshold", "0.5",
                "--data-root", str(root),
                "--out-json", str(output_path),
            ]
            with patch.object(sys, "argv", arguments):
                self.assertEqual(evaluate_video_tracks.main(), 0)

            report = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(report["ground_truth_records"], 1)
            self.assertEqual(report["idf1"], 1.0)
            self.assertEqual(report["media_id"], "clip_a")
            self.assertEqual(report["split"], "test")


if __name__ == "__main__":
    unittest.main()
