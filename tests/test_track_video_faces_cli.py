"""Selected-range smoke checks for the anonymous video tracker CLI."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import track_video_faces  # noqa: E402


class _StubExtractor:
    def __init__(self, detector_path: Path, recognizer_path: Path):
        self.detector_model_path = detector_path
        self.recognizer_model_path = recognizer_path

    def extract(self, _frame):
        return [{
            "bbox_xyxy": [2, 2, 20, 20],
            "detection_score": 0.99,
            "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
        }]


class TrackVideoFacesRangeTests(unittest.TestCase):
    def test_processes_only_selected_frames_and_samples_from_selection_start(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_path = root / "clip.avi"
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (32, 32)
            )
            if not writer.isOpened():
                self.skipTest("OpenCV MJPG video writer is unavailable")
            for index in range(8):
                writer.write(np.full((32, 32, 3), index * 20, dtype=np.uint8))
            writer.release()

            detector_path = root / "yunet.onnx"
            recognizer_path = root / "sface.onnx"
            detector_path.write_bytes(b"test detector")
            recognizer_path.write_bytes(b"test recognizer")
            extractor = _StubExtractor(detector_path, recognizer_path)
            args = SimpleNamespace(
                input=str(video_path),
                media_id="clip",
                output_jsonl=str(root / "tracks.jsonl"),
                run_json=str(root / "run.json"),
                track_summary_jsonl=str(root / "summary.jsonl"),
                detection_score_threshold=0.8,
                embedding_threshold=0.45,
                iou_threshold=0.2,
                max_gap_frames=48,
                relink_embedding_threshold=None,
                relink_max_gap_frames=0,
                relink_margin=0.05,
                gallery_manifest=None,
                data_root=str(root),
                identity_threshold=None,
                condition="HO",
                restoration_variant="original",
                start_frame=2,
                end_frame=5,
                sample_every_frames=2,
                max_frames=None,
            )

            with patch.object(track_video_faces, "FaceEmbeddingExtractor", return_value=extractor):
                run = track_video_faces.process_video(args)

            records = [json.loads(line) for line in (root / "tracks.jsonl").read_text().splitlines()]
            self.assertEqual([record["frame_index"] for record in records], [2, 4])
            self.assertEqual(run["source_frames_read"], 4)
            self.assertEqual(run["frames_processed"], 2)
            self.assertEqual(run["start_frame"], 2)
            self.assertEqual(run["end_frame"], 5)


if __name__ == "__main__":
    unittest.main()
