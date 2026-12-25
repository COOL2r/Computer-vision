"""Persistence checks for the local product job history."""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.api_server import ApiError, JobManager  # noqa: E402


class JobStatePersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_root = Path(self.temp_dir.name)
        self.output_patch = patch("lqvc.api_server.OUTPUT_ROOT", self.output_root)
        self.output_patch.start()
        self.manager = JobManager()

    def tearDown(self) -> None:
        self.manager.shutdown()
        self.output_patch.stop()
        self.temp_dir.cleanup()

    def make_job(self, job_id: str, status: str, input_name: str) -> dict:
        work_dir = self.output_root / job_id
        work_dir.mkdir()
        source_path = work_dir / "source.mp4"
        source_path.write_bytes(b"fixture")
        return {
            "job_id": job_id,
            "status": status,
            "created_at": "2026-12-25T14:00:00+00:00",
            "updated_at": "2026-12-25T14:00:05+00:00",
            "input_name": input_name,
            "input_path": source_path,
            "work_dir": work_dir,
            "state_path": work_dir / "job.json",
            "config": {
                "stages": {"super_resolution": True, "face_enhancement": False, "caption": False},
                "clip": {
                    "start_seconds": 12.0,
                    "end_seconds": 15.0,
                    "start_frame": 360,
                    "end_frame": 450,
                    "fps": 30.0,
                    "single_frame": False,
                },
                "caption": {},
                "face": {},
                "source": {"fps": 30.0, "duration_seconds": 60.0},
            },
            "config_path": work_dir / "job_config.yaml",
            "output_path": work_dir / "enhanced.mp4",
            "caption_path": work_dir / "caption.json",
            "manifest_path": work_dir / "manifest.json",
            "progress": {"stage": status, "percent": 45},
            "error": None,
            "result": None,
            "process": None,
            "cancel_event": threading.Event(),
            "future": None,
        }

    def test_completed_job_keeps_original_name_and_clip_settings(self) -> None:
        job = self.make_job("completed-job", "succeeded", "sample scene.mp4")
        job["output_path"].write_bytes(b"processed")
        self.manager._persist_job(job)
        self.manager.shutdown()

        restored = JobManager()
        try:
            public = restored.get_job("completed-job")
            result = restored.get_result("completed-job")
            self.assertEqual(public["input_name"], "sample scene.mp4")
            self.assertEqual(public["status"], "succeeded")
            self.assertAlmostEqual(result["clip"]["fps"], 30.0)
            self.assertTrue(result["video_available"])
        finally:
            restored.shutdown()

    def test_running_job_is_restored_as_interrupted_failure(self) -> None:
        job = self.make_job("running-job", "running", "preview.mov")
        self.manager._persist_job(job)
        self.manager.shutdown()

        restored = JobManager()
        try:
            public = restored.get_job("running-job")
            self.assertEqual(public["input_name"], "preview.mov")
            self.assertEqual(public["status"], "failed")
            self.assertIn("重启", public["error"])
            self.assertFalse(public["result_available"])
        finally:
            restored.shutdown()

    def test_failed_job_retry_copies_source_and_reuses_config(self) -> None:
        job = self.make_job("failed-job", "failed", "preview.mov")
        self.manager.jobs[job["job_id"]] = job
        incoming_root = self.output_root / ".incoming"
        with patch("lqvc.api_server.INCOMING_ROOT", incoming_root):
            with patch.object(self.manager, "create_job", return_value={"job_id": "new-retry"}) as create_job:
                result = self.manager.retry_job("failed-job")
                self.assertEqual(result["job_id"], "new-retry")
                temporary_path, input_name, config = create_job.call_args.args
                self.assertEqual(temporary_path.read_bytes(), b"fixture")
                self.assertEqual(input_name, "preview.mov")
                self.assertEqual(config["clip"]["start_seconds"], 12.0)

    def test_vfr_selection_uses_frame_timestamps_and_marks_normalization(self) -> None:
        metadata = {
            "fps": 22.977022977,
            "frame_count": 115,
            "width": 854,
            "height": 480,
            "duration_seconds": 5.005,
        }
        timestamps = [index / 23.976 for index in range(115)]
        timestamps[7] += 0.012
        stages = {
            "super_resolution": {"available": True},
            "face_enhancement": {"available": True},
            "caption": {"available": True},
        }
        config = {
            "stages": {"super_resolution": True, "face_enhancement": False, "caption": False},
            "clip": {"start_seconds": 0.25, "end_seconds": 1.25},
        }
        narrow_config = {
            "stages": {"super_resolution": True, "face_enhancement": False, "caption": False},
            "clip": {"start_seconds": 0.25, "end_seconds": 0.26},
        }
        single_config = {
            "stages": {"super_resolution": True, "face_enhancement": False, "caption": False},
            "clip": {"start_seconds": 0.25, "end_seconds": 0.25},
        }
        with patch("lqvc.api_server.io.probe_video", return_value=metadata), \
                patch("lqvc.api_server.io.probe_video_timing",
                      return_value={"nominal_fps": 23.976, "is_vfr": False,
                                    "stream_start_time": 0.0}), \
                patch("lqvc.api_server.io.probe_frame_timestamps", return_value=timestamps), \
                patch.object(self.manager, "capabilities", return_value={"stages": stages}):
            normalized = self.manager._normalize_config(Path("fixture.mp4"), config)
            narrow = self.manager._normalize_config(Path("fixture.mp4"), narrow_config)
            single = self.manager._normalize_config(Path("fixture.mp4"), single_config)

        clip = normalized["clip"]
        self.assertEqual((clip["start_frame"], clip["end_frame"]), (5, 27))
        self.assertTrue(clip["vfr_normalize"])
        self.assertFalse(clip["single_frame"])
        self.assertAlmostEqual(clip["processing_fps"], 23.976)
        self.assertAlmostEqual(clip["processing_duration_seconds"], 1 + 1 / 23.976)
        self.assertEqual(narrow["clip"]["start_frame"], narrow["clip"]["end_frame"])
        self.assertFalse(narrow["clip"]["single_frame"])
        self.assertTrue(single["clip"]["single_frame"])

    def test_unreadable_video_is_rejected_as_invalid_video(self) -> None:
        stages = {
            "super_resolution": {"available": True},
            "face_enhancement": {"available": True},
            "caption": {"available": True},
        }
        config = {
            "stages": {"super_resolution": True, "face_enhancement": False, "caption": False},
            "clip": {"start_seconds": 0, "end_seconds": 1},
        }
        with patch.object(self.manager, "capabilities", return_value={"stages": stages}), \
                patch("lqvc.api_server.io.probe_video", side_effect=FileNotFoundError("bad fixture")):
            with self.assertRaises(ApiError) as raised:
                self.manager._normalize_config(Path("fixture.mp4"), config)
        self.assertEqual(raised.exception.status, 422)
        self.assertEqual(raised.exception.code, "invalid_video")


if __name__ == "__main__":
    unittest.main()
