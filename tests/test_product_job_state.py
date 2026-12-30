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
                "stages": {"super_resolution": True, "face_enhancement": False,
                           "caption": False, "identity_tracking": False},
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
                "tracking": {"sample_every_frames": 1},
                "source": {"fps": 30.0, "duration_seconds": 60.0},
            },
            "config_path": work_dir / "job_config.yaml",
            "output_path": work_dir / "enhanced.mp4",
            "caption_path": work_dir / "caption.json",
            "identity_tracks_path": work_dir / "identity_tracks.jsonl",
            "identity_summary_path": work_dir / "identity_summary.jsonl",
            "identity_run_path": work_dir / "identity_run.json",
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

    def test_identity_stage_command_uses_selected_inclusive_clip(self) -> None:
        job = self.make_job("tracking-job", "queued", "clip.mp4")
        job["config"]["stages"] = {
            "super_resolution": False,
            "face_enhancement": False,
            "caption": False,
            "identity_tracking": True,
        }
        job["config"]["tracking"] = {
            "detection_score_threshold": 0.8,
            "embedding_threshold": 0.45,
            "iou_threshold": 0.2,
            "max_gap_frames": 48,
            "sample_every_frames": 5,
            "relink_enabled": True,
            "relink_embedding_threshold": 0.9,
            "relink_max_gap_frames": 300,
            "relink_margin": 0.05,
        }
        steps = self.manager._steps(job)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0][0], "匿名人脸轨迹")
        command = steps[0][1]
        self.assertIn("track_video_faces.py", command[1])
        self.assertEqual(command[command.index("--start-frame") + 1], "360")
        self.assertEqual(command[command.index("--end-frame") + 1], "450")
        self.assertEqual(command[command.index("--sample-every-frames") + 1], "5")
        self.assertEqual(command[command.index("--relink-max-gap-frames") + 1], "300")

    def test_identity_stage_uses_normalized_vfr_clip_frame_range(self) -> None:
        job = self.make_job("tracking-vfr-job", "queued", "clip.mp4")
        job["config"]["stages"] = {
            "super_resolution": False,
            "face_enhancement": False,
            "caption": False,
            "identity_tracking": True,
        }
        job["config"]["tracking"] = {
            "detection_score_threshold": 0.8,
            "embedding_threshold": 0.45,
            "iou_threshold": 0.2,
            "max_gap_frames": 48,
            "sample_every_frames": 1,
        }
        job["config"]["clip"]["vfr_normalize"] = True
        job["processing_input_path"] = job["work_dir"] / "normalized-vfr.mkv"
        job["processing_frame_count"] = 17
        steps = self.manager._steps(job)
        command = steps[0][1]
        self.assertEqual(command[command.index("--start-frame") + 1], "0")
        self.assertEqual(command[command.index("--end-frame") + 1], "16")
        self.assertEqual(command[command.index("--input") + 1], str(job["processing_input_path"]))

    def test_tracking_config_normalizes_opt_in_relink_and_rejects_short_gap(self) -> None:
        metadata = {
            "fps": 30.0,
            "frame_count": 1800,
            "width": 640,
            "height": 360,
            "duration_seconds": 60.0,
            "is_vfr": False,
        }
        stages = {
            "super_resolution": {"available": True},
            "face_enhancement": {"available": True},
            "caption": {"available": True},
            "identity_tracking": {"available": True},
        }
        config = {
            "stages": {"identity_tracking": True},
            "clip": {"start_seconds": 1, "end_seconds": 2},
            "tracking": {
                "relink_enabled": True,
                "sample_every_frames": 5,
                "relink_max_gap_frames": 100,
            },
        }
        patches = (
            patch.object(self.manager, "capabilities", return_value={"stages": stages}),
            patch("lqvc.api_server.io.probe_video", return_value=dict(metadata)),
            patch("lqvc.api_server.io.probe_video_timing",
                  return_value={"nominal_fps": 30.0, "is_vfr": False, "stream_start_time": 0.0}),
            patch("lqvc.api_server.io.probe_frame_timestamps", return_value=[]),
            patch("lqvc.api_server.io.has_variable_frame_timing", return_value=False),
        )
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            normalized = self.manager._normalize_config(Path("fixture.mp4"), config)
            invalid = dict(config)
            invalid["tracking"] = {**config["tracking"], "relink_max_gap_frames": 48}
            with self.assertRaises(ApiError) as raised:
                self.manager._normalize_config(Path("fixture.mp4"), invalid)
        self.assertTrue(normalized["tracking"]["relink_enabled"])
        self.assertEqual(normalized["tracking"]["sample_every_frames"], 5)
        self.assertEqual(normalized["tracking"]["relink_embedding_threshold"], 0.9)
        self.assertEqual(raised.exception.code, "invalid_config")

    def test_identity_only_result_exposes_summary_and_download_routes(self) -> None:
        job = self.make_job("identity-result-job", "succeeded", "faces.mp4")
        job["config"]["stages"]["identity_tracking"] = True
        job["identity_tracks_path"].write_text('{"track_id":"track_000001"}\n', encoding="utf-8")
        job["identity_summary_path"].write_text('{"track_id":"track_000001"}\n', encoding="utf-8")
        job["identity_run_path"].write_text(
            '{"mode":"anonymous_video_tracking","frames_processed":20,'
            '"detections_total":4,"tracks_observed":1,'
            '"cross_shot_relink":{"reconnections":0}}',
            encoding="utf-8",
        )
        job["result"] = self.manager._build_result(job)
        self.manager.jobs[job["job_id"]] = job

        result = self.manager.get_result(job["job_id"])
        self.assertFalse(result["video_available"])
        self.assertTrue(result["identity_tracking"]["available"])
        self.assertEqual(result["identity_tracking"]["tracks_observed"], 1)
        self.assertTrue(result["identity_tracking"]["tracks_url"].endswith("/identity/tracks"))
        self.assertEqual(
            self.manager.identity_artifact_path(job["job_id"], "summary"),
            job["identity_summary_path"],
        )

    def test_progress_parser_recognizes_frames_phases_and_caption_steps(self) -> None:
        parse = self.manager._parse_progress_line
        self.assertEqual(parse("processed 12/48 sampled frames"), ("frames", 12, 48))
        self.assertEqual(parse("[progress] progress 2/3"), ("steps", 2, 3))
        self.assertEqual(parse("[phase] caption_generation"), ("phase", "caption_generation"))
        self.assertIsNone(parse("model loaded successfully"))

    def test_run_command_drains_final_progress_after_process_exit(self) -> None:
        job = self.make_job("progress-job", "queued", "clip.mp4")

        class ImmediateProcess:
            returncode = 0

            def poll(self):
                return self.returncode

        def fake_popen(_command, *, stdout, **_kwargs):
            stdout.write(b"processed 20/20 sampled frames; done\n")
            stdout.flush()
            return ImmediateProcess()

        with patch("lqvc.api_server.subprocess.Popen", side_effect=fake_popen):
            self.manager._run_command(job, "超分辨率增强", ["python", "worker.py"], 5, 90)

        self.assertEqual(job["progress"]["percent"], 89)
        self.assertEqual(job["progress"]["stage"], "超分辨率增强 · 20/20 帧")
        self.assertFalse(job["progress"]["indeterminate"])


if __name__ == "__main__":
    unittest.main()
