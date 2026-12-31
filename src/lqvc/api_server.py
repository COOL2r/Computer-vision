"""Local HTTP API and static product UI server for LQVC jobs."""
from __future__ import annotations

import json
import math
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.message import Message
from email.parser import BytesParser
from email import policy
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import yaml

from lqvc import io
from lqvc.config import load_config
from lqvc.media_tools import find_media_tool


ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = ROOT / "product-ui"
OUTPUT_ROOT = ROOT / "outputs" / "jobs"
INCOMING_ROOT = ROOT / "outputs" / ".incoming"
DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024 * 1024
SUPPORTED_TYPES = {".mp4", ".mov", ".mkv", ".avi"}
TERMINAL_STATES = {"succeeded", "failed", "cancelled"}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class JobCancelled(Exception):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _finite_number(value, label: str) -> float:
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value)):
        raise ApiError(422, "invalid_config", f"{label} must be a finite number.")
    return float(value)


class _MultipartReader:
    """Small streaming multipart reader; video payloads are written in chunks."""

    def __init__(self, stream, content_length: int):
        self.stream = stream
        self.remaining = content_length
        self.buffer = bytearray()

    def _fill(self) -> bool:
        if self.remaining <= 0:
            return False
        chunk = self.stream.read(min(64 * 1024, self.remaining))
        if not chunk:
            raise ApiError(400, "incomplete_upload", "The multipart request ended unexpectedly.")
        self.remaining -= len(chunk)
        self.buffer.extend(chunk)
        return True

    def readline(self, maximum: int = 32 * 1024) -> bytes:
        while True:
            newline = self.buffer.find(b"\n")
            if newline >= 0:
                if newline + 1 > maximum:
                    raise ApiError(400, "invalid_multipart", "A multipart header is too large.")
                line = bytes(self.buffer[:newline + 1])
                del self.buffer[:newline + 1]
                return line
            if len(self.buffer) > maximum:
                raise ApiError(400, "invalid_multipart", "A multipart header is too large.")
            if not self._fill():
                if self.buffer:
                    line = bytes(self.buffer)
                    self.buffer.clear()
                    return line
                return b""

    def copy_until(self, marker: bytes, sink, maximum: int) -> int:
        written = 0
        keep = max(0, len(marker) - 1)
        while True:
            position = self.buffer.find(marker)
            if position >= 0:
                chunk = bytes(self.buffer[:position])
                written += len(chunk)
                if written > maximum:
                    raise ApiError(413, "upload_too_large", "The uploaded video exceeds the size limit.")
                sink.write(chunk)
                del self.buffer[:position + len(marker)]
                return written

            safe_size = max(0, len(self.buffer) - keep)
            if safe_size:
                chunk = bytes(self.buffer[:safe_size])
                written += len(chunk)
                if written > maximum:
                    raise ApiError(413, "upload_too_large", "The uploaded video exceeds the size limit.")
                sink.write(chunk)
                del self.buffer[:safe_size]
            if not self._fill():
                raise ApiError(400, "invalid_multipart", "The multipart boundary was not found.")


def read_multipart(stream, content_length: int, content_type: str, temp_path: Path,
                   max_upload_bytes: int):
    header = Message()
    header["content-type"] = content_type
    boundary = header.get_param("boundary", header="content-type")
    if not boundary:
        raise ApiError(400, "invalid_multipart", "A multipart boundary is required.")
    boundary_bytes = boundary.encode("ascii", errors="strict")
    reader = _MultipartReader(stream, content_length)
    if reader.readline() != b"--" + boundary_bytes + b"\r\n":
        raise ApiError(400, "invalid_multipart", "The multipart body has an invalid opening boundary.")

    upload_name = None
    config_text = None
    marker = b"\r\n--" + boundary_bytes
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            header_lines = bytearray()
            while True:
                line = reader.readline()
                if not line:
                    raise ApiError(400, "invalid_multipart", "A multipart part is missing its body.")
                if line in {b"\r\n", b"\n"}:
                    break
                header_lines.extend(line)
            part = BytesParser(policy=policy.default).parsebytes(bytes(header_lines) + b"\r\n")
            disposition = part.get("content-disposition")
            if not disposition:
                raise ApiError(400, "invalid_multipart", "A multipart part is missing Content-Disposition.")
            part_header = Message()
            part_header["content-disposition"] = disposition
            field_name = part_header.get_param("name", header="content-disposition", unquote=True)
            filename = part_header.get_filename()

            if field_name == "video" and filename:
                if upload_name is not None:
                    raise ApiError(400, "invalid_multipart", "Only one video file may be submitted.")
                upload_name = str(filename)
                with temp_path.open("wb") as sink:
                    reader.copy_until(marker, sink, max_upload_bytes)
            else:
                field_buffer = BytesIO()
                reader.copy_until(marker, field_buffer, 1024 * 1024)
                if field_name == "config":
                    if config_text is not None:
                        raise ApiError(400, "invalid_multipart", "Only one config field may be submitted.")
                    try:
                        config_text = field_buffer.getvalue().decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise ApiError(400, "invalid_config", "The config field must be UTF-8 JSON.") from exc

            suffix = reader.readline()
            if suffix == b"--\r\n" or suffix == b"--":
                break
            if suffix != b"\r\n":
                raise ApiError(400, "invalid_multipart", "A multipart part has an invalid closing boundary.")

        if not upload_name:
            raise ApiError(400, "missing_video", "The video form field is required.")
        if config_text is None:
            raise ApiError(400, "missing_config", "The config form field is required.")
        try:
            config = json.loads(config_text)
        except json.JSONDecodeError as exc:
            raise ApiError(400, "invalid_config", "The config field must contain valid JSON.") from exc
        return upload_name, config
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


class JobManager:
    def __init__(self, max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES):
        self.max_upload_bytes = max_upload_bytes
        self.lock = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lqvc-gpu-job")
        self.base_config = load_config(ROOT / "configs" / "default.yaml")
        self._restore_jobs()

    def _restore_jobs(self) -> None:
        """Restore persisted job records and mark interrupted work as failed."""
        if not OUTPUT_ROOT.is_dir():
            return
        for work_dir in sorted(OUTPUT_ROOT.iterdir()):
            if not work_dir.is_dir():
                continue
            manifest_path = work_dir / "manifest.json"
            state_path = work_dir / "job.json"
            output_path = work_dir / "enhanced.mp4"
            caption_path = work_dir / "caption.json"
            source_candidates = sorted(work_dir.glob("source.*"))
            if not source_candidates or not (manifest_path.is_file() or state_path.is_file()):
                continue
            try:
                manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                            if manifest_path.is_file() else {})
                saved_state = (json.loads(state_path.read_text(encoding="utf-8"))
                               if state_path.is_file() else {})
                input_info = manifest.get("input") or {}
                selection = manifest.get("selection") or {}
                config_path = work_dir / "job_config.yaml"
                saved_config = (yaml.safe_load(config_path.read_text(encoding="utf-8"))
                                if config_path.is_file() else {})
                saved_config = saved_config if isinstance(saved_config, dict) else {}
                source_path = source_candidates[0]
                config = saved_state.get("config")
                config = config if isinstance(config, dict) else None
                if config is not None:
                    config.setdefault("stages", {}).setdefault("identity_tracking", False)
                    config.setdefault("stages", {}).setdefault("keyframe_preview", False)
                saved_clip = config.get("clip") or {} if config else {}
                saved_source = config.get("source") or {} if config else {}
                fps = float(input_info.get("fps") or saved_clip.get("fps")
                            or saved_source.get("fps") or 0)
                if fps <= 0:
                    try:
                        fps = float(io.probe_video(source_path).get("fps") or 0)
                    except Exception:
                        fps = 0

                if config is None:
                    start_frame = int(selection.get("start_frame", 0))
                    end_frame = int(selection.get(
                        "effective_end_frame",
                        selection.get("requested_end_frame", start_frame),
                    ))
                    if fps <= 0:
                        continue
                    enhance = saved_config.get("enhance") or {}
                    config = {
                        "stages": {
                            "super_resolution": bool((enhance.get("sr") or {}).get("enabled")),
                            "face_enhancement": bool((enhance.get("face") or {}).get("enabled")),
                            "caption": bool((saved_config.get("caption") or {}).get("enabled")),
                            "keyframe_preview": False,
                        },
                        "clip": {
                            "start_seconds": start_frame / fps,
                            "end_seconds": end_frame / fps,
                            "start_frame": start_frame,
                            "end_frame": end_frame,
                            "fps": fps,
                            "single_frame": start_frame == end_frame,
                        },
                        "caption": saved_config.get("caption") or {},
                        "face": saved_config.get("enhance", {}).get("face", {})
                        if isinstance(saved_config.get("enhance"), dict) else {},
                        "source": input_info,
                    }
                clip = config.get("clip") or {}
                if fps > 0:
                    clip.setdefault("fps", fps)
                config["clip"] = clip

                started_at = saved_state.get("created_at") or manifest.get("started_at") or utc_now()
                updated_at = saved_state.get("updated_at") or manifest.get("completed_at") or started_at
                status = saved_state.get("status") or manifest.get("status")
                error = saved_state.get("error") or manifest.get("error")
                if status in {"queued", "running"}:
                    status = "failed"
                    error = "本机服务在任务处理中重启，任务未自动续跑。请重新提交。"
                    updated_at = utc_now()
                if status == "partial":
                    status = "failed"
                if status not in TERMINAL_STATES:
                    status = "succeeded" if (
                        output_path.is_file() or caption_path.is_file()
                        or (work_dir / "identity_run.json").is_file()
                        or (work_dir / "keyframe_preview.json").is_file()
                    ) else "failed"
                    if status == "failed" and not error:
                        error = "任务记录不完整，未找到可恢复的处理结果。"

                progress = saved_state.get("progress")
                if not isinstance(progress, dict):
                    progress = {"stage": status, "percent": 100 if status == "succeeded" else 0}
                try:
                    progress_percent = int(progress.get("percent", 0))
                except (TypeError, ValueError):
                    progress_percent = 0
                if status == "succeeded":
                    progress = {"stage": "completed", "percent": 100, "indeterminate": False}
                elif status in {"failed", "cancelled"}:
                    progress = {
                        "stage": status if progress.get("stage") in {"queued", "running"} else str(progress.get("stage", status)),
                        "percent": min(99, max(0, progress_percent)),
                        "indeterminate": False,
                    }
                else:
                    progress["indeterminate"] = bool(progress.get("indeterminate", False))

                job = {
                    "job_id": work_dir.name,
                    "status": status,
                    "created_at": started_at,
                    "updated_at": updated_at,
                    "input_name": saved_state.get("input_name") or manifest.get("input_name") or source_path.name,
                    "input_path": source_path,
                    "work_dir": work_dir,
                    "state_path": state_path,
                    "config": config,
                    "config_path": config_path,
                    "output_path": output_path,
                    "caption_path": caption_path,
                    "identity_tracks_path": work_dir / "identity_tracks.jsonl",
                    "identity_summary_path": work_dir / "identity_summary.jsonl",
                    "identity_run_path": work_dir / "identity_run.json",
                    "keyframe_preview_path": work_dir / "keyframe_preview.json",
                    "keyframe_preview_dir": work_dir / "keyframes",
                    "manifest_path": manifest_path,
                    "progress": progress,
                    "error": error,
                    "result": None,
                    "process": None,
                    "cancel_event": threading.Event(),
                    "future": None,
                }
                if (status == "succeeded" or output_path.is_file() or caption_path.is_file()
                        or (work_dir / "identity_run.json").is_file()
                        or (work_dir / "keyframe_preview.json").is_file()):
                    job["result"] = self._build_result(job)
                if not state_path.is_file() or saved_state.get("status") in {"queued", "running"}:
                    self._persist_job(job)
                self.jobs[job["job_id"]] = job
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, yaml.YAMLError, AttributeError):
                continue

    def _persist_job(self, job: dict) -> None:
        """Atomically save the user-facing job state beside its local artifacts."""
        path = job["state_path"]
        payload = {
            "version": 1,
            "job_id": job["job_id"],
            "status": job["status"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "input_name": job["input_name"],
            "progress": job["progress"],
            "error": job["error"],
            "config": job["config"],
        }
        temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def capabilities(self) -> dict:
        config = self.base_config
        sr_path = ROOT / config["enhance"]["sr"].get("model_path", "")
        face_path = ROOT / config["enhance"]["face"].get("model_path", "")
        identity_detector = ROOT / "weights" / "identity" / "face_detection_yunet_2023mar.onnx"
        identity_recognizer = ROOT / "weights" / "identity" / "face_recognition_sface_2021dec.onnx"
        identity_ready = identity_detector.is_file() and identity_recognizer.is_file()
        keyframe_preview_ready = identity_ready
        caption_ready = all(find_spec(name) is not None for name in ("transformers", "qwen_vl_utils"))
        return {
            "api_version": "1.0",
            "service_status": "ready",
            "device": config["project"]["device"],
            "max_concurrent_jobs": 1,
            "stages": {
                "super_resolution": {
                    "available": sr_path.is_file(),
                    "methods": ["realesrgan"] if sr_path.is_file() else [],
                },
                "face_enhancement": {
                    "available": face_path.is_file(),
                    "methods": ["codeformer"] if face_path.is_file() else [],
                },
                "caption": {
                    "available": caption_ready,
                    "methods": ["qwen2vl"] if caption_ready else [],
                },
                "identity_tracking": {
                    "available": identity_ready,
                    "methods": ["yunet_sface_anonymous"] if identity_ready else [],
                },
                "keyframe_preview": {
                    "available": keyframe_preview_ready,
                    "methods": ["track_ranked_keyframe_preview"] if keyframe_preview_ready else [],
                },
            },
            "limits": {
                "max_upload_bytes": self.max_upload_bytes,
                "supported_video_types": sorted(ext.lstrip(".") for ext in SUPPORTED_TYPES),
            },
        }

    def _normalize_config(self, source_path: Path, config: dict) -> dict:
        if not isinstance(config, dict):
            raise ApiError(422, "invalid_config", "The config must be a JSON object.")
        stages = config.get("stages")
        if not isinstance(stages, dict):
            raise ApiError(422, "invalid_config", "The stages field must be an object.")
        stage_values = {
            "super_resolution": stages.get("super_resolution", False),
            "face_enhancement": stages.get("face_enhancement", False),
            "caption": stages.get("caption", False),
            "identity_tracking": stages.get("identity_tracking", False),
            "keyframe_preview": stages.get("keyframe_preview", False),
        }
        if any(not isinstance(value, bool) for value in stage_values.values()):
            raise ApiError(422, "invalid_config", "Stage selections must be booleans.")
        if not any(stage_values.values()):
            raise ApiError(422, "invalid_config", "Select at least one processing stage.")

        capabilities = self.capabilities()["stages"]
        for name, enabled in stage_values.items():
            if enabled and not capabilities[name]["available"]:
                raise ApiError(422, "stage_unavailable", f"The {name} stage is not ready on this machine.")

        try:
            metadata = io.probe_video(source_path)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ApiError(422, "invalid_video", f"The uploaded file is not a readable video: {exc}") from exc
        timing = io.probe_video_timing(source_path)
        metadata.update(timing)
        if metadata["frame_count"] < 1 or not metadata["duration_seconds"]:
            raise ApiError(422, "invalid_video", "The video frame count or duration could not be determined.")
        clip = config.get("clip", {})
        if not isinstance(clip, dict):
            raise ApiError(422, "invalid_config", "The clip selection must be an object.")
        start_seconds = _finite_number(clip.get("start_seconds", 0), "clip.start_seconds")
        end_seconds = _finite_number(clip.get("end_seconds", metadata["duration_seconds"]), "clip.end_seconds")
        duration = metadata["duration_seconds"]
        if start_seconds < 0 or end_seconds < start_seconds:
            raise ApiError(422, "invalid_range", "The clip range must have a non-negative start and end >= start.")
        browser_duration_tolerance = max(0.5, 2 / metadata["fps"])
        if (start_seconds > duration + browser_duration_tolerance
                or end_seconds > duration + browser_duration_tolerance):
            raise ApiError(422, "invalid_range", f"The clip range exceeds the {duration:.3f}s source video.")
        start_seconds = min(start_seconds, duration)
        end_seconds = min(end_seconds, duration)

        nominal_fps = metadata.get("nominal_fps") or metadata["fps"]
        padding = max(0.5, 3 / max(nominal_fps, 1.0))
        timing_start = max(0.0, start_seconds - padding)
        timing_end = min(duration, end_seconds + padding)
        timestamps = []
        try:
            timestamps = io.probe_frame_timestamps(source_path, timing_start, timing_end)
        except (OSError, RuntimeError, ValueError) as exc:
            if metadata.get("is_vfr"):
                raise ApiError(422, "invalid_video_timestamps",
                               f"Could not map the selected interval in this variable-frame-rate video: {exc}") from exc
        vfr_normalize = bool(metadata.get("is_vfr") or io.has_variable_frame_timing(timestamps))
        if vfr_normalize:
            stream_start_time = float(metadata.get("stream_start_time") or 0.0)
            relative_timestamps = [timestamp - stream_start_time for timestamp in timestamps]
            selected_frames = [
                index for index, timestamp in enumerate(relative_timestamps)
                if start_seconds - 1e-6 <= timestamp <= end_seconds + 1e-6
            ]
            if selected_frames:
                start_frame = min(metadata["frame_count"] - 1,
                                  int(math.floor(relative_timestamps[selected_frames[0]] * metadata["fps"] + 1e-6)))
                end_frame = min(metadata["frame_count"] - 1,
                                int(math.floor(relative_timestamps[selected_frames[-1]] * metadata["fps"] + 1e-6)))
            else:
                nearest = min(
                    range(len(relative_timestamps)),
                    key=lambda index: abs(relative_timestamps[index] - start_seconds),
                )
                start_frame = end_frame = min(
                    metadata["frame_count"] - 1,
                    int(math.floor(relative_timestamps[nearest] * metadata["fps"] + 1e-6)),
                )
            single_frame = math.isclose(start_seconds, end_seconds, abs_tol=1e-9)
        else:
            start_frame = min(metadata["frame_count"] - 1,
                              int(math.floor(start_seconds * metadata["fps"] + 1e-6)))
            end_frame = min(metadata["frame_count"] - 1,
                            int(math.floor(end_seconds * metadata["fps"] + 1e-6)))
            if end_frame < start_frame:
                end_frame = start_frame
            single_frame = start_frame == end_frame

        caption = config.get("caption", {})
        face = config.get("face", {})
        tracking = config.get("tracking", {})
        if not isinstance(caption, dict) or not isinstance(face, dict) or not isinstance(tracking, dict):
            raise ApiError(422, "invalid_config", "Caption, face, and tracking settings must be objects.")
        max_frames = caption.get("max_frames", self.base_config["caption"].get("max_frames", 16))
        max_tokens = caption.get("max_new_tokens", self.base_config["caption"].get("max_new_tokens", 128))
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or not 1 <= max_frames <= 128:
            raise ApiError(422, "invalid_config", "caption.max_frames must be between 1 and 128.")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 512:
            raise ApiError(422, "invalid_config", "caption.max_new_tokens must be between 1 and 512.")
        face_threshold = _finite_number(face.get("confidence_threshold", 0.65), "face.confidence_threshold")
        face_fidelity = _finite_number(face.get("fidelity", 0.7), "face.fidelity")
        if not 0 <= face_threshold <= 1 or not 0 <= face_fidelity <= 1:
            raise ApiError(422, "invalid_config", "Face threshold and fidelity must be between 0 and 1.")
        detector = face.get("detector", "retinaface_resnet50")
        if detector not in {"retinaface_resnet50", "retinaface_mobile0.25"}:
            raise ApiError(422, "invalid_config", "Unsupported face detector.")
        language = caption.get("language", "zh")
        if language not in {"zh", "en"}:
            raise ApiError(422, "invalid_config", "caption.language must be 'zh' or 'en'.")

        detection_score = _finite_number(
            tracking.get("detection_score_threshold", 0.8), "tracking.detection_score_threshold"
        )
        embedding_threshold = _finite_number(
            tracking.get("embedding_threshold", 0.45), "tracking.embedding_threshold"
        )
        iou_threshold = _finite_number(tracking.get("iou_threshold", 0.2), "tracking.iou_threshold")
        max_gap_frames = tracking.get("max_gap_frames", 48)
        sample_every_frames = tracking.get("sample_every_frames", 5)
        relink_enabled = tracking.get("relink_enabled", False)
        relink_max_gap_frames = tracking.get("relink_max_gap_frames", 300)
        if not isinstance(relink_enabled, bool):
            raise ApiError(422, "invalid_config", "tracking.relink_enabled must be a boolean.")
        relink_embedding_threshold = (
            _finite_number(tracking.get("relink_embedding_threshold", 0.9),
                           "tracking.relink_embedding_threshold")
            if relink_enabled else None
        )
        relink_margin = _finite_number(tracking.get("relink_margin", 0.05), "tracking.relink_margin")
        if not 0 <= detection_score <= 1:
            raise ApiError(422, "invalid_config", "tracking.detection_score_threshold must be between 0 and 1.")
        if not -1 <= embedding_threshold <= 1:
            raise ApiError(422, "invalid_config", "tracking.embedding_threshold must be between -1 and 1.")
        if not 0 <= iou_threshold <= 1:
            raise ApiError(422, "invalid_config", "tracking.iou_threshold must be between 0 and 1.")
        if not isinstance(max_gap_frames, int) or isinstance(max_gap_frames, bool) or not 0 <= max_gap_frames <= 10000:
            raise ApiError(422, "invalid_config", "tracking.max_gap_frames must be an integer from 0 through 10000.")
        if (not isinstance(sample_every_frames, int) or isinstance(sample_every_frames, bool)
                or not 1 <= sample_every_frames <= 240):
            raise ApiError(422, "invalid_config", "tracking.sample_every_frames must be an integer from 1 through 240.")
        if (not isinstance(relink_max_gap_frames, int) or isinstance(relink_max_gap_frames, bool)
                or not 0 <= relink_max_gap_frames <= 10000):
            raise ApiError(422, "invalid_config", "tracking.relink_max_gap_frames must be an integer from 0 through 10000.")
        if relink_embedding_threshold is not None and not -1 <= relink_embedding_threshold <= 1:
            raise ApiError(422, "invalid_config", "tracking.relink_embedding_threshold must be between -1 and 1.")
        if not 0 <= relink_margin <= 2:
            raise ApiError(422, "invalid_config", "tracking.relink_margin must be between 0 and 2.")
        if relink_enabled and relink_max_gap_frames <= max_gap_frames:
            raise ApiError(422, "invalid_config", "tracking.relink_max_gap_frames must exceed tracking.max_gap_frames.")

        normalized = dict(config)
        normalized["stages"] = stage_values
        normalized["clip"] = {
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "fps": nominal_fps if vfr_normalize else metadata["fps"],
            "single_frame": single_frame,
            "vfr_normalize": vfr_normalize,
            "processing_fps": nominal_fps if vfr_normalize else None,
            "processing_duration_seconds": (
                max(1 / nominal_fps, end_seconds - start_seconds + 1 / nominal_fps)
                if vfr_normalize else None
            ),
        }
        normalized["source"] = metadata
        normalized["caption"] = {**caption, "max_frames": max_frames,
                                 "max_new_tokens": max_tokens, "language": language}
        normalized["face"] = {**face, "confidence_threshold": face_threshold,
                              "fidelity": face_fidelity, "detector": detector}
        normalized["tracking"] = {
            **tracking,
            "detection_score_threshold": detection_score,
            "embedding_threshold": embedding_threshold,
            "iou_threshold": iou_threshold,
            "max_gap_frames": max_gap_frames,
            "sample_every_frames": sample_every_frames,
            "relink_enabled": relink_enabled,
            "relink_embedding_threshold": relink_embedding_threshold,
            "relink_max_gap_frames": relink_max_gap_frames if relink_enabled else 0,
            "relink_margin": relink_margin,
        }
        return normalized

    def create_job(self, temp_path: Path, upload_name: str, config: dict) -> dict:
        filename = upload_name.replace("\\", "/").rsplit("/", 1)[-1]
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_TYPES:
            raise ApiError(422, "unsupported_video", f"Unsupported video extension: {suffix or '(none)'}.")
        typed_temp_path = temp_path.with_suffix(suffix)
        os.replace(temp_path, typed_temp_path)
        try:
            normalized = self._normalize_config(typed_temp_path, config)
        except BaseException:
            typed_temp_path.unlink(missing_ok=True)
            raise
        job_id = uuid4().hex
        work_dir = OUTPUT_ROOT / job_id
        work_dir.mkdir(parents=True, exist_ok=False)
        input_path = work_dir / f"source{suffix}"
        try:
            os.replace(typed_temp_path, input_path)
            pipeline_config = self._build_pipeline_config(normalized)
            config_path = work_dir / "job_config.yaml"
            config_path.write_text(yaml.safe_dump(pipeline_config, sort_keys=False), encoding="utf-8")
        except BaseException:
            typed_temp_path.unlink(missing_ok=True)
            shutil.rmtree(work_dir, ignore_errors=True)
            raise
        job = {
            "job_id": job_id,
            "status": "queued",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "input_name": filename,
            "input_path": input_path,
            "work_dir": work_dir,
            "state_path": work_dir / "job.json",
            "config": normalized,
            "config_path": config_path,
            "output_path": work_dir / "enhanced.mp4",
            "caption_path": work_dir / "caption.json",
            "identity_tracks_path": work_dir / "identity_tracks.jsonl",
            "identity_summary_path": work_dir / "identity_summary.jsonl",
            "identity_run_path": work_dir / "identity_run.json",
            "keyframe_preview_path": work_dir / "keyframe_preview.json",
            "keyframe_preview_dir": work_dir / "keyframes",
            "manifest_path": work_dir / "manifest.json",
            "progress": {"stage": "queued", "percent": 0, "indeterminate": False},
            "error": None,
            "result": None,
            "process": None,
            "cancel_event": threading.Event(),
            "future": None,
        }
        with self.lock:
            self.jobs[job_id] = job
            self._persist_job(job)
            job["future"] = self.executor.submit(self._execute, job_id)
            return self._public(job)

    def _build_pipeline_config(self, config: dict) -> dict:
        result = load_config(ROOT / "configs" / "default.yaml")
        stages = config["stages"]
        result["enhance"]["sr"]["enabled"] = stages["super_resolution"]
        result["enhance"]["face"]["enabled"] = stages["face_enhancement"]
        result["enhance"]["face"]["det_model"] = config["face"]["detector"]
        result["enhance"]["face"]["confidence_threshold"] = config["face"]["confidence_threshold"]
        result["enhance"]["face"]["weight"] = config["face"]["fidelity"]
        result["caption"]["enabled"] = stages["caption"]
        result["caption"]["max_frames"] = config["caption"]["max_frames"]
        result["caption"]["max_new_tokens"] = config["caption"]["max_new_tokens"]
        result["caption"]["language"] = config["caption"]["language"]
        return result

    def _steps(self, job: dict) -> list[tuple[str, list[str]]]:
        config = job["config"]
        stages = config["stages"]
        clip = config["clip"]
        start = str(clip["start_frame"])
        end = str(clip["end_frame"])
        device = str(self.base_config["project"]["device"])
        python = sys.executable
        script = ROOT / "scripts"
        input_path = str(job["input_path"])
        output_path = str(job["output_path"])
        config_path = str(job["config_path"])
        caption_config = config["caption"]
        if clip.get("vfr_normalize"):
            start = "0"
            end = str(max(0, int(job.get("processing_frame_count", 1)) - 1))
        input_path = str(job.get("processing_input_path", job["input_path"]))
        progress_interval = str(max(1, math.ceil((int(end) - int(start) + 1) / 50)))

        keyframe_enabled = bool(stages.get("keyframe_preview"))
        if keyframe_enabled:
            # The keyframe worker applies only the selected restoration stages to stills.
            # Keep all enhancement off the full video interval.
            steps = []
        elif stages["super_resolution"] and stages["face_enhancement"]:
            command = [
                python, str(script / "enhance_sr_face_video_stream.py"),
                "--input", input_path, "--output", output_path,
                "--manifest", str(job["manifest_path"]), "--config", config_path,
                "--device", device, "--start-frame", start, "--end-frame", end,
                "--progress-interval", progress_interval,
                "--all-frames",
            ]
            if stages["caption"]:
                command += ["--caption", "--caption-max-frames", str(caption_config["max_frames"]),
                            "--caption-max-new-tokens", str(caption_config["max_new_tokens"])]
            label = "增强与描述" if stages["caption"] else "SR 与 CodeFormer"
            steps = [(label, command)]
        else:
            steps = []
            if stages["super_resolution"]:
                steps.append(("超分辨率增强", [
                    python, str(script / "enhance_sr_video_stream.py"),
                    "--input", input_path, "--output", output_path,
                    "--config", config_path, "--device", device,
                    "--start-frame", start, "--end-frame", end, "--all-frames",
                    "--progress-interval", progress_interval,
                ]))
            elif stages["face_enhancement"]:
                steps.append(("人脸复原", [
                    python, str(script / "enhance_face_video_stream.py"),
                    "--input", input_path, "--output", output_path,
                    "--config", config_path, "--device", device,
                    "--start-frame", start, "--end-frame", end,
                    "--progress-interval", progress_interval,
                ]))

            if stages["caption"]:
                steps.append(("视频描述", [
                    python, str(script / "caption_video.py"),
                    "--input", output_path if (stages["super_resolution"] or stages["face_enhancement"]) else input_path,
                    "--output", str(job["caption_path"]), "--config", config_path,
                    "--device", device, "--max-frames", str(caption_config["max_frames"]),
                    "--max-new-tokens", str(caption_config["max_new_tokens"]),
                    *([] if (stages["super_resolution"] or stages["face_enhancement"])
                      else ["--start-frame", start, "--end-frame", end]),
                ]))

        if stages.get("identity_tracking"):
            tracking = config["tracking"]
            identity_start = "0" if clip.get("vfr_normalize") else str(clip["start_frame"])
            identity_end = end
            steps.append(("匿名人脸轨迹", [
                python, str(script / "track_video_faces.py"),
                "--input", input_path,
                "--media-id", job["job_id"],
                "--output-jsonl", str(job["identity_tracks_path"]),
                "--track-summary-jsonl", str(job["identity_summary_path"]),
                "--run-json", str(job["identity_run_path"]),
                "--start-frame", identity_start,
                "--end-frame", identity_end,
                "--detection-score-threshold", str(tracking["detection_score_threshold"]),
                "--embedding-threshold", str(tracking["embedding_threshold"]),
                "--iou-threshold", str(tracking["iou_threshold"]),
                "--max-gap-frames", str(tracking["max_gap_frames"]),
                "--sample-every-frames", str(tracking["sample_every_frames"]),
                *(
                    ["--relink-embedding-threshold", str(tracking["relink_embedding_threshold"]),
                     "--relink-max-gap-frames", str(tracking["relink_max_gap_frames"]),
                     "--relink-margin", str(tracking["relink_margin"])]
                    if tracking.get("relink_embedding_threshold") is not None else []
                ),
            ]))
        if stages.get("keyframe_preview"):
            tracking = config["tracking"]
            preview_interval = (
                1 if clip.get("single_frame")
                else max(1, round(float(clip["fps"])))
            )
            steps.append(("关键帧预览", [
                python, str(script / "preview_video_keyframes.py"),
                "--input", input_path,
                "--output-dir", str(job["keyframe_preview_dir"]),
                "--manifest", str(job["keyframe_preview_path"]),
                "--config", config_path,
                "--device", device,
                "--start-frame", start,
                "--end-frame", end,
                "--sample-every-frames", str(preview_interval),
                "--max-keyframes", "8",
                "--detection-score-threshold", str(tracking["detection_score_threshold"]),
                "--embedding-threshold", str(tracking["embedding_threshold"]),
                "--iou-threshold", str(tracking["iou_threshold"]),
                "--max-gap-frames", str(max(tracking["max_gap_frames"], preview_interval * 3)),
            ]))
            if stages.get("caption"):
                steps.append(("关键帧视频描述", [
                    python, str(script / "caption_video.py"),
                    "--input", input_path,
                    "--output", str(job["caption_path"]), "--config", config_path,
                    "--device", device, "--max-frames", str(caption_config["max_frames"]),
                    "--max-new-tokens", str(caption_config["max_new_tokens"]),
                    "--frames-manifest", str(job["keyframe_preview_path"]),
                    "--frames-directory", str(job["keyframe_preview_dir"]),
                ]))
        return steps

    def _normalize_vfr_input(self, job: dict) -> Path:
        """Convert the selected VFR time range to a lossless CFR working clip."""
        ffmpeg = find_media_tool("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required to process variable-frame-rate video ranges.")

        clip = job["config"]["clip"]
        fps = float(clip["processing_fps"])
        duration = float(clip["processing_duration_seconds"])
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(duration) or duration <= 0:
            raise RuntimeError("The selected variable-frame-rate range has invalid timing metadata.")

        output_path = job["work_dir"] / "normalized-vfr.mkv"
        partial_path = job["work_dir"] / "normalized-vfr.partial.mkv"
        partial_path.unlink(missing_ok=True)
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-ss", f"{clip['start_seconds']:.9f}", "-i", str(job["input_path"]),
            "-t", f"{duration:.9f}",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", f"fps={fps:.12g}", "-fps_mode", "cfr",
            "-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-avoid_negative_ts", "make_zero", str(partial_path),
        ]
        self._run_command(job, "归一化变帧率选区", command, 5, 10)
        if not partial_path.is_file() or partial_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg did not produce a normalized video clip.")
        os.replace(partial_path, output_path)
        metadata = io.probe_video(output_path)
        frame_count = int(metadata.get("frame_count") or 0)
        if frame_count < 1:
            output_path.unlink(missing_ok=True)
            raise RuntimeError("The normalized video clip contains no decodable frames.")
        job["processing_frame_count"] = frame_count
        return output_path

    def _set_progress(self, job: dict, stage: str, percent: int,
                      indeterminate: bool = False) -> None:
        with self.lock:
            job["progress"] = {
                "stage": stage,
                "percent": min(99, max(0, percent)),
                "indeterminate": bool(indeterminate),
            }
            job["updated_at"] = utc_now()
            self._persist_job(job)

    @staticmethod
    def _parse_progress_line(line: str) -> tuple[str, int, int] | tuple[str, str] | None:
        frame_match = re.search(r"\bprocessed\s+(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
        if frame_match:
            return "frames", int(frame_match.group(1)), int(frame_match.group(2))
        step_match = re.search(r"\bprogress\s+(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
        if step_match:
            return "steps", int(step_match.group(1)), int(step_match.group(2))
        phase_match = re.search(r"\[phase\]\s+([a-z0-9_]+)", line, re.IGNORECASE)
        if phase_match:
            return "phase", phase_match.group(1).lower()
        return None

    def _run_command(self, job: dict, stage: str, command: list[str],
                     start_percent: int, end_percent: int) -> None:
        if job["cancel_event"].is_set():
            raise JobCancelled()
        self._set_progress(job, stage, start_percent, indeterminate=True)
        log_path = job["work_dir"] / "worker.log"
        log_offset = log_path.stat().st_size if log_path.is_file() else 0
        with log_path.open("ab") as log:
            process_options = {}
            if os.name == "nt":
                process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            process = subprocess.Popen(
                command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, shell=False, **process_options,
            )
            with self.lock:
                job["process"] = process
            while True:
                try:
                    with log_path.open("rb") as progress_log:
                        progress_log.seek(log_offset)
                        new_output = progress_log.read()
                        log_offset = progress_log.tell()
                except OSError:
                    new_output = b""
                for line in new_output.decode("utf-8", errors="replace").splitlines():
                    parsed = self._parse_progress_line(line)
                    if parsed is None:
                        continue
                    if parsed[0] == "phase":
                        phase_labels = {
                            "caption_model_load": "加载描述模型",
                            "caption_generation": "生成视频描述",
                        }
                        phase = parsed[1]
                        with self.lock:
                            current_percent = job["progress"]["percent"]
                        self._set_progress(
                            job,
                            f"{stage} · {phase_labels.get(phase, phase)}",
                            current_percent,
                            indeterminate=True,
                        )
                        continue
                    progress_type, completed_frames, total_frames = parsed
                    if total_frames <= 0:
                        continue
                    ratio = min(1.0, max(0.0, completed_frames / total_frames))
                    progress_percent = start_percent + int((end_percent - start_percent) * ratio)
                    progress_percent = min(max(start_percent, end_percent - 1), progress_percent)
                    self._set_progress(
                        job,
                        (f"{stage} · {completed_frames}/{total_frames} 帧"
                         if progress_type == "frames"
                         else f"{stage} · 阶段 {completed_frames}/{total_frames}"),
                        progress_percent,
                        indeterminate=False,
                    )
                if process.poll() is not None:
                    break
                if job["cancel_event"].wait(0.25):
                    try:
                        if os.name == "nt":
                            process.send_signal(signal.CTRL_BREAK_EVENT)
                        else:
                            process.terminate()
                        process.wait(timeout=5)
                    except (OSError, subprocess.TimeoutExpired):
                        process.kill()
                        process.wait()
                    with self.lock:
                        job["process"] = None
                    raise JobCancelled()
            with self.lock:
                job["process"] = None
            if job["cancel_event"].is_set():
                raise JobCancelled()
            if process.returncode != 0:
                try:
                    with log_path.open("rb") as log_read:
                        log_read.seek(0, os.SEEK_END)
                        size = log_read.tell()
                        log_read.seek(max(0, size - 16 * 1024))
                        details = log_read.read().decode("utf-8", errors="replace")[-4000:]
                except OSError:
                    details = ""
                raise RuntimeError(details.strip() or f"Processing command exited {process.returncode}.")

    def _execute(self, job_id: str) -> None:
        with self.lock:
            job = self.jobs[job_id]
            if job["status"] == "cancelled":
                return
            job["status"] = "running"
            job["updated_at"] = utc_now()
            self._persist_job(job)
        normalized_path = job["work_dir"] / "normalized-vfr.mkv"
        partial_path = job["work_dir"] / "normalized-vfr.partial.mkv"
        try:
            if job["config"]["clip"].get("vfr_normalize"):
                job["processing_input_path"] = self._normalize_vfr_input(job)
            steps = self._steps(job)
            total = max(1, len(steps))
            stage_start = 10 if job["config"]["clip"].get("vfr_normalize") else 5
            for index, (stage, command) in enumerate(steps):
                start_percent = stage_start + int((90 - stage_start) * index / total)
                end_percent = stage_start + int((90 - stage_start) * (index + 1) / total)
                self._run_command(job, stage, command, start_percent, end_percent)
                self._set_progress(job, stage, end_percent)
            if job["cancel_event"].is_set():
                raise JobCancelled()
            result = self._build_result(job)
            with self.lock:
                job["result"] = result
                job["status"] = "succeeded"
                job["progress"] = {"stage": "completed", "percent": 100, "indeterminate": False}
                job["updated_at"] = utc_now()
                self._persist_job(job)
            self._write_fallback_manifest(job)
        except JobCancelled:
            with self.lock:
                job["status"] = "cancelled"
                job["progress"] = {
                    "stage": "cancelled",
                    "percent": job["progress"]["percent"],
                    "indeterminate": False,
                }
                job["updated_at"] = utc_now()
                self._persist_job(job)
            self._write_fallback_manifest(job)
        except Exception as exc:
            with self.lock:
                job["status"] = "failed"
                job["error"] = str(exc)[-4000:]
                job["progress"] = {"stage": "failed", "percent": job["progress"]["percent"]}
                job["progress"]["indeterminate"] = False
                job["updated_at"] = utc_now()
                try:
                    if (job["output_path"].is_file() or job["caption_path"].is_file()
                            or job["identity_run_path"].is_file()
                            or job["keyframe_preview_path"].is_file()):
                        job["result"] = self._build_result(job)
                except Exception:
                    job["result"] = None
                self._persist_job(job)
            self._write_fallback_manifest(job)
        finally:
            job.pop("processing_input_path", None)
            job.pop("processing_frame_count", None)
            normalized_path.unlink(missing_ok=True)
            partial_path.unlink(missing_ok=True)

    def _write_fallback_manifest(self, job: dict) -> None:
        """Persist a common run summary when a stage script did not write one."""
        manifest_path = job["manifest_path"]
        if manifest_path.is_file():
            return

        config = job["config"]
        clip = config.get("clip") or {}
        input_info = config.get("source") or {}
        output_info = None
        if job["output_path"].is_file():
            try:
                output_info = io.probe_video(job["output_path"])
            except Exception:
                output_info = None

        source_audio = None
        output_audio = None
        if job["output_path"].is_file():
            try:
                source_audio = io.has_audio_stream(job["input_path"])
                output_audio = io.has_audio_stream(job["output_path"])
            except Exception:
                pass
        if source_audio is False:
            audio_status = "no_source_audio"
        elif source_audio is True and output_audio is True:
            audio_status = "preserved"
        elif source_audio is True and output_audio is False:
            audio_status = "missing"
        else:
            audio_status = "unverified"

        caption_payload = None
        if job["caption_path"].is_file():
            try:
                caption_payload = json.loads(job["caption_path"].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                caption_payload = None

        output = None
        if job["output_path"].is_file():
            output = {
                "path": str(job["output_path"]),
                **(output_info or {}),
                "audio_status": audio_status,
                "source_audio_preserved": source_audio is True and output_audio is True,
            }
        manifest = {
            "run_id": job["job_id"],
            "status": job["status"],
            "started_at": job["created_at"],
            "completed_at": job["updated_at"],
            "input_name": job["input_name"],
            "input": {"path": str(job["input_path"]), **input_info},
            "processing_mode": "api_selected_range",
            "selection": {
                "start_frame": clip.get("start_frame"),
                "requested_end_frame": clip.get("end_frame"),
                "effective_end_frame": clip.get("end_frame"),
                "end_frame_inclusive": True,
                "processed_frames": (output_info or {}).get("frame_count"),
            },
            "device": self.base_config["project"]["device"],
            "stage_selection": dict(config.get("stages", {})),
            "output": output,
            "caption": (caption_payload or {}).get("caption"),
            "caption_frame_count": (caption_payload or {}).get("caption_frame_count"),
            "error": job["error"],
        }
        try:
            io.write_manifest(manifest, manifest_path)
        except Exception as exc:
            try:
                with (job["work_dir"] / "worker.log").open("a", encoding="utf-8") as log:
                    log.write(f"Could not write API run manifest: {type(exc).__name__}: {exc}\n")
            except OSError:
                pass

    def _build_result(self, job: dict) -> dict:
        caption_text = None
        caption_payload = None
        if job["caption_path"].is_file():
            caption_payload = json.loads(job["caption_path"].read_text(encoding="utf-8"))
            caption_text = caption_payload.get("caption")
        elif job["manifest_path"].is_file():
            caption_payload = json.loads(job["manifest_path"].read_text(encoding="utf-8"))
            caption_text = caption_payload.get("caption")
        video_exists = job["output_path"].is_file()
        source_exists = job["input_path"].is_file()
        identity_run = None
        if job["identity_run_path"].is_file():
            try:
                identity_run = json.loads(job["identity_run_path"].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                identity_run = None
        tracks_exist = job["identity_tracks_path"].is_file()
        summary_exist = job["identity_summary_path"].is_file()
        relink = (identity_run or {}).get("cross_shot_relink") or {}
        keyframe_payload = None
        if job["keyframe_preview_path"].is_file():
            try:
                keyframe_payload = json.loads(job["keyframe_preview_path"].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                keyframe_payload = None
        keyframes = []
        for item in (keyframe_payload or {}).get("keyframes", []):
            if not isinstance(item, dict):
                continue
            original_file = item.get("original_file")
            enhanced_file = item.get("enhanced_file")
            if (not isinstance(original_file, str) or not isinstance(enhanced_file, str)
                    or Path(original_file).name != original_file
                    or Path(enhanced_file).name != enhanced_file):
                continue
            base_url = f"/api/v1/jobs/{job['job_id']}/result/keyframes"
            keyframes.append({
                **item,
                "original_url": f"{base_url}/{original_file}",
                "enhanced_url": f"{base_url}/{enhanced_file}",
            })
        return {
            "job_id": job["job_id"],
            "clip": job["config"]["clip"],
            "video_url": f"/api/v1/jobs/{job['job_id']}/result/video" if video_exists else None,
            "video_available": video_exists,
            "frame_url": f"/api/v1/jobs/{job['job_id']}/result/frame" if video_exists else None,
            "source_video_url": f"/api/v1/jobs/{job['job_id']}/source/video" if source_exists else None,
            "source_video_available": source_exists,
            "stages": dict(job["config"].get("stages", {})),
            "caption": caption_text,
            "caption_input_mode": caption_payload.get("input_mode") if caption_payload else None,
            "caption_frame_count": (
                caption_payload.get("caption_frame_count", caption_payload.get("sampled_frame_count"))
                if caption_payload else None
            ),
            "identity_tracking": {
                "available": tracks_exist,
                "tracks_url": (
                    f"/api/v1/jobs/{job['job_id']}/result/identity/tracks" if tracks_exist else None
                ),
                "summary_url": (
                    f"/api/v1/jobs/{job['job_id']}/result/identity/summary" if summary_exist else None
                ),
                "tracks_observed": (identity_run or {}).get("tracks_observed"),
                "frames_processed": (identity_run or {}).get("frames_processed"),
                "detections_total": (identity_run or {}).get("detections_total"),
                "reconnections": relink.get("reconnections", 0),
                "mode": (identity_run or {}).get("mode"),
            },
            "keyframe_preview": {
                "available": keyframe_payload is not None,
                "tracks_observed": (keyframe_payload or {}).get("tracks_observed", 0),
                "selected_count": len(keyframes),
                "frame_width": (keyframe_payload or {}).get("frame_width"),
                "frame_height": (keyframe_payload or {}).get("frame_height"),
                "restoration": (keyframe_payload or {}).get("restoration"),
                "sample_every_frames": (keyframe_payload or {}).get("sample_every_frames"),
                "keyframes": keyframes,
                "note": (keyframe_payload or {}).get("note"),
            },
        }

    def _public(self, job: dict) -> dict:
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "input_name": job["input_name"],
            "progress": dict(job["progress"]),
            "error": job["error"],
            "result_available": job["result"] is not None,
        }

    def get_job(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            return self._public(job)

    def list_jobs(self) -> list[dict]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda job: job["created_at"], reverse=True)
            return [self._public(job) for job in jobs[:50]]

    def cancel_job(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            if job["status"] in TERMINAL_STATES:
                raise ApiError(409, "invalid_job_state", "A finished job cannot be cancelled.")
            job["cancel_event"].set()
            if job["status"] == "queued" and job["future"] and job["future"].cancel():
                job["status"] = "cancelled"
                job["progress"] = {"stage": "cancelled", "percent": 0, "indeterminate": False}
                job["updated_at"] = utc_now()
                self._persist_job(job)
        return self.get_job(job_id)

    def retry_job(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            if job["status"] not in {"failed", "cancelled"}:
                raise ApiError(409, "invalid_job_state", "Only failed or cancelled jobs can be retried.")
            if not job["input_path"].is_file():
                raise ApiError(404, "source_not_found", "The original video is no longer available.")
            input_name = job["input_name"]
            config = dict(job["config"])
            source_path = job["input_path"]

        INCOMING_ROOT.mkdir(parents=True, exist_ok=True)
        temporary_path = INCOMING_ROOT / f"{uuid4().hex}.upload"
        try:
            shutil.copyfile(source_path, temporary_path)
            return self.create_job(temporary_path, input_name, config)
        except OSError as exc:
            temporary_path.unlink(missing_ok=True)
            raise ApiError(500, "retry_source_copy_failed", f"Could not prepare the original video for retry: {exc}") from exc

    def get_result(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            if job["result"] is None:
                raise ApiError(409, "result_not_ready", "The job has no completed result yet.")
            return dict(job["result"])

    def result_video_path(self, job_id: str) -> Path:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            if job["result"] is None or not job["output_path"].is_file():
                raise ApiError(404, "result_not_found", "This job has no downloadable video output.")
            return job["output_path"]

    def identity_artifact_path(self, job_id: str, artifact: str) -> Path:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            if job["result"] is None:
                raise ApiError(409, "result_not_ready", "The job has no completed result yet.")
            path = {
                "tracks": job["identity_tracks_path"],
                "summary": job["identity_summary_path"],
            }.get(artifact)
            if path is None or not path.is_file():
                raise ApiError(404, "result_not_found", "This job has no identity tracking artifact.")
            return path

    def keyframe_artifact_path(self, job_id: str, filename: str) -> Path:
        if Path(filename).name != filename or not filename.lower().endswith(".jpg"):
            raise ApiError(404, "result_not_found", "This keyframe image does not exist.")
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            if job["result"] is None or not job["keyframe_preview_path"].is_file():
                raise ApiError(409, "result_not_ready", "The keyframe preview is not ready.")
            try:
                payload = json.loads(job["keyframe_preview_path"].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ApiError(404, "result_not_found", "The keyframe preview manifest is unavailable.") from exc
            allowed = {
                item.get(key)
                for item in payload.get("keyframes", [])
                if isinstance(item, dict)
                for key in ("original_file", "enhanced_file")
            }
            if filename not in allowed:
                raise ApiError(404, "result_not_found", "This keyframe image does not exist.")
            root = job["keyframe_preview_dir"].resolve()
            path = (root / filename).resolve()
            try:
                path.relative_to(root)
            except ValueError as exc:
                raise ApiError(404, "result_not_found", "This keyframe image does not exist.") from exc
            if not path.is_file():
                raise ApiError(404, "result_not_found", "This keyframe image does not exist.")
            return path

    def source_video_path(self, job_id: str) -> Path:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise ApiError(404, "job_not_found", "The requested job does not exist.")
            if not job["input_path"].is_file():
                raise ApiError(404, "source_not_found", "This job has no source video available.")
            return job["input_path"]

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


class ProductRequestHandler(SimpleHTTPRequestHandler):
    manager: JobManager

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_ROOT), **kwargs)

    def _send_json(self, status: int, payload: dict) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _send_api_error(self, error: ApiError) -> None:
        self._send_json(error.status, {"error": {"code": error.code, "message": str(error)}})

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            if path == "/api/v1/capabilities":
                self._send_json(200, self.manager.capabilities())
                return
            if path == "/api/v1/jobs":
                self._send_json(200, {"jobs": self.manager.list_jobs()})
                return
            parts = path.strip("/").split("/")
            if len(parts) == 4 and parts[:2] == ["api", "v1"] and parts[2] == "jobs":
                self._send_json(200, self.manager.get_job(parts[3]))
                return
            if len(parts) == 5 and parts[:2] == ["api", "v1"] and parts[2] == "jobs" and parts[4] == "result":
                self._send_json(200, self.manager.get_result(parts[3]))
                return
            if (len(parts) == 6 and parts[:2] == ["api", "v1"] and parts[2] == "jobs"
                    and parts[4:] == ["result", "video"]):
                self._send_video(self.manager.result_video_path(parts[3]))
                return
            if (len(parts) == 6 and parts[:2] == ["api", "v1"] and parts[2] == "jobs"
                    and parts[4:] == ["result", "frame"]):
                self._send_preview_frame(self.manager.result_video_path(parts[3]))
                return
            if (len(parts) == 7 and parts[:2] == ["api", "v1"] and parts[2] == "jobs"
                    and parts[4:6] == ["result", "identity"]
                    and parts[6] in {"tracks", "summary"}):
                self._send_artifact(
                    self.manager.identity_artifact_path(parts[3], parts[6]),
                    f"{parts[3]}_identity_{parts[6]}.jsonl",
                )
                return
            if (len(parts) == 7 and parts[:2] == ["api", "v1"] and parts[2] == "jobs"
                    and parts[4:6] == ["result", "keyframes"]):
                self._send_image(self.manager.keyframe_artifact_path(parts[3], parts[6]))
                return
            if (len(parts) == 6 and parts[:2] == ["api", "v1"] and parts[2] == "jobs"
                    and parts[4:] == ["source", "video"]):
                self._send_video(self.manager.source_video_path(parts[3]))
                return
            if path.startswith("/api/"):
                raise ApiError(404, "route_not_found", "The API route does not exist.")
            super().do_GET()
        except ApiError as exc:
            self._send_api_error(exc)

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path.rstrip("/")
        try:
            if path == "/api/v1/jobs":
                self._create_job()
                return
            parts = path.strip("/").split("/")
            if (len(parts) == 5 and parts[:2] == ["api", "v1"] and parts[2] == "jobs"
                    and parts[4] == "cancel"):
                self._send_json(200, self.manager.cancel_job(parts[3]))
                return
            if (len(parts) == 5 and parts[:2] == ["api", "v1"] and parts[2] == "jobs"
                    and parts[4] == "retry"):
                self._send_json(202, self.manager.retry_job(parts[3]))
                return
            raise ApiError(404, "route_not_found", "The API route does not exist.")
        except ApiError as exc:
            self._send_api_error(exc)
        except ValueError as exc:
            self._send_api_error(ApiError(400, "invalid_request", str(exc)))
        except OSError as exc:
            print(f"[product-api] storage failure: {exc}")
            self._send_api_error(ApiError(500, "storage_error", "The local service could not store this task."))
        except Exception as exc:
            print(f"[product-api] request failed: {type(exc).__name__}: {exc}")
            self._send_api_error(ApiError(500, "server_error", "The local job service could not create the task."))

    def _create_job(self) -> None:
        raw_length = self.headers.get("Content-Length")
        try:
            content_length = int(raw_length or "0")
        except ValueError as exc:
            raise ApiError(400, "invalid_request", "Content-Length must be an integer.") from exc
        if content_length <= 0:
            raise ApiError(400, "invalid_request", "The request body is empty.")
        if content_length > self.manager.max_upload_bytes + 2 * 1024 * 1024:
            raise ApiError(413, "upload_too_large", "The uploaded request exceeds the size limit.")
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("multipart/form-data"):
            raise ApiError(415, "unsupported_media_type", "POST /jobs requires multipart/form-data.")
        temp_path = INCOMING_ROOT / f"{uuid4().hex}.upload"
        try:
            upload_name, config = read_multipart(
                self.rfile, content_length, content_type, temp_path,
                self.manager.max_upload_bytes,
            )
            job = self.manager.create_job(temp_path, upload_name, config)
        finally:
            temp_path.unlink(missing_ok=True)
        self._send_json(202, job)

    def _send_video(self, path: Path) -> None:
        file_size = path.stat().st_size
        start = 0
        end = file_size - 1
        status = 200
        range_header = self.headers.get("Range")
        if range_header:
            range_value = range_header.removeprefix("bytes=").strip()
            left, separator, right = range_value.partition("-")
            try:
                if not range_header.startswith("bytes=") or not separator or "," in range_value:
                    raise ValueError
                if left:
                    start = int(left)
                    end = int(right) if right else file_size - 1
                else:
                    suffix_length = int(right)
                    if suffix_length <= 0:
                        raise ValueError
                    start = max(0, file_size - suffix_length)
                    end = file_size - 1
                if start < 0 or start >= file_size or end < start:
                    raise ValueError
                end = min(end, file_size - 1)
                status = 206
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

        content_length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        self.send_header("Content-Disposition", f'inline; filename="{path.name}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as source:
            source.seek(start)
            remaining = content_length
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _send_artifact(self, path: Path, download_name: str) -> None:
        file_size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Content-Length", str(file_size))
        self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as source:
            shutil.copyfileobj(source, self.wfile, length=1024 * 1024)

    def _send_image(self, path: Path) -> None:
        file_size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(file_size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as source:
            shutil.copyfileobj(source, self.wfile, length=1024 * 1024)

    def _send_preview_frame(self, path: Path) -> None:
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            raise ApiError(500, "preview_unavailable", "The processed video frame could not be decoded.")
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise ApiError(500, "preview_unavailable", "The processed video frame could not be encoded.")
        payload = encoded.tobytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Disposition", 'inline; filename="processed-frame.png"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        print(f"[product-api] {self.address_string()} - {format % args}")


def serve_product(host: str = "127.0.0.1", port: int = 8000,
                  max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> None:
    manager = JobManager(max_upload_bytes=max_upload_bytes)
    handler_type = type("BoundProductRequestHandler", (ProductRequestHandler,), {"manager": manager})
    try:
        server = ThreadingHTTPServer((host, port), handler_type)
    except OSError as exc:
        manager.shutdown()
        raise SystemExit(f"Could not start the local service at http://{host}:{port}/: {exc}") from exc
    try:
        print(f"LQVC product UI and API: http://{host}:{port}/")
        print("Press Ctrl+C to stop the local service.")
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("Stopping LQVC product service...")
    finally:
        server.server_close()
        manager.shutdown()
