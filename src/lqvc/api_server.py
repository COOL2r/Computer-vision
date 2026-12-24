"""Local HTTP API and static product UI server for LQVC jobs."""
from __future__ import annotations

import json
import math
import mimetypes
import os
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

    def capabilities(self) -> dict:
        config = self.base_config
        sr_path = ROOT / config["enhance"]["sr"].get("model_path", "")
        face_path = ROOT / config["enhance"]["face"].get("model_path", "")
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
        }
        if any(not isinstance(value, bool) for value in stage_values.values()):
            raise ApiError(422, "invalid_config", "Stage selections must be booleans.")
        if not any(stage_values.values()):
            raise ApiError(422, "invalid_config", "Select at least one processing stage.")

        capabilities = self.capabilities()["stages"]
        for name, enabled in stage_values.items():
            if enabled and not capabilities[name]["available"]:
                raise ApiError(422, "stage_unavailable", f"The {name} stage is not ready on this machine.")

        metadata = io.probe_video(source_path)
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

        start_frame = min(metadata["frame_count"] - 1, int(math.floor(start_seconds * metadata["fps"] + 1e-6)))
        end_frame = min(metadata["frame_count"] - 1, int(math.floor(end_seconds * metadata["fps"] + 1e-6)))
        if end_frame < start_frame:
            end_frame = start_frame

        caption = config.get("caption", {})
        face = config.get("face", {})
        if not isinstance(caption, dict) or not isinstance(face, dict):
            raise ApiError(422, "invalid_config", "Caption and face settings must be objects.")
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

        normalized = dict(config)
        normalized["stages"] = stage_values
        normalized["clip"] = {
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "single_frame": start_frame == end_frame,
        }
        normalized["source"] = metadata
        normalized["caption"] = {**caption, "max_frames": max_frames,
                                 "max_new_tokens": max_tokens, "language": language}
        normalized["face"] = {**face, "confidence_threshold": face_threshold,
                              "fidelity": face_fidelity, "detector": detector}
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
            "config": normalized,
            "config_path": config_path,
            "output_path": work_dir / "enhanced.mp4",
            "caption_path": work_dir / "caption.json",
            "manifest_path": work_dir / "manifest.json",
            "progress": {"stage": "queued", "percent": 0},
            "error": None,
            "result": None,
            "process": None,
            "cancel_event": threading.Event(),
            "future": None,
        }
        with self.lock:
            self.jobs[job_id] = job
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

        if stages["super_resolution"] and stages["face_enhancement"]:
            command = [
                python, str(script / "enhance_sr_face_video_stream.py"),
                "--input", input_path, "--output", output_path,
                "--manifest", str(job["manifest_path"]), "--config", config_path,
                "--device", device, "--start-frame", start, "--end-frame", end,
                "--all-frames",
            ]
            if stages["caption"]:
                command += ["--caption", "--caption-max-frames", str(caption_config["max_frames"]),
                            "--caption-max-new-tokens", str(caption_config["max_new_tokens"])]
            label = "增强与描述" if stages["caption"] else "SR 与 CodeFormer"
            return [(label, command)]

        steps = []
        if stages["super_resolution"]:
            steps.append(("超分辨率增强", [
                python, str(script / "enhance_sr_video_stream.py"),
                "--input", input_path, "--output", output_path,
                "--config", config_path, "--device", device,
                "--start-frame", start, "--end-frame", end, "--all-frames",
            ]))
        elif stages["face_enhancement"]:
            steps.append(("人脸复原", [
                python, str(script / "enhance_face_video_stream.py"),
                "--input", input_path, "--output", output_path,
                "--config", config_path, "--device", device,
                "--start-frame", start, "--end-frame", end,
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
        return steps

    def _set_progress(self, job: dict, stage: str, percent: int) -> None:
        with self.lock:
            job["progress"] = {"stage": stage, "percent": min(99, max(0, percent))}
            job["updated_at"] = utc_now()

    def _run_command(self, job: dict, stage: str, command: list[str], percent: int) -> None:
        if job["cancel_event"].is_set():
            raise JobCancelled()
        self._set_progress(job, stage, percent)
        log_path = job["work_dir"] / "worker.log"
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
            while process.poll() is None:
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
        try:
            steps = self._steps(job)
            total = max(1, len(steps))
            for index, (stage, command) in enumerate(steps):
                percent = 5 + int(85 * index / total)
                self._run_command(job, stage, command, percent)
                self._set_progress(job, stage, 5 + int(85 * (index + 1) / total))
            if job["cancel_event"].is_set():
                raise JobCancelled()
            result = self._build_result(job)
            with self.lock:
                job["result"] = result
                job["status"] = "succeeded"
                job["progress"] = {"stage": "completed", "percent": 100}
                job["updated_at"] = utc_now()
        except JobCancelled:
            with self.lock:
                job["status"] = "cancelled"
                job["progress"] = {"stage": "cancelled", "percent": job["progress"]["percent"]}
                job["updated_at"] = utc_now()
        except Exception as exc:
            with self.lock:
                job["status"] = "failed"
                job["error"] = str(exc)[-4000:]
                job["progress"] = {"stage": "failed", "percent": job["progress"]["percent"]}
                job["updated_at"] = utc_now()
                try:
                    if job["output_path"].is_file() or job["caption_path"].is_file():
                        job["result"] = self._build_result(job)
                except Exception:
                    job["result"] = None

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
        return {
            "job_id": job["job_id"],
            "clip": job["config"]["clip"],
            "video_url": f"/api/v1/jobs/{job['job_id']}/result/video" if video_exists else None,
            "video_available": video_exists,
            "caption": caption_text,
            "caption_frame_count": (
                caption_payload.get("caption_frame_count", caption_payload.get("sampled_frame_count"))
                if caption_payload else None
            ),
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
                job["progress"] = {"stage": "cancelled", "percent": 0}
                job["updated_at"] = utc_now()
        return self.get_job(job_id)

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
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Content-Disposition", 'attachment; filename="enhanced.mp4"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as source:
            shutil.copyfileobj(source, self.wfile, length=1024 * 1024)

    def log_message(self, format, *args):
        print(f"[product-api] {self.address_string()} - {format % args}")


def serve_product(host: str = "127.0.0.1", port: int = 8000,
                  max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> None:
    manager = JobManager(max_upload_bytes=max_upload_bytes)
    handler_type = type("BoundProductRequestHandler", (ProductRequestHandler,), {"manager": manager})
    server = ThreadingHTTPServer((host, port), handler_type)
    try:
        print(f"LQVC product UI and API: http://{host}:{port}/")
        print("Press Ctrl+C to stop the local service.")
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("Stopping LQVC product service...")
    finally:
        server.server_close()
        manager.shutdown()
