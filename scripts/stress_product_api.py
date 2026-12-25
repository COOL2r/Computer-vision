"""Opt-in local API queue smoke/stress runner for short video clips.

Without --submit the script only reads capabilities and job history. Submitting
jobs can run real GPU inference and leaves task artifacts under outputs/jobs.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4


STAGE_NAMES = {
    "sr": "super_resolution",
    "face": "face_enhancement",
    "caption": "caption",
}
MAX_STRESS_VIDEO_BYTES = 256 * 1024 * 1024


def request_json(url: str, method: str = "GET", body: bytes | None = None,
                 content_type: str | None = None, timeout: float = 30) -> dict:
    headers = {"Accept": "application/json"}
    if content_type:
        headers["Content-Type"] = content_type
    request = Request(url, data=body, headers=headers, method=method)
    with urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object from {url}.")
    return payload


def multipart_job(video_path: Path, config: dict) -> tuple[bytes, str]:
    boundary = f"----lqvc-stress-{time.time_ns()}"
    mime_type = mimetypes.guess_type(video_path.name)[0] or "application/octet-stream"
    config_text = json.dumps(config, ensure_ascii=False)
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"video\"; filename=\"{video_path.name}\"\r\n".encode(),
        f"Content-Type: {mime_type}\r\n\r\n".encode(),
        video_path.read_bytes(),
        b"\r\n",
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"config\"\r\n\r\n{config_text}\r\n".encode("utf-8"),
        f"--{boundary}--\r\n".encode(),
    ])
    return body, f"multipart/form-data; boundary={boundary}"


def gpu_memory_snapshot() -> dict:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        result = subprocess.run(
            [executable, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
        devices = []
        for line in result.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) == 2:
                devices.append({"index": fields[0], "used_mib": int(fields[1])})
        return {"available": bool(devices), "devices": devices}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"available": False, "reason": str(exc)}


def system_memory_snapshot() -> dict:
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            query = kernel32.GlobalMemoryStatusEx
            query.argtypes = [ctypes.POINTER(MemoryStatusEx)]
            query.restype = wintypes.BOOL
            if not query(ctypes.byref(status)):
                raise OSError(ctypes.get_last_error(), "GlobalMemoryStatusEx failed")
            return {
                "available": True,
                "total_mib": round(status.ullTotalPhys / (1024 * 1024), 1),
                "available_mib": round(status.ullAvailPhys / (1024 * 1024), 1),
                "used_percent": int(status.dwMemoryLoad),
            }

        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            values = {}
            for line in meminfo.read_text(encoding="ascii").splitlines():
                key, separator, value = line.partition(":")
                if separator and key in {"MemTotal", "MemAvailable"}:
                    values[key] = int(value.strip().split()[0])
            if values.get("MemTotal") and values.get("MemAvailable") is not None:
                return {
                    "available": True,
                    "total_mib": round(values["MemTotal"] / 1024, 1),
                    "available_mib": round(values["MemAvailable"] / 1024, 1),
                    "used_percent": round(100 * (1 - values["MemAvailable"] / values["MemTotal"]), 1),
                }
        return {"available": False, "reason": "system memory API unavailable"}
    except (OSError, ValueError, AttributeError) as exc:
        return {"available": False, "reason": str(exc)}


def resource_snapshot() -> dict:
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_memory_snapshot(),
        "system_memory": system_memory_snapshot(),
    }


def summarize_resources(samples: list[dict]) -> dict:
    gpu_peaks: dict[str, int] = {}
    minimum_available = None
    total_memory = None
    for sample in samples:
        gpu = sample.get("gpu") or {}
        for device in gpu.get("devices", []):
            index = str(device.get("index"))
            used = device.get("used_mib")
            if isinstance(used, int):
                gpu_peaks[index] = max(gpu_peaks.get(index, 0), used)
        memory = sample.get("system_memory") or {}
        if memory.get("available"):
            available = memory.get("available_mib")
            if isinstance(available, (int, float)):
                minimum_available = available if minimum_available is None else min(minimum_available, available)
            if isinstance(memory.get("total_mib"), (int, float)):
                total_memory = memory["total_mib"]
    return {
        "sample_count": len(samples),
        "peak_gpu_memory_used_mib": gpu_peaks or None,
        "minimum_system_memory_available_mib": minimum_available,
        "system_memory_total_mib": total_memory,
    }


def save_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--submit", action="store_true",
                        help="submit real processing jobs; may consume GPU time and disk space")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--start-seconds", type=float)
    parser.add_argument("--end-seconds", type=float)
    parser.add_argument("--stages", nargs="+", choices=sorted(STAGE_NAMES))
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--report", type=Path,
                        help="write task timings and sampled GPU/system memory metrics to JSON")
    args = parser.parse_args()
    if args.report and not args.submit:
        parser.error("--report is only available with --submit")

    base_url = args.base_url.rstrip("/")
    api_url = f"{base_url}/api/v1"
    try:
        capabilities = request_json(f"{api_url}/capabilities")
        jobs = request_json(f"{api_url}/jobs").get("jobs", [])
        print(f"Backend: {capabilities.get('service_status')} | device target: {capabilities.get('device')}")
        print(f"Existing persisted jobs: {len(jobs)}")
        if not args.submit:
            print("Read-only check complete. Pass --submit with a short video to run inference stress jobs.")
            return 0

        if args.video is None or not args.video.is_file():
            parser.error("--submit requires an existing --video file")
        if args.video.stat().st_size > MAX_STRESS_VIDEO_BYTES:
            parser.error("stress video must be 256 MB or smaller")
        if not args.stages:
            parser.error("--submit requires --stages (sr, face, and/or caption)")
        if (args.start_seconds is None or args.end_seconds is None
                or args.start_seconds < 0 or args.end_seconds <= args.start_seconds
                or args.end_seconds - args.start_seconds > 60):
            parser.error("--submit requires a valid interval no longer than 60 seconds")
        if not 1 <= args.jobs <= 20:
            parser.error("--jobs must be between 1 and 20")
        if args.poll_seconds <= 0 or args.timeout_seconds <= 0:
            parser.error("poll and timeout values must be positive")
        stages = {name: short_name in args.stages for short_name, name in STAGE_NAMES.items()}
        available = capabilities.get("stages", {})
        unavailable = [short_name for short_name in args.stages
                       if not available.get(STAGE_NAMES[short_name], {}).get("available")]
        if unavailable:
            parser.error(f"requested stages are not available: {', '.join(unavailable)}")

        config = {
            "preset": "stress-smoke",
            "stages": stages,
            "caption": {"max_frames": 4, "max_new_tokens": 32, "language": "zh"},
            "face": {"detector": "retinaface_resnet50", "restorer": "CodeFormer",
                     "confidence_threshold": 0.65, "fidelity": 0.7},
            "clip": {"start_seconds": args.start_seconds, "end_seconds": args.end_seconds,
                     "single_frame": False},
        }
        body, content_type = multipart_job(args.video, config)
        started = time.monotonic()
        resource_samples = [resource_snapshot()]
        submitted: dict[str, float] = {}
        for index in range(args.jobs):
            job = request_json(f"{api_url}/jobs", "POST", body, content_type, timeout=120)
            job_id = job.get("job_id")
            if not job_id:
                raise RuntimeError("The API did not return a job_id.")
            submitted[job_id] = time.monotonic()
            print(f"Submitted {index + 1}/{args.jobs}: {job_id}")

        completed: dict[str, dict] = {}
        task_durations: dict[str, float] = {}
        while len(completed) < len(submitted):
            resource_samples.append(resource_snapshot())
            for job_id in submitted:
                if job_id in completed:
                    continue
                job = request_json(f"{api_url}/jobs/{job_id}")
                if job.get("status") in {"succeeded", "failed", "cancelled"}:
                    completed[job_id] = job
                    elapsed = time.monotonic() - submitted[job_id]
                    task_durations[job_id] = elapsed
                    print(f"{job_id}: {job.get('status')} in {elapsed:.1f}s")
                    if job.get("error"):
                        print(f"  {job['error']}")
            if len(completed) < len(submitted):
                if time.monotonic() - started > args.timeout_seconds:
                    print("Timed out while waiting; submitted jobs remain in the local queue.", file=sys.stderr)
                    return 2
                time.sleep(args.poll_seconds)

        elapsed_total = time.monotonic() - started
        successful = sum(job.get("status") == "succeeded" for job in completed.values())
        failed = len(completed) - successful
        print(f"Queue run finished: {successful} succeeded, {failed} failed/cancelled, {elapsed_total:.1f}s total.")
        resource_samples.append(resource_snapshot())
        resource_summary = summarize_resources(resource_samples)
        if resource_summary["peak_gpu_memory_used_mib"]:
            print(f"Peak GPU memory used (MiB): {resource_summary['peak_gpu_memory_used_mib']}")
        else:
            print("GPU memory metrics unavailable (nvidia-smi not found or query failed).")
        if resource_summary["minimum_system_memory_available_mib"] is not None:
            print(
                "Minimum system memory available: "
                f"{resource_summary['minimum_system_memory_available_mib']} MiB"
            )
        if args.report:
            report = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "base_url": base_url,
                "video_name": args.video.name,
                "clip": {"start_seconds": args.start_seconds, "end_seconds": args.end_seconds},
                "stages": args.stages,
                "requested_jobs": args.jobs,
                "successful_jobs": successful,
                "failed_or_cancelled_jobs": failed,
                "total_elapsed_seconds": round(elapsed_total, 3),
                "tasks": [
                    {
                        "job_id": job_id,
                        "status": job.get("status"),
                        "elapsed_seconds": round(task_durations[job_id], 3),
                        "error": job.get("error"),
                    }
                    for job_id, job in completed.items()
                ],
                "resource_summary": resource_summary,
                "resource_samples": resource_samples,
            }
            save_report(args.report, report)
            print(f"Report written: {args.report.resolve()}")
        return 0 if failed == 0 else 1
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
        print(f"Stress runner failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
