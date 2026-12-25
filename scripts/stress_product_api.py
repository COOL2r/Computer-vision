"""Opt-in local API queue smoke/stress runner for short video clips.

Without --submit the script only reads capabilities and job history. Submitting
jobs can run real GPU inference and leaves task artifacts under outputs/jobs.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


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
    args = parser.parse_args()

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
        submitted: dict[str, float] = {}
        for index in range(args.jobs):
            job = request_json(f"{api_url}/jobs", "POST", body, content_type, timeout=120)
            job_id = job.get("job_id")
            if not job_id:
                raise RuntimeError("The API did not return a job_id.")
            submitted[job_id] = time.monotonic()
            print(f"Submitted {index + 1}/{args.jobs}: {job_id}")

        completed: dict[str, dict] = {}
        while len(completed) < len(submitted):
            for job_id in submitted:
                if job_id in completed:
                    continue
                job = request_json(f"{api_url}/jobs/{job_id}")
                if job.get("status") in {"succeeded", "failed", "cancelled"}:
                    completed[job_id] = job
                    elapsed = time.monotonic() - submitted[job_id]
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
        return 0 if failed == 0 else 1
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
        print(f"Stress runner failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
