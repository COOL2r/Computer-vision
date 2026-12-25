"""Video I/O helpers (OpenCV backend, imported lazily)."""
from __future__ import annotations

import json
import math
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .media_tools import find_media_tool


def probe_video(path):
    """Return basic video metadata without decoding the full stream."""
    import cv2

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
        count = int(raw_count) if math.isfinite(raw_count) and raw_count > 0 else 0
        width = int(raw_width) if math.isfinite(raw_width) and raw_width > 0 else 0
        height = int(raw_height) if math.isfinite(raw_height) and raw_height > 0 else 0
        if width < 1 or height < 1:
            raise RuntimeError(f"Video reports invalid dimensions: {path}")
        return {
            "fps": fps,
            "frame_count": count,
            "width": width,
            "height": height,
            "duration_seconds": count / fps if count > 0 else None,
        }
    finally:
        cap.release()


def probe_video_timing(path):
    """Return nominal frame rate and flag streams whose timestamps vary materially."""
    ffprobe = find_media_tool("ffprobe")
    if ffprobe is None:
        return {"nominal_fps": None, "is_vfr": False}
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate,r_frame_rate,start_time", "-of", "json", str(path)],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        streams = json.loads(result.stdout).get("streams", [])
        if not streams:
            return {"nominal_fps": None, "is_vfr": False}
        stream = streams[0]
        average_rate = float(Fraction(stream.get("avg_frame_rate", "0/0")))
        nominal_rate = float(Fraction(stream.get("r_frame_rate", "0/0")))
        stream_start_time = float(stream.get("start_time", "0"))
        if not math.isfinite(stream_start_time):
            stream_start_time = 0.0
        if not math.isfinite(nominal_rate) or nominal_rate <= 0:
            nominal_rate = None
        is_vfr = bool(
            nominal_rate and math.isfinite(average_rate) and average_rate > 0
            and abs(average_rate - nominal_rate) / nominal_rate > 0.005
        )
        return {"nominal_fps": nominal_rate, "is_vfr": is_vfr,
                "stream_start_time": stream_start_time}
    except (OSError, subprocess.SubprocessError, ValueError, ZeroDivisionError, json.JSONDecodeError):
        return {"nominal_fps": None, "is_vfr": False, "stream_start_time": 0.0}


def probe_frame_timestamps(path, start_seconds=None, end_seconds=None):
    """Read presentation timestamps, optionally bounded to a selected time window."""
    ffprobe = find_media_tool("ffprobe")
    if ffprobe is None:
        raise RuntimeError("FFprobe is required to inspect video frame timing.")
    command = [ffprobe, "-v", "error", "-select_streams", "v:0"]
    if start_seconds is not None and end_seconds is not None:
        if not math.isfinite(float(start_seconds)) or not math.isfinite(float(end_seconds)) \
                or start_seconds < 0 or end_seconds < start_seconds:
            raise ValueError("Frame timestamp inspection range is invalid.")
        duration = max(0.001, float(end_seconds) - float(start_seconds))
        command += ["-read_intervals", f"{float(start_seconds):.9f}%+{duration:.9f}"]
    command += ["-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path)]
    result = subprocess.run(
        command,
        check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    timestamps = []
    for line in result.stdout.splitlines():
        value = line.partition(",")[0].strip()
        try:
            timestamp = float(value)
        except ValueError:
            continue
        if math.isfinite(timestamp):
            timestamps.append(timestamp)
    if not timestamps:
        raise RuntimeError(f"FFprobe could not read video frame timestamps: {path}")
    return timestamps


def has_variable_frame_timing(timestamps):
    """Detect materially different frame intervals while ignoring timestamp rounding."""
    intervals = [right - left for left, right in zip(timestamps, timestamps[1:])
                 if math.isfinite(right - left) and right > left]
    if len(intervals) < 3:
        return False
    ordered = sorted(intervals)
    median = ordered[len(ordered) // 2]
    threshold = max(0.002, median * 0.01)
    return any(abs(interval - median) > threshold for interval in intervals)


def seek_video_frame(capture, frame_index):
    """Position an OpenCV capture at an absolute, zero-based frame index.

    OpenCV can seek directly for indexed video formats. If the backend rejects
    the seek, decode and discard frames from the current start position so the
    requested frame index remains exact.
    """
    import cv2

    if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
        raise ValueError("frame_index must be a non-negative integer.")
    if frame_index == 0:
        return
    if capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
        return
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for current_index in range(frame_index):
        ok, _ = capture.read()
        if not ok:
            raise RuntimeError(
                f"Could not seek to frame {frame_index}; video ended at frame {current_index}."
            )


def read_frames(path):
    """Return (frames_bgr, fps)."""
    import cv2

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) == 0:
        raise RuntimeError(f"No frames decoded from: {path}")
    return frames, fps


def write_video(frames, fps, path):
    import cv2
    import numpy as np

    path = Path(path)
    if len(frames) == 0:
        raise ValueError("Cannot write a video with no frames.")
    if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}.")
    first = frames[0]
    if not isinstance(first, np.ndarray) or first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Frames must be 3-channel BGR NumPy images.")
    if first.dtype != np.uint8:
        raise ValueError("Frames must use uint8 pixel values in [0, 255].")
    h, w = first.shape[:2]
    if h < 1 or w < 1:
        raise ValueError("Frames cannot be empty.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{uuid4().hex}.partial{path.suffix}")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
    )
    try:
        if not writer.isOpened():
            raise OSError(f"Cannot open video writer for: {temporary}")
        for index, frame in enumerate(frames):
            if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Frame {index} must be a 3-channel BGR NumPy image.")
            if frame.dtype != np.uint8:
                raise ValueError(f"Frame {index} must use uint8 pixel values.")
            if frame.shape[:2] != (h, w):
                raise ValueError(
                    f"Frame {index} has size {frame.shape[1]}x{frame.shape[0]}, "
                    f"expected {w}x{h}."
                )
            writer.write(np.ascontiguousarray(frame))
    except BaseException:
        writer.release()
        temporary.unlink(missing_ok=True)
        raise
    finally:
        writer.release()
    if not temporary.exists() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise OSError(f"Video writer produced no output: {path}")
    try:
        os.replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return path


def has_audio_stream(path):
    """Return whether the first audio stream exists, using ffprobe."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    ffprobe = find_media_tool("ffprobe")
    if ffprobe is None:
        raise RuntimeError(
            "FFprobe is required to inspect source audio. Install FFmpeg (including ffprobe) "
            "or use a video-only workflow."
        )
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=index", "-of", "csv=p=0", str(path),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Could not inspect audio streams in {path}: {exc}") from exc
    if result.returncode != 0:
        details = result.stderr.strip() or f"ffprobe exited with {result.returncode}"
        raise RuntimeError(f"Could not inspect audio streams in {path}: {details}")
    return bool(result.stdout.strip())


def mux_source_audio(
    source_video, video_only_path, output_path, audio_start_seconds=0.0,
    audio_duration_seconds=None,
):
    """Copy the source audio into a processed video and atomically finalize it.

    The processed video stream is copied without re-encoding. Source audio is
    encoded to AAC and truncated at the end of the processed video. When the
    source has no audio, the video-only file is atomically moved to output.
    """
    source_video = Path(source_video).expanduser().resolve()
    video_only_path = Path(video_only_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if not source_video.is_file():
        raise FileNotFoundError(f"Source video does not exist: {source_video}")
    if not video_only_path.is_file() or video_only_path.stat().st_size == 0:
        raise FileNotFoundError(f"Processed video is missing or empty: {video_only_path}")
    if len({source_video, video_only_path, output_path}) != 3:
        raise ValueError("Source, intermediate, and output video paths must be different.")
    if (not isinstance(audio_start_seconds, (int, float))
            or isinstance(audio_start_seconds, bool)
            or not math.isfinite(audio_start_seconds) or audio_start_seconds < 0):
        raise ValueError("audio_start_seconds must be finite and non-negative.")
    if (audio_duration_seconds is not None
            and (not isinstance(audio_duration_seconds, (int, float))
                 or isinstance(audio_duration_seconds, bool)
                 or not math.isfinite(audio_duration_seconds)
                 or audio_duration_seconds <= 0)):
        raise ValueError("audio_duration_seconds must be a positive finite number when provided.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_has_audio = has_audio_stream(source_video)
    if not source_has_audio:
        os.replace(video_only_path, output_path)
        return {"audio_status": "no_source_audio", "source_audio_preserved": False}

    ffmpeg = find_media_tool("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "Source video contains audio, but FFmpeg is not installed. Install FFmpeg "
            "to preserve audio, or choose a video-only workflow."
        )

    temporary = output_path.with_name(
        f"{output_path.stem}.{uuid4().hex}.partial{output_path.suffix}"
    )
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(video_only_path),
    ]
    if audio_start_seconds > 0:
        command += ["-ss", f"{audio_start_seconds:.9f}"]
    command += [
        "-i", str(source_video),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
    ]
    if audio_duration_seconds is not None:
        command += ["-t", f"{audio_duration_seconds:.9f}"]
    if output_path.suffix.lower() in {".mp4", ".m4v", ".mov"}:
        command += ["-movflags", "+faststart"]
    command.append(str(temporary))
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=3600, check=False,
        )
        if result.returncode != 0:
            details = result.stderr.strip() or f"ffmpeg exited with {result.returncode}"
            raise RuntimeError(f"FFmpeg audio mux failed: {details}")
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("FFmpeg audio mux produced no output file.")
        if not has_audio_stream(temporary):
            raise RuntimeError("FFmpeg output is missing the expected audio stream.")
        os.replace(temporary, output_path)
    except (OSError, subprocess.TimeoutExpired, RuntimeError):
        temporary.unlink(missing_ok=True)
        raise
    video_only_path.unlink(missing_ok=True)
    return {"audio_status": "preserved", "source_audio_preserved": True}


def write_video_with_source_audio(frames, fps, source_video, output_path):
    """Write enhanced frames and preserve source audio when present."""
    output_path = Path(output_path).expanduser().resolve()
    video_only_path = output_path.with_name(
        f"{output_path.stem}.{uuid4().hex}.video-only{output_path.suffix}"
    )
    try:
        write_video(frames, fps, video_only_path)
        audio_result = mux_source_audio(source_video, video_only_path, output_path)
    except BaseException:
        video_only_path.unlink(missing_ok=True)
        raise
    return {"path": output_path, **audio_result}


def write_manifest(manifest, path):
    """Atomically write a JSON run manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                            suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, default=str)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path
