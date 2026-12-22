"""Video I/O helpers (OpenCV backend, imported lazily)."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def probe_video(path):
    """Return basic video metadata without decoding the full stream."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0:
            fps = 30.0
        return {
            "fps": fps,
            "frame_count": count,
            "width": width,
            "height": height,
            "duration_seconds": count / fps if count > 0 else None,
        }
    finally:
        cap.release()


def read_frames(path):
    """Return (frames_bgr, fps)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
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

    path = Path(path)
    if len(frames) == 0:
        raise ValueError("Cannot write a video with no frames.")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        if not writer.isOpened():
            raise OSError(f"Cannot open video writer for: {path}")
        for index, frame in enumerate(frames):
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Frame {index} must be a 3-channel image.")
            if frame.shape[:2] != (h, w):
                raise ValueError(
                    f"Frame {index} has size {frame.shape[1]}x{frame.shape[0]}, "
                    f"expected {w}x{h}."
                )
            writer.write(frame)
    finally:
        writer.release()
    if not path.exists() or path.stat().st_size == 0:
        raise OSError(f"Video writer produced no output: {path}")
    return path


def write_manifest(manifest, path):
    """Atomically write a JSON run manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                            suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(manifest, handle, ensure_ascii=False, indent=2, default=str)
        handle.write("\n")
    temporary.replace(path)
    return path
