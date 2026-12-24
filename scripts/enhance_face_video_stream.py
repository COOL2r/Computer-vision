"""Stream a complete video through the CodeFormer face-restoration stage."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc import io  # noqa: E402
from lqvc.config import load_config  # noqa: E402
from lqvc.face_enhancer import FaceEnhancer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "face_baseline.yaml"))
    parser.add_argument("--device", default=None,
                        help="override project.device from the selected config")
    parser.add_argument("--progress-interval", type=int, default=100)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="stop cleanly after this many frames and finalize the output")
    args = parser.parse_args()
    if args.progress_interval < 1:
        raise ValueError("progress-interval must be positive.")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max-frames must be positive when provided.")

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    if input_path == output_path:
        raise ValueError("Input and output paths must be different.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output: {output_path}")

    config = load_config(args.config)
    face_cfg = config["enhance"]["face"]
    if not face_cfg.get("enabled", False):
        raise ValueError("The configured face-restoration stage is disabled.")
    enhancer = FaceEnhancer(
        method=face_cfg["method"],
        weight=face_cfg.get("weight", 0.7),
        det_model=face_cfg.get("det_model", "retinaface_resnet50"),
        confidence_threshold=face_cfg.get("confidence_threshold", 0.65),
        model_path=face_cfg.get("model_path", "weights/CodeFormer/codeformer.pth"),
        face_size=face_cfg.get("face_size", 512),
        min_face_size=face_cfg.get("min_face_size", 32),
        device=args.device or config["project"]["device"],
        temporal_smooth=False,
    )

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")
    raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
    frame_count = (
        int(raw_frame_count) if math.isfinite(raw_frame_count) and raw_frame_count > 0 else 0
    )
    raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target_frames = (
        min(frame_count, args.max_frames) if frame_count > 0 else args.max_frames
    )
    if target_frames is None:
        target_frames = frame_count or None
    if (not math.isfinite(raw_width) or not math.isfinite(raw_height)
            or raw_width < 1 or raw_height < 1):
        capture.release()
        raise RuntimeError("Input video has invalid frame-rate or dimensions.")
    width, height = int(raw_width), int(raw_height)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(
        f"{output_path.stem}.{uuid4().hex}.partial{output_path.suffix}"
    )
    writer = cv2.VideoWriter(
        str(partial_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        partial_path.unlink(missing_ok=True)
        raise OSError(f"Could not open video writer: {partial_path}")

    processed = 0
    started = perf_counter()
    try:
        while True:
            if args.max_frames is not None and processed >= args.max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break
            restored = enhancer.enhance_frame(frame)
            if restored.shape != frame.shape:
                raise RuntimeError(
                    f"Frame {processed} changed size from {frame.shape} to {restored.shape}."
                )
            writer.write(restored)
            processed += 1
            if processed % args.progress_interval == 0:
                elapsed = perf_counter() - started
                rate = processed / elapsed if elapsed else 0.0
                remaining = max(0, target_frames - processed) if target_frames is not None else None
                eta = remaining / rate if remaining is not None and rate else None
                eta_text = f"{eta / 60:.1f} min remaining" if eta is not None else "estimating"
                print(f"processed {processed}/{target_frames} frames; {rate:.2f} fps; {eta_text}",
                      flush=True)
    except BaseException:
        capture.release()
        writer.release()
        partial_path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        writer.release()

    if processed == 0 or not partial_path.is_file() or partial_path.stat().st_size == 0:
        partial_path.unlink(missing_ok=True)
        raise RuntimeError("Video processing produced no output frames.")
    try:
        audio_result = io.mux_source_audio(input_path, partial_path, output_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
    elapsed = perf_counter() - started
    print(f"Completed {processed} frames in {elapsed / 60:.1f} minutes.")
    print(f"Output: {output_path}")
    print(f"Audio: {audio_result['audio_status']}.")


if __name__ == "__main__":
    main()
