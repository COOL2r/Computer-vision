"""Stream a bounded preview through the configured 2x SR model."""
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
from lqvc.sr_enhancer import SuperResolver  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--frame-step", type=int, default=1,
                        help="process every Nth source frame")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="zero-based first source frame to process (inclusive)")
    parser.add_argument("--end-frame", type=int, default=None,
                        help="zero-based last source frame to process (inclusive)")
    parser.add_argument("--max-frames", type=int, default=30,
                        help="maximum number of processed frames; default 30")
    parser.add_argument("--all-frames", action="store_true",
                        help="process through end of source instead of stopping at max-frames")
    parser.add_argument("--progress-interval", type=int, default=10)
    args = parser.parse_args()

    if args.frame_step < 1 or args.max_frames < 1 or args.progress_interval < 1:
        raise ValueError("frame-step, max-frames, and progress-interval must be positive.")
    if args.start_frame < 0 or (args.end_frame is not None and args.end_frame < args.start_frame):
        raise ValueError("start-frame must be non-negative and end-frame must be >= start-frame.")

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    if input_path == output_path:
        raise ValueError("Input and output paths must be different.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output: {output_path}")

    config = load_config(args.config)
    sr_config = config["enhance"]["sr"]
    if not sr_config.get("enabled", False):
        raise ValueError("The configured SR stage is disabled.")
    resolver = SuperResolver(
        method=sr_config["method"],
        scale=sr_config.get("scale", 2),
        weights=sr_config.get("model_path"),
        device=args.device or config["project"]["device"],
        tile=sr_config.get("tile", 400),
        tile_pad=sr_config.get("tile_pad", 40),
        fp16=sr_config.get("fp16"),
    )

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frame_count = (
        int(raw_frame_count) if math.isfinite(raw_frame_count) and raw_frame_count > 0 else 0
    )
    if (not math.isfinite(source_fps) or source_fps <= 0
            or not math.isfinite(raw_width) or not math.isfinite(raw_height)
            or raw_width < 1 or raw_height < 1):
        capture.release()
        raise RuntimeError("Input video has invalid frame-rate or dimensions.")
    width, height = int(raw_width), int(raw_height)

    if source_frame_count and args.start_frame >= source_frame_count:
        capture.release()
        raise ValueError(f"start-frame {args.start_frame} is outside the {source_frame_count}-frame video.")
    if source_frame_count and args.end_frame is not None and args.end_frame >= source_frame_count:
        capture.release()
        raise ValueError(f"end-frame {args.end_frame} is outside the {source_frame_count}-frame video.")
    io.seek_video_frame(capture, args.start_frame)

    range_end = args.end_frame if args.end_frame is not None else (
        source_frame_count - 1 if source_frame_count else None
    )
    available = (
        (range_end - args.start_frame) // args.frame_step + 1
        if range_end is not None else None
    )
    target_frames = available if args.all_frames else (
        min(args.max_frames, available) if available is not None else args.max_frames
    )
    output_fps = source_fps / args.frame_step
    output_size = (width * resolver.scale, height * resolver.scale)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(
        f"{output_path.stem}.{uuid4().hex}.partial{output_path.suffix}"
    )
    writer = cv2.VideoWriter(
        str(partial_path), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, output_size
    )
    if not writer.isOpened():
        capture.release()
        partial_path.unlink(missing_ok=True)
        raise OSError(f"Could not open video writer: {partial_path}")

    frame_index = args.start_frame
    processed = 0
    started = perf_counter()
    try:
        while ((range_end is None or frame_index <= range_end)
               and (args.all_frames or processed < args.max_frames)):
            ok, frame = capture.read()
            if not ok:
                break
            if (frame_index - args.start_frame) % args.frame_step == 0:
                enhanced = resolver.enhance_frame(frame)
                if enhanced.shape[:2] != (output_size[1], output_size[0]):
                    raise RuntimeError(
                        f"SR frame {frame_index} has unexpected size {enhanced.shape[1]}x"
                        f"{enhanced.shape[0]}; expected {output_size[0]}x{output_size[1]}."
                    )
                writer.write(enhanced)
                processed += 1
                if processed % args.progress_interval == 0:
                    elapsed = perf_counter() - started
                    rate = processed / elapsed if elapsed else 0.0
                    remaining = (
                        max(0, target_frames - processed) if target_frames is not None else None
                    )
                    eta = remaining / rate if remaining is not None and rate else None
                    eta_text = f"{eta / 60:.1f} min remaining" if eta is not None else "estimating"
                    print(
                        f"processed {processed}/{target_frames or 'all'} sampled frames; "
                        f"{rate:.2f} fps; {eta_text}",
                        flush=True,
                    )
            frame_index += 1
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
        raise RuntimeError("SR preview produced no output frames.")
    audio_duration = processed / output_fps
    if range_end is not None:
        audio_duration = min(audio_duration, (range_end - args.start_frame + 1) / source_fps)
    try:
        audio_result = io.mux_source_audio(
            input_path, partial_path, output_path,
            audio_start_seconds=args.start_frame / source_fps,
            audio_duration_seconds=audio_duration,
        )
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
    elapsed = perf_counter() - started
    print(f"Device: {resolver.device}")
    print(f"Processed {processed} sampled frames in {elapsed / 60:.1f} minutes.")
    print(f"Output: {output_path} ({output_size[0]}x{output_size[1]} at {output_fps:.3f} fps)")
    print(f"Audio: {audio_result['audio_status']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
