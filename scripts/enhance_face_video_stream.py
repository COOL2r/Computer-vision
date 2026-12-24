"""Stream a complete video through the CodeFormer face-restoration stage."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.config import load_config  # noqa: E402
from lqvc.face_enhancer import FaceEnhancer  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "face_baseline.yaml"))
    parser.add_argument("--device", default="cuda")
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
    enhancer = FaceEnhancer(
        method=face_cfg["method"],
        weight=face_cfg.get("weight", 0.7),
        det_model=face_cfg.get("det_model", "retinaface_resnet50"),
        confidence_threshold=face_cfg.get("confidence_threshold", 0.65),
        model_path=face_cfg.get("model_path", "weights/CodeFormer/codeformer.pth"),
        face_size=face_cfg.get("face_size", 512),
        min_face_size=face_cfg.get("min_face_size", 32),
        device=args.device,
        gate_by_quality=False,
        temporal_smooth=False,
    )

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = min(frame_count, args.max_frames) if args.max_frames is not None else frame_count
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width < 1 or height < 1:
        capture.release()
        raise RuntimeError("Input video has invalid frame-rate or dimensions.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(f"{output_path.stem}.partial{output_path.suffix}")
    if partial_path.exists():
        capture.release()
        raise FileExistsError(f"Partial output already exists: {partial_path}")
    writer = cv2.VideoWriter(
        str(partial_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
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
                remaining = max(0, target_frames - processed)
                eta = remaining / rate if rate else None
                eta_text = f"{eta / 60:.1f} min remaining" if eta is not None else "estimating"
                print(f"processed {processed}/{target_frames} frames; {rate:.2f} fps; {eta_text}",
                      flush=True)
    except Exception:
        capture.release()
        writer.release()
        raise
    finally:
        capture.release()
        writer.release()

    if processed == 0 or not partial_path.is_file() or partial_path.stat().st_size == 0:
        raise RuntimeError("Video processing produced no output frames.")
    partial_path.replace(output_path)
    elapsed = perf_counter() - started
    print(f"Completed {processed} frames in {elapsed / 60:.1f} minutes.")
    print(f"Output: {output_path}")
    print("Encoding: OpenCV mp4v; source audio is not copied by this writer.")


if __name__ == "__main__":
    main()
