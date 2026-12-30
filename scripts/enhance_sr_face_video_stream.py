"""Stream a bounded video preview through SR and then CodeFormer."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc import io  # noqa: E402
from lqvc.config import load_config  # noqa: E402
from lqvc.face_enhancer import FaceEnhancer  # noqa: E402
from lqvc.sr_enhancer import SuperResolver  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", default=None,
                        help="JSON run manifest; defaults to OUTPUT.mp4.manifest.json")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--caption", action="store_true",
                        help="run the configured Qwen captioner on sampled enhanced frames")
    parser.add_argument("--caption-max-frames", type=int, default=None,
                        help="override the number of frames sent to the caption model")
    parser.add_argument("--caption-max-new-tokens", type=int, default=None,
                        help="override the caption token budget")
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

    if min(args.frame_step, args.max_frames, args.progress_interval) < 1:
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
    manifest_path = (
        Path(args.manifest).expanduser().resolve()
        if args.manifest
        else output_path.with_suffix(output_path.suffix + ".manifest.json")
    )
    if manifest_path in {input_path, output_path}:
        raise ValueError("Manifest path must be different from input and output paths.")
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing manifest: {manifest_path}")
    manifest_temp = manifest_path.with_name(f"{manifest_path.name}.{uuid4().hex}.partial")

    config = load_config(args.config)
    sr_cfg = config["enhance"]["sr"]
    face_cfg = config["enhance"]["face"]
    caption_cfg = config["caption"]
    if not sr_cfg.get("enabled", False):
        raise ValueError("The configured SR stage is disabled.")
    if sr_cfg.get("routing", "single") != "single":
        raise ValueError("This preview supports one configured SR model.")
    if not face_cfg.get("enabled", False):
        raise ValueError("The configured face-restoration stage is disabled.")
    if args.caption and not caption_cfg.get("enabled", False):
        raise ValueError("Captioning was requested but caption.enabled is false in the config.")
    caption_max_frames = (
        args.caption_max_frames if args.caption_max_frames is not None
        else caption_cfg.get("max_frames", 16)
    )
    caption_max_new_tokens = (
        args.caption_max_new_tokens if args.caption_max_new_tokens is not None
        else caption_cfg.get("max_new_tokens", 64)
    )
    if args.caption and caption_max_frames < 1:
        raise ValueError("caption-max-frames must be a positive integer.")
    if args.caption and caption_max_new_tokens < 1:
        raise ValueError("caption-max-new-tokens must be a positive integer.")
    caption_character_focus = bool(caption_cfg.get("character_focus", False))
    caption_focus_options = caption_cfg.get("character_focus_options") or {}

    device = args.device or config["project"]["device"]
    run_started_at = datetime.now(timezone.utc)
    run_started = perf_counter()
    run_id = uuid4().hex

    def save_failure_manifest(stage, exc, processed_frames=0, input_metadata=None):
        failure_manifest = {
            "run_id": run_id,
            "status": "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
            "started_at": run_started_at.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "input": {"path": str(input_path), **(input_metadata or {})},
            "config_path": str(Path(args.config).resolve()),
            "device": str(device),
            "processing_mode": "full_video" if args.all_frames else "bounded_preview",
            "frame_step": args.frame_step,
            "frame_limit": None if args.all_frames else args.max_frames,
            "selection": {
                "start_frame": args.start_frame,
                "end_frame": args.end_frame,
                "end_frame_inclusive": True,
            },
            "stages": {
                "failed_stage": stage,
                "frames_processed": processed_frames,
                "total_seconds": round(perf_counter() - run_started, 4),
            },
            "output": {
                "path": str(output_path),
                "available": output_path.is_file(),
                "frame_count": processed_frames,
            },
            "error": f"{type(exc).__name__}: {exc}",
        }
        try:
            io.write_manifest(failure_manifest, manifest_path)
        except Exception as manifest_exc:
            print(f"Could not write failure manifest: {manifest_exc}", file=sys.stderr)

    model_started = perf_counter()
    try:
        resolver = SuperResolver(
            method=sr_cfg["method"],
            scale=sr_cfg.get("scale", 2),
            weights=sr_cfg.get("model_path"),
            device=device,
            tile=sr_cfg.get("tile", 400),
            tile_pad=sr_cfg.get("tile_pad", 40),
            fp16=sr_cfg.get("fp16"),
        )
        face = FaceEnhancer(
            method=face_cfg["method"],
            weight=face_cfg.get("weight", 0.7),
            det_model=face_cfg.get("det_model", "retinaface_resnet50"),
            confidence_threshold=face_cfg.get("confidence_threshold", 0.65),
            model_path=face_cfg.get("model_path", "weights/CodeFormer/codeformer.pth"),
            face_size=face_cfg.get("face_size", 512),
            min_face_size=face_cfg.get("min_face_size", 32),
            device=device,
            temporal_smooth=False,
        )
    except BaseException as exc:
        save_failure_manifest("model_load", exc)
        raise
    model_load_seconds = perf_counter() - model_started

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        exc = RuntimeError(f"Could not open input video: {input_path}")
        save_failure_manifest("video_open", exc)
        raise exc
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_source_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_count = (
        int(raw_source_count)
        if math.isfinite(raw_source_count) and raw_source_count > 0 else 0
    )
    if (not math.isfinite(source_fps) or source_fps <= 0
            or not math.isfinite(raw_width) or not math.isfinite(raw_height)
            or raw_width < 1 or raw_height < 1):
        capture.release()
        exc = RuntimeError("Input video has invalid frame-rate or dimensions.")
        save_failure_manifest("video_metadata", exc)
        raise exc
    width, height = int(raw_width), int(raw_height)

    if source_count and args.start_frame >= source_count:
        capture.release()
        exc = ValueError(f"start-frame {args.start_frame} is outside the {source_count}-frame video.")
        save_failure_manifest("video_range", exc, input_metadata={
            "fps": source_fps, "frame_count": source_count, "width": width, "height": height,
        })
        raise exc
    if source_count and args.end_frame is not None and args.end_frame >= source_count:
        capture.release()
        exc = ValueError(f"end-frame {args.end_frame} is outside the {source_count}-frame video.")
        save_failure_manifest("video_range", exc, input_metadata={
            "fps": source_fps, "frame_count": source_count, "width": width, "height": height,
        })
        raise exc
    try:
        io.seek_video_frame(capture, args.start_frame)
    except BaseException as exc:
        capture.release()
        save_failure_manifest("video_seek", exc, input_metadata={
            "fps": source_fps, "frame_count": source_count, "width": width, "height": height,
        })
        raise

    range_end = args.end_frame if args.end_frame is not None else (
        source_count - 1 if source_count else None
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
    caption_frames = []
    caption_timestamps = []
    caption_sample_indices = set()
    if args.caption:
        caption_target = target_frames if target_frames is not None else args.max_frames
        caption_count = min(caption_target, caption_max_frames)
        caption_sample_indices = set(
            np.linspace(0, max(0, caption_target - 1), num=caption_count, dtype=int).tolist()
        ) if caption_count else set()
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
        exc = OSError(f"Could not open video writer: {partial_path}")
        save_failure_manifest("video_writer", exc)
        raise exc

    frame_index = args.start_frame
    last_processed_frame = None
    processed = 0
    sr_seconds = 0.0
    face_seconds = 0.0
    started = perf_counter()
    try:
        while ((range_end is None or frame_index <= range_end)
               and (args.all_frames or processed < args.max_frames)):
            ok, frame = capture.read()
            if not ok:
                break
            if (frame_index - args.start_frame) % args.frame_step == 0:
                stage_start = perf_counter()
                sr_frame = resolver.enhance_frame(frame)
                sr_seconds += perf_counter() - stage_start
                if sr_frame.shape[:2] != (output_size[1], output_size[0]):
                    raise RuntimeError(
                        f"SR frame {frame_index} is {sr_frame.shape[1]}x{sr_frame.shape[0]}; "
                        f"expected {output_size[0]}x{output_size[1]}."
                    )

                stage_start = perf_counter()
                restored = face.enhance_frame(sr_frame)
                face_seconds += perf_counter() - stage_start
                if restored.shape != sr_frame.shape or restored.dtype != sr_frame.dtype:
                    raise RuntimeError(
                        f"CodeFormer changed frame format: {sr_frame.shape}/{sr_frame.dtype} "
                        f"to {restored.shape}/{restored.dtype}."
                    )
                if args.caption and processed in caption_sample_indices:
                    caption_frames.append(restored.copy())
                    caption_timestamps.append(frame_index / source_fps)
                writer.write(restored)
                processed += 1
                last_processed_frame = frame_index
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
    except BaseException as exc:
        capture.release()
        writer.release()
        partial_path.unlink(missing_ok=True)
        save_failure_manifest(
            "frame_processing", exc, processed,
            {
                "fps": source_fps,
                "frame_count": source_count,
                "width": width,
                "height": height,
            },
        )
        raise
    finally:
        capture.release()
        writer.release()

    if processed == 0 or not partial_path.is_file() or partial_path.stat().st_size == 0:
        partial_path.unlink(missing_ok=True)
        exc = RuntimeError("SR + CodeFormer preview produced no output frames.")
        save_failure_manifest("video_encode", exc, processed)
        raise exc
    audio_duration = processed / output_fps
    if range_end is not None:
        audio_duration = min(audio_duration, (range_end - args.start_frame + 1) / source_fps)
    try:
        audio_result = io.mux_source_audio(
            input_path, partial_path, output_path,
            audio_start_seconds=args.start_frame / source_fps,
            audio_duration_seconds=audio_duration,
        )
    except BaseException as exc:
        partial_path.unlink(missing_ok=True)
        save_failure_manifest(
            "audio_mux", exc, processed,
            {
                "fps": source_fps,
                "frame_count": source_count,
                "width": width,
                "height": height,
            },
        )
        raise
    elapsed = perf_counter() - started
    caption = None
    caption_seconds = None
    caption_model_load_seconds = None
    caption_error = None
    if args.caption:
        # Free the enhancement models before loading Qwen to lower peak VRAM use.
        del resolver, face
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from lqvc.captioner import VideoCaptioner
        caption_model_started = perf_counter()
        try:
            print("[phase] caption_model_load", flush=True)
            captioner = VideoCaptioner(
                method=caption_cfg["method"],
                model_name=caption_cfg.get("model_name"),
                device=device,
                max_new_tokens=caption_max_new_tokens,
                language=caption_cfg.get("language", "zh"),
                max_frames=caption_max_frames,
                character_focus=caption_character_focus,
                focus_options=caption_focus_options,
            )
            caption_model_load_seconds = perf_counter() - caption_model_started
            print("[phase] caption_generation", flush=True)
            caption_started = perf_counter()
            caption = captioner.caption(
                caption_frames, output_fps, timestamps=caption_timestamps
            )
            caption_seconds = perf_counter() - caption_started
        except Exception as exc:
            if caption_model_load_seconds is None:
                caption_model_load_seconds = perf_counter() - caption_model_started
            caption_error = f"{type(exc).__name__}: {exc}"
    manifest = {
        "run_id": run_id,
        "status": "partial" if caption_error else "succeeded",
        "started_at": run_started_at.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "path": str(input_path),
            "fps": source_fps,
            "frame_count": source_count,
            "width": width,
            "height": height,
        },
        "config_path": str(Path(args.config).resolve()),
        "device": str(device),
        "processing_mode": "selected_range_full" if args.all_frames else "selected_range_preview",
        "selection": {
            "start_frame": args.start_frame,
            "requested_end_frame": args.end_frame,
            "effective_end_frame": range_end,
            "last_processed_frame": last_processed_frame,
            "end_frame_inclusive": True,
            "processed_frames": processed,
        },
        "frame_step": args.frame_step,
        "frame_limit": None if args.all_frames else args.max_frames,
        "stages": {
            "model_load_seconds": round(model_load_seconds, 4),
            "super_resolution_seconds": round(sr_seconds, 4),
            "face_enhancement_seconds": round(face_seconds, 4),
            "frame_processing_seconds": round(elapsed, 4),
            "total_seconds": round(perf_counter() - run_started, 4),
            "caption_model_load_seconds": (
                round(caption_model_load_seconds, 4)
                if caption_model_load_seconds is not None else None
            ),
            "caption_inference_seconds": (
                round(caption_seconds, 4) if caption_seconds is not None else None
            ),
            "caption_status": (
                "failed" if caption_error else "succeeded" if args.caption else "not_requested"
            ),
        },
        "output": {
            "path": str(output_path),
            "fps": output_fps,
            "frame_count": processed,
            "width": output_size[0],
            "height": output_size[1],
            "encoding": "OpenCV mp4v",
            "audio_status": audio_result["audio_status"],
            "source_audio_preserved": audio_result["source_audio_preserved"],
        },
    }
    if caption is not None:
        manifest["caption"] = caption
        manifest["caption_model"] = caption_cfg.get("model_name") or "Qwen/Qwen2-VL-2B-Instruct"
        manifest["caption_frame_count"] = len(caption_frames)
        manifest["caption_max_new_tokens"] = caption_max_new_tokens
        manifest["caption_character_focus"] = caption_character_focus
    if caption_error:
        manifest["error"] = caption_error
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        manifest_temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_temp.replace(manifest_path)
    except BaseException:
        manifest_temp.unlink(missing_ok=True)
        raise
    print(f"Device: {device}")
    print(f"Processed {processed} sampled frames in {elapsed / 60:.1f} minutes.")
    print(f"SR time: {sr_seconds:.2f} seconds; CodeFormer time: {face_seconds:.2f} seconds.")
    print(f"Output: {output_path} ({output_size[0]}x{output_size[1]} at {output_fps:.3f} fps)")
    if caption is not None:
        print(f"Caption: {caption}")
    print(f"Manifest: {manifest_path}")
    print(f"Audio: {audio_result['audio_status']}.")
    if caption_error:
        raise RuntimeError(
            f"Enhanced video was saved, but video captioning failed: {caption_error}. "
            f"See the run manifest: {manifest_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
