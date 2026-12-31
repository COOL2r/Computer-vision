"""Caption an existing video by sampling a bounded number of frames."""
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

from lqvc.captioner import VideoCaptioner  # noqa: E402
from lqvc.config import load_config  # noqa: E402
from lqvc import io  # noqa: E402


def _load_keyframe_frames(manifest_path: Path, frames_directory: Path | None, max_frames: int):
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read keyframe manifest: {manifest_path}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("keyframes"), list):
        raise ValueError("Keyframe manifest must contain a keyframes array.")

    fps = manifest.get("fps")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    frame_root = (frames_directory or manifest_path.parent / "keyframes").resolve()
    items = [item for item in manifest["keyframes"] if isinstance(item, dict)]
    items.sort(key=lambda item: int(item.get("frame_index", 0)))
    if len(items) > max_frames:
        positions = np.linspace(0, len(items) - 1, num=max_frames, dtype=int).tolist()
        items = [items[position] for position in positions]

    frames = []
    timestamps = []
    frame_indices = []
    for item in items:
        frame_index = item.get("frame_index")
        filename = item.get("original_file")
        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
            raise ValueError("Keyframe manifest contains an invalid frame_index.")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("Keyframe manifest contains an invalid original_file name.")
        image_path = (frame_root / filename).resolve()
        try:
            image_path.relative_to(frame_root)
        except ValueError as exc:
            raise ValueError("Keyframe image path escapes the selected keyframe directory.") from exc
        if not image_path.is_file():
            raise RuntimeError(f"Keyframe image is missing: {image_path.name}")
        try:
            encoded = np.fromfile(image_path, dtype=np.uint8)
        except OSError as exc:
            raise RuntimeError(f"Could not read keyframe image: {image_path.name}") from exc
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if frame is None:
            raise RuntimeError(f"Could not decode keyframe image: {image_path.name}")
        timestamp = item.get("timestamp_sec", frame_index / fps)
        if (not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool)
                or not math.isfinite(timestamp) or timestamp < 0):
            timestamp = frame_index / fps
        frames.append(frame)
        timestamps.append(float(timestamp))
        frame_indices.append(frame_index)
    return manifest, float(fps), frames, timestamps, frame_indices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None, help="JSON result path")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="maximum frames sent to the caption model; defaults to caption.max_frames")
    parser.add_argument("--frames-manifest", default=None,
                        help="caption only the representative keyframes listed in this manifest")
    parser.add_argument("--frames-directory", default=None,
                        help="directory containing the manifest's original keyframe images")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="zero-based first source frame to sample (inclusive)")
    parser.add_argument("--end-frame", type=int, default=None,
                        help="zero-based last source frame to sample (inclusive)")
    parser.add_argument("--character-focus", action="store_true",
                        help="enable FocusedAD-style character-focused captioning")
    parser.add_argument("--prior-context", default=None,
                        help="previous-clip caption used as text prior (character focus only)")
    parser.add_argument("--prior-context-file", default=None,
                        help="UTF-8 text file containing the previous-clip caption")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    output_path = (
        Path(args.output).expanduser().resolve()
        if args.output
        else input_path.with_suffix(input_path.suffix + ".caption.json")
    )
    if input_path == output_path:
        raise ValueError("Input and output paths must be different.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing output: {output_path}")
    temp_path = output_path.with_name(f"{output_path.name}.{uuid4().hex}.partial")
    started_at = datetime.now(timezone.utc)
    run_started = perf_counter()

    config = load_config(args.config)
    caption_cfg = config["caption"]
    if not caption_cfg.get("enabled", False):
        raise ValueError("Captioning is disabled in the selected config.")
    max_frames = (
        args.max_frames if args.max_frames is not None
        else caption_cfg.get("max_frames", 16)
    )
    if max_frames < 1:
        raise ValueError("max-frames must be a positive integer.")
    max_new_tokens = (
        args.max_new_tokens if args.max_new_tokens is not None
        else caption_cfg.get("max_new_tokens", 64)
    )
    if max_new_tokens < 1:
        raise ValueError("max-new-tokens must be a positive integer.")
    if (not args.frames_manifest and args.start_frame < 0) or (
        not args.frames_manifest and args.end_frame is not None and args.end_frame < args.start_frame
    ):
        raise ValueError("start-frame must be non-negative and end-frame must be >= start-frame.")
    device = args.device or config["project"]["device"]
    character_focus = bool(args.character_focus or caption_cfg.get("character_focus", False))
    focus_options = caption_cfg.get("character_focus_options") or {}
    prior_context = args.prior_context
    if args.prior_context_file:
        prior_context = Path(args.prior_context_file).expanduser().read_text(encoding="utf-8").strip()
    if prior_context is not None:
        prior_context = prior_context.strip() or None

    frames = []
    timestamps = []
    frame_indices = []
    keyframe_input = bool(args.frames_manifest)
    if keyframe_input:
        manifest_path = Path(args.frames_manifest).expanduser().resolve()
        frames_directory = (
            Path(args.frames_directory).expanduser().resolve()
            if args.frames_directory else None
        )
        keyframe_manifest, fps, frames, timestamps, frame_indices = _load_keyframe_frames(
            manifest_path, frames_directory, max_frames
        )
        frame_count = int(keyframe_manifest.get("frame_count", 0) or 0)
        width = int(keyframe_manifest.get("frame_width", 0) or 0)
        height = int(keyframe_manifest.get("frame_height", 0) or 0)
        range_start = int(keyframe_manifest.get("start_frame", 0) or 0)
        range_end = int(keyframe_manifest.get("end_frame", range_start) or 0)
    else:
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open input video: {input_path}")
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
        raw_frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
        frame_count = (
            int(raw_frame_count)
            if math.isfinite(raw_frame_count) and raw_frame_count > 0 else 0
        )
        if frame_count and args.start_frame >= frame_count:
            capture.release()
            raise ValueError(f"start-frame {args.start_frame} is outside the {frame_count}-frame video.")
        if frame_count and args.end_frame is not None and args.end_frame >= frame_count:
            capture.release()
            raise ValueError(f"end-frame {args.end_frame} is outside the {frame_count}-frame video.")
        range_start = args.start_frame
        range_end = args.end_frame if args.end_frame is not None else (
            frame_count - 1 if frame_count else None
        )
        if range_end is not None:
            available = range_end - range_start + 1
            selected = set(np.linspace(
                range_start, range_end, num=min(available, max_frames), dtype=int
            ).tolist())
        else:
            selected = None
        io.seek_video_frame(capture, range_start)
        if (not math.isfinite(raw_width) or not math.isfinite(raw_height)
                or raw_width < 1 or raw_height < 1):
            capture.release()
            raise RuntimeError("Input video has invalid frame-rate or dimensions.")
        width, height = int(raw_width), int(raw_height)
        index = range_start
        try:
            while True:
                if range_end is not None and index > range_end:
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                take = index in selected if selected is not None else len(frames) < max_frames
                if take:
                    frames.append(frame)
                    timestamps.append(index / fps)
                    frame_indices.append(index)
                index += 1
                if selected is None and len(frames) >= max_frames:
                    break
        finally:
            capture.release()
    if not frames and not keyframe_input:
        raise RuntimeError("No frames were decoded for captioning.")

    captioner = None
    model_load_seconds = 0.0
    inference_seconds = 0.0
    caption = ""
    if frames:
        print("[progress] progress 1/3", flush=True)
        print("[phase] caption_model_load", flush=True)
        model_started = perf_counter()
        captioner = VideoCaptioner(
            method=caption_cfg["method"],
            model_name=caption_cfg.get("model_name"),
            device=device,
            max_new_tokens=max_new_tokens,
            language=caption_cfg.get("language", "zh"),
            max_frames=max_frames,
            character_focus=character_focus,
            focus_options=focus_options,
        )
        model_load_seconds = perf_counter() - model_started
        print("[progress] progress 2/3", flush=True)
        print("[phase] caption_generation", flush=True)
        inference_started = perf_counter()
        caption = captioner.caption(
            frames, fps, timestamps=timestamps, prior_context=prior_context,
            keyframes=keyframe_input,
        )
        inference_seconds = perf_counter() - inference_started
        print("[progress] progress 3/3", flush=True)
    elif keyframe_input:
        print("[phase] 未检测到可用关键帧，跳过描述生成", flush=True)

    result = {
        "run_id": uuid4().hex,
        "status": "succeeded",
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "path": str(input_path),
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
        },
        "selection": {
            "mode": "selected_keyframes" if keyframe_input else "video_interval",
            "start_frame": range_start,
            "end_frame": range_end,
            "end_frame_inclusive": True,
            "frame_indices": frame_indices,
        },
        "input_mode": "keyframes" if keyframe_input else "video_interval",
        "model": (
            captioner.model_name if captioner is not None
            else caption_cfg.get("model_name") or "Qwen/Qwen2-VL-2B-Instruct"
        ),
        "device": str(device),
        "sampled_frame_count": len(frames),
        "sampled_timestamps_seconds": [round(value, 2) for value in timestamps],
        "model_load_seconds": round(model_load_seconds, 4),
        "inference_seconds": round(inference_seconds, 4),
        "total_seconds": round(perf_counter() - run_started, 4),
        "character_focus": character_focus,
        "prior_context": prior_context,
        "focus": captioner.last_focus_info if captioner is not None else None,
        "caption": caption,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        temp_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(output_path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    print(f"Device: {device}")
    print(f"Sampled {len(frames)} frames; model load {model_load_seconds:.1f}s; "
          f"inference {inference_seconds:.1f}s.")
    print(f"Caption: {caption}")
    print(f"Result: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
