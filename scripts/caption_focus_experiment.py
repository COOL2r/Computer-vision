"""Run baseline vs FocusedAD-style character-focused captioning on fixed sample clips."""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc import io  # noqa: E402
from lqvc.captioner import VideoCaptioner  # noqa: E402
from lqvc.config import load_config  # noqa: E402

CLIPS = [
    {"clip_id": "clip01_room_0s", "start_frame": 0, "note": "开场室内：多人 + 人台模特"},
    {"clip_id": "clip02_closeup_30s", "start_frame": 719, "note": "女主角近景特写"},
    {"clip_id": "clip03_forest_60s", "start_frame": 1439, "note": "树林远景，镜头切换到小女孩"},
    {"clip_id": "clip04_cut_90s", "start_frame": 2158, "note": "男主角特写，镜头切换到女主角 + 手持照片（含硬切）"},
    {"clip_id": "clip05_beach_180s", "start_frame": 4316, "note": "海边双人接吻"},
    {"clip_id": "clip06_mother_210s", "start_frame": 5035, "note": "女主角与小女孩"},
]
FRAME_OFFSETS = (0, 9, 19, 29)
VARIANTS = ("baseline", "focus", "focus_prior", "focus_frames_only")
_PERSON_WORDS = r"她|(?<!其)他|女孩|男孩|女子|男子|女人|男人|女性|男性|少女|孩子|歌手|主角|女士|先生|姑娘|小朋友"
_ARTIFACT_WORDS = r"头像|标注|参考图|彩色框|方框"


def text_stats(text: str) -> dict:
    labels = re.findall(r"人物[A-D]", text)
    words = re.findall(_PERSON_WORDS, text)
    bigrams = [text[i:i + 2] for i in range(len(text) - 1)]
    return {
        "chars": len(text),
        "label_mentions": len(labels),
        "label_unique": len(set(labels)),
        "person_word_mentions": len(words),
        "artifact_mentions": len(re.findall(_ARTIFACT_WORDS, text)),
        "distinct_2": round(len(set(bigrams)) / max(1, len(bigrams)), 3),
        "clauses": len(re.findall(r"[，。；！？,;!?]", text)),
    }


def read_clip(capture, fps: float, start_frame: int):
    indices = [start_frame + offset for offset in FRAME_OFFSETS]
    io.seek_video_frame(capture, start_frame)
    collected = {}
    current = start_frame
    last = indices[-1]
    while current <= last:
        ok, frame = capture.read()
        if not ok:
            break
        if current in indices:
            collected[current] = frame
        current += 1
    frames = [collected[i] for i in indices if i in collected]
    times = [round(i / fps, 2) for i in indices if i in collected]
    return frames, times, indices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(ROOT / "outputs" / "sample-Mine - Taylor Swift_codeformer_gpu_full.mp4"))
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "caption_focus" / "experiment_results.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    config = load_config(args.config)
    caption_cfg = config["caption"]
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not fps or fps <= 0 or fps != fps:
        fps = 24000 / 1001

    captioner = VideoCaptioner(
        method=caption_cfg["method"],
        model_name=caption_cfg.get("model_name"),
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        language=caption_cfg.get("language", "zh"),
        max_frames=len(FRAME_OFFSETS),
        character_focus=True,
        focus_options=caption_cfg.get("character_focus_options"),
    )
    peak_load_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    base_focus_options = dict(caption_cfg.get("character_focus_options") or {})

    def variant_focus_options(variant: str) -> dict:
        options = dict(base_focus_options)
        if variant == "focus_frames_only":
            options["append_crops"] = False
        return options

    results = []
    clips_meta = []
    previous_focus_caption = None
    for clip in CLIPS:
        frames, times, indices = read_clip(capture, fps, clip["start_frame"])
        clips_meta.append({
            "clip_id": clip["clip_id"],
            "note": clip["note"],
            "start_frame": clip["start_frame"],
            "frame_indices": indices,
            "timestamps_seconds": times,
        })
        for variant in VARIANTS:
            captioner.character_focus = variant != "baseline"
            captioner.focus_options = variant_focus_options(variant)
            prior_context = previous_focus_caption if variant == "focus_prior" else None
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            caption = captioner.caption(frames, fps, timestamps=times, prior_context=prior_context)
            seconds = round(perf_counter() - started, 3)
            peak_gb = (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                       if torch.cuda.is_available() else None)
            focus_info = captioner.last_focus_info if variant != "baseline" else None
            results.append({
                "clip_id": clip["clip_id"],
                "variant": variant,
                "caption": caption,
                "prior_context": prior_context,
                "seconds": seconds,
                "peak_vram_gb": peak_gb,
                "text_stats": text_stats(caption),
                "focus": focus_info,
            })
            if variant == "focus":
                previous_focus_caption = caption
            print(f"[{clip['clip_id']}] {variant}: {seconds}s | {caption[:60]}")
    capture.release()

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input": str(input_path),
            "fps": fps,
            "model": captioner.model_name,
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "max_new_tokens": args.max_new_tokens,
            "frame_offsets": list(FRAME_OFFSETS),
            "variants": list(VARIANTS),
            "focus_options": caption_cfg.get("character_focus_options"),
            "vram_after_model_load_gb": round(peak_load_gb, 3) if peak_load_gb else None,
        },
        "clips": clips_meta,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Result: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
