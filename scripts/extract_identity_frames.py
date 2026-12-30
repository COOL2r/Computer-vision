"""Extract evenly sampled frames and a human annotation CSV from a video."""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def _safe_media_id(value: str) -> str:
    media_id = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    if not media_id:
        raise ValueError("media ID must contain at least one letter or number")
    return media_id


def extract_frames(
    input_path: Path,
    output_dir: Path,
    media_id: str,
    sample_every_seconds: float = 1.0,
    max_frames: int | None = None,
) -> int:
    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    media_id = _safe_media_id(media_id)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    if not math.isfinite(sample_every_seconds) or sample_every_seconds <= 0:
        raise ValueError("sample_every_seconds must be greater than zero")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1")

    if output_dir.exists() and any(
        child.is_file() or (child.is_dir() and any(child.iterdir()))
        for child in output_dir.iterdir()
    ):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise RuntimeError("Video has no usable FPS metadata; frame sampling cannot be timed")

    stride = max(1, round(fps * sample_every_seconds))
    frame_rows: list[dict[str, object]] = []
    frame_index = 0
    sampled_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                filename = f"frame_{frame_index:08d}.jpg"
                frame_path = frames_dir / filename
                encoded_ok, encoded = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                if not encoded_ok:
                    raise OSError(f"Could not write sampled frame: {frame_path}")
                frame_path.write_bytes(encoded.tobytes())
                frame_rows.append({
                    "media_id": media_id,
                    "source_frame_index": frame_index,
                    "timestamp_sec_estimate": round(frame_index / fps, 6),
                    "frame_image": f"frames/{filename}",
                })
                sampled_count += 1
                if max_frames is not None and sampled_count >= max_frames:
                    break
            frame_index += 1
    finally:
        capture.release()

    if not frame_rows:
        raise RuntimeError(f"No frames could be decoded from: {input_path}")

    index_fields = ["media_id", "source_frame_index", "timestamp_sec_estimate", "frame_image"]
    with (output_dir / "frame_index.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=index_fields)
        writer.writeheader()
        writer.writerows(frame_rows)

    annotation_fields = [
        "sample_id", "media_id", "source_frame_index", "timestamp_sec_estimate",
        "frame_image", "media_path", "identity_id", "track_id", "bbox_x1", "bbox_y1", "bbox_x2",
        "bbox_y2", "condition", "split", "tags_json",
    ]
    with (output_dir / "annotation_template.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=annotation_fields)
        writer.writeheader()
        for row in frame_rows:
            writer.writerow({
                **row,
                "sample_id": "",
                "media_path": "",
                "identity_id": "",
                "track_id": "",
                "bbox_x1": "",
                "bbox_y1": "",
                "bbox_x2": "",
                "bbox_y2": "",
                "condition": "HO",
                "split": "",
                "tags_json": "{}",
            })

    (output_dir / "README.txt").write_text(
        "Human annotation notes\n"
        "======================\n"
        f"Source video: {input_path}\n"
        f"Media ID: {media_id}\n"
        f"Sampling interval: about {sample_every_seconds:g} seconds\n\n"
        "Open the listed frame_image for each row and annotate every visible face.\n"
        "Duplicate a row when a frame contains multiple faces. Give the same\n"
        "identity_id to the same person across the clip; give track_id to each\n"
        "continuous appearance. sample_id may stay blank and will be generated\n"
        "by the converter. Fill identity_id, track_id, bbox, split and media_path\n"
        "(relative to data/identity, or pass --media-path\n"
        "to the CSV converter). Keep bbox coordinates in the referenced media's\n"
        "pixel coordinate system. condition is HO for these source frames. This CSV is a working\n"
        "template, not the validated JSONL manifest. Timestamps are estimates\n"
        "computed from frame_index / FPS and are best for CFR source videos.\n",
        encoding="utf-8",
    )
    return sampled_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="source video path")
    parser.add_argument("--media-id", help="stable dataset media ID; defaults to the file stem")
    parser.add_argument(
        "--output-dir",
        help="output directory; defaults to data/identity/annotation_work/<media-id>",
    )
    parser.add_argument(
        "--sample-every-seconds",
        type=float,
        default=1.0,
        help="approximate time between sampled frames (default: 1.0)",
    )
    parser.add_argument("--max-frames", type=int, help="optional cap on sampled frames")
    args = parser.parse_args()

    input_path = Path(args.input)
    media_id = args.media_id or input_path.stem
    safe_id = _safe_media_id(media_id)
    output_dir = Path(args.output_dir) if args.output_dir else (
        ROOT / "data" / "identity" / "annotation_work" / safe_id
    )
    try:
        count = extract_frames(
            input_path,
            output_dir,
            safe_id,
            sample_every_seconds=args.sample_every_seconds,
            max_frames=args.max_frames,
        )
    except (FileExistsError, FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(f"[ok] extracted {count} frame(s) to {output_dir}")
    print(f"[ok] annotation template: {output_dir / 'annotation_template.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
