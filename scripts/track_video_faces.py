"""Stream a video and write anonymous face tracks without gallery identities."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.face_embedding import FaceEmbeddingExtractor  # noqa: E402
from lqvc.identity_aggregation import TrackIdentityAggregator  # noqa: E402
from lqvc.identity_gallery import load_gallery_index  # noqa: E402
from lqvc.identity_matcher import match_embedding  # noqa: E402
from lqvc.identity_tracker import EmbeddingTrackLinker  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_video(args: argparse.Namespace) -> dict:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    media_id = getattr(args, "media_id", None) or input_path.stem

    output_path = Path(args.output_jsonl).expanduser().resolve()
    run_path = Path(args.run_json).expanduser().resolve()
    track_summary_path = Path(args.track_summary_jsonl).expanduser().resolve()
    if len({output_path, run_path, track_summary_path}) != 3:
        raise ValueError("output_jsonl, track_summary_jsonl, and run_json must be different files")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.parent.mkdir(parents=True, exist_ok=True)
    track_summary_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Input video metadata has invalid FPS or frame dimensions")

    extractor = FaceEmbeddingExtractor(score_threshold=args.detection_score_threshold)
    linker = EmbeddingTrackLinker(
        embedding_threshold=args.embedding_threshold,
        iou_threshold=args.iou_threshold,
        max_gap_frames=args.max_gap_frames,
        relink_embedding_threshold=args.relink_embedding_threshold,
        relink_max_gap_frames=args.relink_max_gap_frames,
        relink_margin=args.relink_margin,
    )
    identity_aggregator = TrackIdentityAggregator()
    gallery = None
    gallery_metadata: dict[str, object] | None = None
    if args.gallery_manifest:
        gallery, gallery_metadata = load_gallery_index(
            args.gallery_manifest,
            extractor,
            data_root=args.data_root,
        )
    started = perf_counter()
    start_frame = args.start_frame
    end_frame = args.end_frame
    if start_frame < 0 or (end_frame is not None and end_frame < start_frame):
        capture.release()
        raise ValueError("start_frame must be non-negative and end_frame must be >= start_frame")
    if start_frame:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_index = start_frame
    source_frames_read = 0
    frames_processed = 0
    detections_total = 0
    progress_total = (
        (end_frame - start_frame) // args.sample_every_frames + 1
        if end_frame is not None else None
    )
    progress_interval = max(1, (progress_total + 49) // 50) if progress_total else None

    try:
        with output_path.open("w", encoding="utf-8") as output:
            while True:
                if end_frame is not None and frame_index > end_frame:
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                source_frames_read += 1
                should_process = (frame_index - start_frame) % args.sample_every_frames == 0
                if should_process:
                    detections = extractor.extract(frame)
                    if gallery is not None:
                        for detection in detections:
                            detection.update(match_embedding(
                                detection["embedding"], gallery, args.identity_threshold
                            ))
                    tracked = linker.update(frame_index, detections)
                    for detection, face in zip(detections, tracked):
                        identity_aggregator.update(
                            str(face["track_id"]), frame_index, detection["embedding"]
                        )
                    timestamp = round(frame_index / fps, 6)
                    for face in tracked:
                        track_id = str(face["track_id"])
                        detections_total += 1
                        output.write(json.dumps({
                            "media_id": media_id,
                            "frame_index": frame_index,
                            "timestamp_sec_estimate": timestamp,
                            "bbox_xyxy": face["bbox_xyxy"],
                            "detection_score": face["detection_score"],
                            "track_id": track_id,
                            "predicted_identity_id": face.get("predicted_identity_id"),
                            "similarity": face.get("similarity"),
                            "decision": face.get("decision", "track_only"),
                            "condition": args.condition,
                            "restoration_variant": args.restoration_variant,
                        }, ensure_ascii=False) + "\n")
                    frames_processed += 1
                    if (progress_total and progress_interval
                            and (frames_processed % progress_interval == 0
                                 or frames_processed >= progress_total)):
                        print(f"[progress] processed {frames_processed}/{progress_total}", flush=True)
                    if args.max_frames is not None and frames_processed >= args.max_frames:
                        break
                frame_index += 1
    finally:
        capture.release()

    if frames_processed == 0:
        raise RuntimeError("No video frames were processed")
    elapsed = perf_counter() - started
    track_summaries = identity_aggregator.summaries(gallery, args.identity_threshold)
    with track_summary_path.open("w", encoding="utf-8") as summary_file:
        for summary in track_summaries:
            summary_file.write(json.dumps(summary, ensure_ascii=False) + "\n")
    run = {
        "mode": "anonymous_video_tracking",
        "media_id": media_id,
        "input_file": input_path.name,
        "fps_metadata": fps,
        "frame_width": width,
        "frame_height": height,
        "source_frames_read": source_frames_read,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "frames_processed": frames_processed,
        "sample_every_frames": args.sample_every_frames,
        "detections_total": detections_total,
        "tracks_observed": len(track_summaries),
        "gallery_used": gallery is not None,
        "identity_threshold": args.identity_threshold,
        "gallery": gallery_metadata,
        "tracking_thresholds": {
            "embedding_cosine": args.embedding_threshold,
            "bbox_iou": args.iou_threshold,
            "max_gap_frames": args.max_gap_frames,
        },
        "cross_shot_relink": {
            "enabled": args.relink_embedding_threshold is not None,
            "embedding_cosine": args.relink_embedding_threshold,
            "max_gap_frames": args.relink_max_gap_frames,
            "ambiguity_margin": args.relink_margin,
            "reconnections": linker.reconnection_count,
        },
        "detection_score_threshold": args.detection_score_threshold,
        "condition": args.condition,
        "restoration_variant": args.restoration_variant,
        "models": {
            "detector": {
                "name": extractor.detector_model_path.name,
                "sha256": _sha256(extractor.detector_model_path),
            },
            "recognizer": {
                "name": extractor.recognizer_model_path.name,
                "sha256": _sha256(extractor.recognizer_model_path),
            },
        },
        "elapsed_seconds": round(elapsed, 3),
        "timestamp_basis": "frame_index / FPS; approximate for variable-frame-rate media",
        "result_file": str(output_path),
        "track_summary_file": str(track_summary_path),
        "track_summary_count": len(track_summaries),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    run_path.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="video path")
    parser.add_argument("--media-id", help="manifest media_id; defaults to the input filename stem")
    parser.add_argument("--output-jsonl", help="per-face result path")
    parser.add_argument("--track-summary-jsonl", help="one final record per anonymous track")
    parser.add_argument("--run-json", help="run metadata path")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="first source frame to process, inclusive")
    parser.add_argument("--end-frame", type=int,
                        help="last source frame to process, inclusive")
    parser.add_argument("--gallery-manifest", help="optional gallery-only or complete identity JSONL manifest")
    parser.add_argument("--data-root", default=str(ROOT / "data" / "identity"),
                        help="root for relative media_path values in the manifest")
    parser.add_argument("--identity-threshold", type=float,
                        help="cosine cutoff required when --gallery-manifest is used")
    parser.add_argument("--detection-score-threshold", type=float, default=0.8)
    parser.add_argument("--embedding-threshold", type=float, required=True,
                        help="cosine gate for linking detections; not validation-calibrated")
    parser.add_argument("--iou-threshold", type=float, required=True,
                        help="box IoU gate for linking detections")
    parser.add_argument("--max-gap-frames", type=int, required=True,
                        help="maximum source-frame gap for an active track")
    parser.add_argument("--relink-embedding-threshold", type=float,
                        help="cosine threshold for reconnecting a dormant track across a long gap")
    parser.add_argument("--relink-max-gap-frames", type=int, default=0,
                        help="maximum source-frame gap for cross-shot relinking; disabled by default")
    parser.add_argument("--relink-margin", type=float, default=0.05,
                        help="required cosine margin over the next candidate for an unambiguous relink")
    parser.add_argument("--sample-every-frames", type=int, default=5,
                        help="run face detection and embedding every N source frames (default: 5)")
    parser.add_argument("--max-frames", type=int, help="optional cap on processed frames")
    parser.add_argument("--condition", choices=["HO", "MO", "LO", "HD", "MD", "LD"], default="HO")
    parser.add_argument(
        "--restoration-variant",
        choices=["original", "codeformer", "sr_codeformer"],
        default="original",
    )
    args = parser.parse_args()

    if args.sample_every_frames < 1:
        parser.error("--sample-every-frames must be at least 1")
    if args.start_frame < 0:
        parser.error("--start-frame must be non-negative")
    if args.end_frame is not None and args.end_frame < args.start_frame:
        parser.error("--end-frame must be greater than or equal to --start-frame")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be at least 1")
    if args.relink_max_gap_frames < 0:
        parser.error("--relink-max-gap-frames must be non-negative")
    if args.relink_embedding_threshold is None and args.relink_max_gap_frames != 0:
        parser.error("--relink-embedding-threshold is required with --relink-max-gap-frames")
    if args.relink_embedding_threshold is not None:
        if not -1 <= args.relink_embedding_threshold <= 1:
            parser.error("--relink-embedding-threshold must be from -1 through 1")
        if args.relink_max_gap_frames <= args.max_gap_frames:
            parser.error("--relink-max-gap-frames must exceed --max-gap-frames")
    if not 0 <= args.relink_margin <= 2:
        parser.error("--relink-margin must be from 0 through 2")
    if args.gallery_manifest and args.identity_threshold is None:
        parser.error("--identity-threshold is required with --gallery-manifest")
    if not args.gallery_manifest and args.identity_threshold is not None:
        parser.error("--identity-threshold requires --gallery-manifest")
    if args.identity_threshold is not None and not -1 <= args.identity_threshold <= 1:
        parser.error("--identity-threshold must be from -1 through 1")
    stem = Path(args.input).stem
    output_root = ROOT / "outputs" / "identity"
    result_suffix = "_recognition" if args.gallery_manifest else "_tracks"
    if not args.output_jsonl:
        args.output_jsonl = str(output_root / f"{stem}{result_suffix}.jsonl")
    if not args.run_json:
        args.run_json = str(output_root / f"{stem}{result_suffix}_run.json")
    if not args.track_summary_jsonl:
        args.track_summary_jsonl = str(output_root / f"{stem}{result_suffix}_summary.jsonl")
    try:
        run = process_video(args)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    print(
        f"[ok] processed {run['frames_processed']} frame(s), "
        f"{run['detections_total']} detection(s), {run['tracks_observed']} track(s)"
    )
    print(f"[ok] results: {run['result_file']}")
    print(f"[ok] track summaries: {run['track_summary_file']}")
    print(f"[ok] run manifest: {args.run_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
