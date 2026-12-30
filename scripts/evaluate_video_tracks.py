"""Evaluate predicted anonymous video tracks against manifest track annotations."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_manifest import validate_manifest  # noqa: E402
from lqvc.identity_track_evaluator import evaluate_track_records  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on {path} line {line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"expected JSON object on {path} line {line_number}")
            records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="validated identity manifest JSONL")
    parser.add_argument("--predictions", required=True, help="track_video_faces JSONL output")
    parser.add_argument("--media-id", required=True, help="manifest media_id for this prediction video")
    parser.add_argument("--condition", required=True, choices=["HO", "MO", "LO", "HD", "MD", "LD"])
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--iou-threshold", type=float, required=True,
                        help="detection-level IoU threshold for frame matching")
    parser.add_argument("--restoration-variant", choices=["original", "codeformer", "sr_codeformer"])
    parser.add_argument("--data-root", default=str(ROOT / "data" / "identity"))
    parser.add_argument("--out-json", help="metrics output path")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).expanduser().resolve()
    predictions_path = Path(args.predictions).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    count, errors = validate_manifest(manifest_path, data_root, check_files=False)
    if errors:
        parser.error("invalid manifest: " + "; ".join(errors[:8]))
    if count == 0:
        parser.error("manifest contains no records")

    try:
        manifest_records = _read_jsonl(manifest_path)
        prediction_records = _read_jsonl(predictions_path)
        ground_truth = [
            record for record in manifest_records
            if record.get("role") == "probe"
            and record.get("media_id") == args.media_id
            and record.get("split") == args.split
            and record.get("condition") == args.condition
        ]
        if any(
            not isinstance(record.get("media_id"), str) or not record["media_id"].strip()
            for record in prediction_records
        ):
            raise ValueError(
                "prediction records need media_id; rerun track_video_faces.py with --media-id"
            )
        if args.restoration_variant is not None:
            prediction_records = [
                record for record in prediction_records
                if record.get("restoration_variant") == args.restoration_variant
            ]
        predictions = [
            record for record in prediction_records
            if record.get("media_id") == args.media_id
            if record.get("condition") == args.condition
        ]
        if not ground_truth:
            raise ValueError(
                f"manifest contains no probe records for media_id={args.media_id}, "
                f"condition={args.condition}, split={args.split}"
            )
        for record in ground_truth:
            if record.get("source_frame_index") is None or record.get("track_id") is None or record.get("bbox_xyxy") is None:
                raise ValueError(
                    f"ground-truth sample {record.get('sample_id')} needs source_frame_index, "
                    "track_id, and bbox_xyxy for tracking evaluation"
                )
        metrics = evaluate_track_records(ground_truth, predictions, args.iou_threshold)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    output_path = (Path(args.out_json).expanduser().resolve() if args.out_json else
                   ROOT / "outputs" / "identity" / f"{predictions_path.stem}_{args.condition}_metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "condition": args.condition,
        "media_id": args.media_id,
        "split": args.split,
        "restoration_variant": args.restoration_variant,
        "iou_threshold": args.iou_threshold,
        "ground_truth_records": len(ground_truth),
        "prediction_records": len(predictions),
        "manifest_file": manifest_path.name,
        "prediction_file": predictions_path.name,
        **metrics,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ok] {args.condition}: IDF1={metrics['idf1']:.4f}, "
        f"ID Switches={metrics['id_switches']}, "
        f"matched detections={metrics['matched_detections']}"
    )
    print(f"[ok] report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
