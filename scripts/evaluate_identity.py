"""Evaluate YuNet + SFace identity verification and gallery retrieval."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.face_embedding import FaceEmbeddingExtractor  # noqa: E402
from lqvc.identity_evaluator import evaluate_identity_embeddings  # noqa: E402
from lqvc.identity_gallery import extract_manifest_embeddings  # noqa: E402
from lqvc.identity_manifest import CONDITIONS, validate_manifest  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"expected a JSON object on line {line_number}")
            records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="identity manifest JSONL")
    parser.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    parser.add_argument(
        "--split", choices=["validation", "test"], default="validation",
        help="validation calibrates thresholds; test reuses both validation thresholds",
    )
    parser.add_argument("--identity-threshold", type=float,
                        help="fixed 1:N prototype rejection threshold calibrated on validation data")
    parser.add_argument("--verification-threshold", type=float,
                        help="fixed 1:1 pair threshold calibrated on validation data")
    parser.add_argument("--far-target", type=float, default=0.01,
                        help="validation FAR target used to select the threshold (default: 0.01)")
    parser.add_argument("--data-root", default=str(ROOT / "data" / "identity"))
    parser.add_argument("--detector-model", default="weights/identity/face_detection_yunet_2023mar.onnx")
    parser.add_argument("--recognizer-model", default="weights/identity/face_recognition_sface_2021dec.onnx")
    parser.add_argument("--detection-score-threshold", type=float, default=0.8)
    parser.add_argument("--out-json", help="metrics output path")
    args = parser.parse_args()

    if args.split == "test" and (
        args.identity_threshold is None or args.verification_threshold is None
    ):
        parser.error(
            "--split test requires both --identity-threshold and --verification-threshold "
            "calibrated on validation data"
        )
    for option_name, option_value in (
        ("--identity-threshold", args.identity_threshold),
        ("--verification-threshold", args.verification_threshold),
    ):
        if option_value is not None and not -1.0 <= option_value <= 1.0:
            parser.error(f"{option_name} must be from -1 through 1")

    manifest_path = Path(args.manifest).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    count, errors = validate_manifest(manifest_path, data_root, check_files=True)
    if errors:
        parser.error("invalid manifest: " + "; ".join(errors[:8]))
    if count == 0:
        parser.error("manifest contains no records")

    try:
        records = _read_jsonl(manifest_path)
        gallery_records = [
            record for record in records
            if record.get("role") == "gallery" and record.get("split") == args.split
        ]
        query_records = [
            record for record in records
            if record.get("role") == "probe"
            and record.get("split") == args.split
            and record.get("condition") == args.condition
        ]
        if not gallery_records:
            raise ValueError(f"manifest contains no gallery records in split {args.split}")
        if not query_records:
            raise ValueError(
                f"manifest contains no probe records for {args.condition} in split {args.split}"
            )

        extractor = FaceEmbeddingExtractor(
            detector_model_path=args.detector_model,
            recognizer_model_path=args.recognizer_model,
            score_threshold=args.detection_score_threshold,
        )
        gallery_embeddings = extract_manifest_embeddings(gallery_records, extractor, data_root)
        query_embeddings = extract_manifest_embeddings(query_records, extractor, data_root)
        metrics = evaluate_identity_embeddings(
            gallery_embeddings,
            [str(record["identity_id"]) for record in gallery_records],
            query_embeddings,
            [str(record["identity_id"]) for record in query_records],
            far_target=args.far_target,
            identity_threshold=args.identity_threshold,
            verification_threshold=args.verification_threshold,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    verification = metrics["verification"]
    retrieval = metrics["retrieval"]
    open_set = metrics["open_set_identification"]
    output_path = (
        Path(args.out_json).expanduser().resolve() if args.out_json else
        ROOT / "outputs" / "identity" / f"{args.condition}_{args.split}_identity_metrics.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "condition": args.condition,
        "split": args.split,
        "identity_threshold_source": (
            "validation_far_target" if args.identity_threshold is None
            and open_set["threshold"] is not None
            else "provided_validation_threshold" if args.identity_threshold is not None
            else "not_calibrated_no_out_of_gallery_queries"
        ),
        "verification_threshold_source": (
            "validation_far_target" if args.verification_threshold is None
            else "provided_validation_threshold"
        ),
        "far_target": args.far_target,
        "manifest_file": manifest_path.name,
        "manifest_records": count,
        "detection_score_threshold": args.detection_score_threshold,
        "face_models": {
            "detector_file": extractor.detector_model_path.name,
            "detector_sha256": _sha256(extractor.detector_model_path),
            "recognizer_file": extractor.recognizer_model_path.name,
            "recognizer_sha256": _sha256(extractor.recognizer_model_path),
        },
        **metrics,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ok] {args.condition}/{args.split}: AUC={verification['auc']:.4f}, "
        f"EER={verification['eer']:.4f}, TAR@FAR={verification['tar_at_far']:.4f}, "
        f"Rank-1={retrieval['rank_1']:.4f}, mAP={retrieval['map']:.4f}, "
        f"pair-threshold={verification['threshold']:.4f}, "
        f"identity-threshold={open_set['threshold']}"
    )
    print(f"[ok] report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
