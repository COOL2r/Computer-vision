"""Convert human annotation CSV templates into a validated identity JSONL manifest."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
from collections import defaultdict
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_manifest import CONDITIONS, validate_manifest  # noqa: E402

_PROBE_ANNOTATION_FIELDS = (
    "identity_id", "track_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
)
_GALLERY_ANNOTATION_FIELDS = (
    "identity_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
)
_PROBE_REQUIRED_COLUMNS = {
    "media_id", "source_frame_index", "condition", "identity_id", "track_id",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
}
_GALLERY_REQUIRED_COLUMNS = {"media_id", "identity_id"}


def _cell(row: dict[str, Any], name: str) -> str:
    value = row.get(name)
    return "" if value is None else str(value).strip()


def _parse_integer(value: str, field: str, line_number: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"CSV line {line_number}: {field} must be an integer") from exc
    if parsed < 0:
        raise ValueError(f"CSV line {line_number}: {field} must be non-negative")
    return parsed


def _parse_number(value: str, field: str, line_number: int) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"CSV line {line_number}: {field} must be a number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"CSV line {line_number}: {field} must be finite")
    return parsed


def convert_annotation_csv(
    csv_path: str | Path,
    *,
    role: str = "probe",
    media_path: str | None = None,
    default_split: str | None = None,
) -> tuple[list[dict[str, object]], int]:
    """Convert probe/gallery annotation rows and count skipped blank records."""
    if not isinstance(role, str) or role not in {"probe", "gallery"}:
        raise ValueError("role must be 'probe' or 'gallery'")
    csv_path = Path(csv_path).expanduser().resolve()
    records: list[dict[str, object]] = []
    skipped_rows = 0
    face_indices: defaultdict[tuple[str, ...], int] = defaultdict(int)

    try:
        csv_file = csv_path.open("r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise OSError(f"cannot open annotation CSV {csv_path}: {exc}") from exc

    with csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"annotation CSV has no header: {csv_path}")
        required_columns = _PROBE_REQUIRED_COLUMNS if role == "probe" else _GALLERY_REQUIRED_COLUMNS
        missing_columns = sorted(required_columns - set(reader.fieldnames))
        if missing_columns:
            raise ValueError(
                f"{csv_path}: missing CSV columns: {', '.join(missing_columns)}"
            )

        for line_number, row in enumerate(reader, start=2):
            annotation_fields = (
                _PROBE_ANNOTATION_FIELDS if role == "probe" else _GALLERY_ANNOTATION_FIELDS
            )
            annotation_values = [_cell(row, field) for field in annotation_fields]
            if not any(annotation_values):
                skipped_rows += 1
                continue

            media_id = _cell(row, "media_id")
            identity_id = _cell(row, "identity_id")
            track_id = _cell(row, "track_id")
            if not media_id:
                raise ValueError(f"CSV line {line_number}: media_id is required")
            if not identity_id:
                raise ValueError(f"CSV line {line_number}: identity_id is required for an annotated face")
            split = _cell(row, "split") or (default_split or "")
            if split not in {"train", "validation", "test"}:
                raise ValueError(
                    f"CSV line {line_number}: split must be train, validation, or test; "
                    "fill the CSV cell or pass --split"
                )

            resolved_media_path = _cell(row, "media_path") or (media_path or "").strip()
            if not resolved_media_path:
                raise ValueError(
                    f"CSV line {line_number}: media_path is required; fill the CSV column "
                    "or pass --media-path"
                )

            bbox_cells = [_cell(row, field) for field in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
            if role == "probe" and not any(bbox_cells):
                raise ValueError(f"CSV line {line_number}: probe bbox coordinates are required")
            if any(bbox_cells) and not all(bbox_cells):
                missing_bbox = next(
                    field for field, value in zip(
                        ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), bbox_cells
                    ) if not value
                )
                raise ValueError(f"CSV line {line_number}: {missing_bbox} is required with a bbox")
            bbox = (
                [_parse_number(value, field, line_number) for field, value in zip(
                    ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"), bbox_cells
                )]
                if all(bbox_cells) else None
            )
            tags_cell = _cell(row, "tags_json")
            if tags_cell:
                try:
                    tags = json.loads(tags_cell)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"CSV line {line_number}: tags_json is invalid JSON: {exc.msg}"
                    ) from exc
                if not isinstance(tags, dict):
                    raise ValueError(f"CSV line {line_number}: tags_json must contain a JSON object")
            else:
                tags = {}

            if role == "probe":
                condition = _cell(row, "condition")
                if not track_id:
                    raise ValueError(f"CSV line {line_number}: track_id is required for a probe face")
                if condition not in CONDITIONS:
                    raise ValueError(
                        f"CSV line {line_number}: condition must be one of {sorted(CONDITIONS)}"
                    )
                frame_index = _parse_integer(
                    _cell(row, "source_frame_index"), "source_frame_index", line_number
                )
                timestamp_cell = _cell(row, "timestamp_sec_estimate") or _cell(row, "timestamp_sec")
                timestamp = (
                    _parse_number(timestamp_cell, "timestamp_sec_estimate", line_number)
                    if timestamp_cell else None
                )
                key = (media_id, str(frame_index), condition)
                face_index = face_indices[key]
                face_indices[key] += 1
                sample_id = _cell(row, "sample_id") or (
                    f"{media_id}_f{frame_index:08d}_{condition}_face{face_index:02d}"
                )
                condition_spec = CONDITIONS[condition]
                records.append({
                    "sample_id": sample_id,
                    "media_id": media_id,
                    "media_path": resolved_media_path,
                    "role": "probe",
                    "condition": condition,
                    "qp": condition_spec["qp"],
                    "scale": condition_spec["scale"],
                    "source_frame_index": frame_index,
                    "timestamp_sec": timestamp,
                    "identity_id": identity_id,
                    "track_id": track_id,
                    "bbox_xyxy": bbox,
                    "split": split,
                    "tags": tags,
                })
            else:
                condition = _cell(row, "condition")
                if condition and condition != "HQ":
                    raise ValueError(f"CSV line {line_number}: gallery condition must be HQ")
                if Path(resolved_media_path).suffix.lower() not in {
                    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
                }:
                    raise ValueError(
                        f"CSV line {line_number}: gallery media_path must reference a still image"
                    )
                if track_id:
                    raise ValueError(f"CSV line {line_number}: gallery track_id must be blank")
                frame_index_cell = _cell(row, "source_frame_index")
                timestamp_cell = _cell(row, "timestamp_sec_estimate") or _cell(row, "timestamp_sec")
                if frame_index_cell or timestamp_cell:
                    raise ValueError(
                        f"CSV line {line_number}: gallery records must reference still images "
                        "without frame index or timestamp"
                    )
                key = (media_id, identity_id, "HQ")
                face_index = face_indices[key]
                face_indices[key] += 1
                sample_id = _cell(row, "sample_id") or (
                    f"{media_id}_{identity_id}_gallery{face_index:02d}"
                )
                records.append({
                    "sample_id": sample_id,
                    "media_id": media_id,
                    "media_path": resolved_media_path,
                    "role": "gallery",
                    "condition": "HQ",
                    "qp": None,
                    "scale": 1.0,
                    "source_frame_index": None,
                    "timestamp_sec": None,
                    "identity_id": identity_id,
                    "track_id": None,
                    "bbox_xyxy": bbox,
                    "split": split,
                    "tags": tags,
                })

    return records, skipped_rows


def write_validated_manifest(
    output_path: str | Path,
    records: list[dict[str, object]],
    data_root: str | Path,
    *,
    append: bool = False,
    check_files: bool = False,
) -> int:
    """Atomically write records only after the combined manifest validates."""
    output_path = Path(output_path).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not append:
        raise FileExistsError(f"output manifest already exists; pass --append to extend it: {output_path}")

    prior_text = output_path.read_text(encoding="utf-8") if output_path.exists() else ""
    new_text = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    chunks = [chunk.rstrip() for chunk in (prior_text, new_text) if chunk.strip()]
    combined_text = "\n".join(chunks) + ("\n" if chunks else "")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".jsonl.tmp",
            prefix=f".{output_path.name}.", dir=output_path.parent, delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(combined_text)
        count, errors = validate_manifest(temporary_path, data_root, check_files=check_files)
        if errors:
            raise ValueError("converted manifest failed validation: " + "; ".join(errors[:12]))
        if count == 0:
            raise ValueError("no annotated face records were found in the CSV input")
        temporary_path.replace(output_path)
        temporary_path = None
        return count
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, nargs="+", help="one or more annotation CSV files")
    parser.add_argument("--output", required=True, help="destination manifest JSONL")
    parser.add_argument("--role", choices=["probe", "gallery"], default="probe",
                        help="probe converts video annotations; gallery converts still-image records")
    parser.add_argument("--data-root", default=str(ROOT / "data" / "identity"))
    parser.add_argument("--media-path", help="fallback relative media_path for CSV rows with an empty column")
    parser.add_argument("--split", choices=["train", "validation", "test"],
                        help="fallback split for CSV rows with an empty split column")
    parser.add_argument("--append", action="store_true", help="append rows to an existing manifest")
    parser.add_argument("--check-files", action="store_true",
                        help="require every referenced media file to exist under --data-root")
    args = parser.parse_args()

    try:
        converted: list[dict[str, object]] = []
        skipped = 0
        for csv_path in args.input:
            records, skipped_count = convert_annotation_csv(
                csv_path,
                role=args.role,
                media_path=args.media_path,
                default_split=args.split,
            )
            converted.extend(records)
            skipped += skipped_count
        count = write_validated_manifest(
            args.output,
            converted,
            args.data_root,
            append=args.append,
            check_files=args.check_files,
        )
    except (csv.Error, FileExistsError, OSError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(f"[ok] manifest validated: {count} record(s)")
    print(f"[ok] skipped blank annotation rows: {skipped}")
    print(f"[ok] output: {Path(args.output).expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
