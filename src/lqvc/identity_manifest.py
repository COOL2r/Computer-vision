"""Validation helpers for the video identity recognition JSONL manifest."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

CONDITIONS = {
    "HO": {"qp": 0, "scale": 1.0},
    "MO": {"qp": 37, "scale": 1.0},
    "LO": {"qp": 47, "scale": 1.0},
    "HD": {"qp": 0, "scale": 0.5},
    "MD": {"qp": 37, "scale": 0.5},
    "LD": {"qp": 47, "scale": 0.5},
}

_ROLES = {"gallery", "probe"}
_SPLITS = {"train", "validation", "test"}
_REQUIRED_FIELDS = {
    "sample_id",
    "media_id",
    "media_path",
    "role",
    "condition",
    "qp",
    "scale",
    "source_frame_index",
    "timestamp_sec",
    "identity_id",
    "track_id",
    "bbox_xyxy",
    "split",
    "tags",
}


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_record(record: Any, line_number: int) -> list[str]:
    prefix = f"line {line_number}"
    errors: list[str] = []
    if not isinstance(record, dict):
        return [f"{prefix}: expected a JSON object"]

    missing = sorted(_REQUIRED_FIELDS - record.keys())
    if missing:
        errors.append(f"{prefix}: missing required fields: {', '.join(missing)}")

    for field in ("sample_id", "media_id", "media_path", "identity_id"):
        if field in record and (not isinstance(record[field], str) or not record[field].strip()):
            errors.append(f"{prefix}: {field} must be a non-empty string")

    if record.get("identity_id") == "unknown":
        errors.append(f"{prefix}: identity_id is ground truth; use a real dataset ID, not 'unknown'")

    path = record.get("media_path")
    if isinstance(path, str) and path.strip():
        normalized = path.replace("\\", "/")
        path_parts = normalized.split("/")
        if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":") or ".." in path_parts:
            errors.append(f"{prefix}: media_path must stay inside data/identity")

    role = record.get("role")
    if not isinstance(role, str) or role not in _ROLES:
        errors.append(f"{prefix}: role must be one of {sorted(_ROLES)}")

    condition = record.get("condition")
    if role == "gallery":
        if condition != "HQ":
            errors.append(f"{prefix}: gallery samples must use condition 'HQ'")
        if record.get("qp") is not None:
            errors.append(f"{prefix}: gallery samples must have qp=null")
        scale = record.get("scale")
        if not _is_finite_number(scale) or not math.isclose(float(scale), 1.0, abs_tol=1e-9):
            errors.append(f"{prefix}: gallery samples must have scale=1.0")
    elif role == "probe":
        expected = CONDITIONS.get(condition) if isinstance(condition, str) else None
        if expected is None:
            errors.append(f"{prefix}: probe condition must be one of {sorted(CONDITIONS)}")
        else:
            qp = record.get("qp")
            if not isinstance(qp, int) or isinstance(qp, bool) or qp != expected["qp"]:
                errors.append(f"{prefix}: {condition} requires qp={expected['qp']}")
            scale = record.get("scale")
            if not _is_finite_number(scale) or not math.isclose(
                float(scale), expected["scale"], abs_tol=1e-9
            ):
                errors.append(f"{prefix}: {condition} requires scale={expected['scale']}")

    frame_index = record.get("source_frame_index")
    if frame_index is not None and (
        not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0
    ):
        errors.append(f"{prefix}: source_frame_index must be a non-negative integer or null")

    timestamp = record.get("timestamp_sec")
    if timestamp is not None and (not _is_finite_number(timestamp) or timestamp < 0):
        errors.append(f"{prefix}: timestamp_sec must be a non-negative number or null")

    track_id = record.get("track_id")
    if track_id is not None and (not isinstance(track_id, str) or not track_id.strip()):
        errors.append(f"{prefix}: track_id must be a non-empty string or null")

    bbox = record.get("bbox_xyxy")
    if bbox is not None:
        if (not isinstance(bbox, list) or len(bbox) != 4
                or not all(_is_finite_number(value) for value in bbox)):
            errors.append(f"{prefix}: bbox_xyxy must contain four finite numbers or be null")
        elif bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            errors.append(f"{prefix}: bbox_xyxy must have non-negative top-left and positive area")

    split = record.get("split")
    if not isinstance(split, str) or split not in _SPLITS:
        errors.append(f"{prefix}: split must be one of {sorted(_SPLITS)}")
    if not isinstance(record.get("tags"), dict):
        errors.append(f"{prefix}: tags must be a JSON object")

    return errors


def validate_manifest(
    manifest_path: str | Path,
    data_root: str | Path | None = None,
    check_files: bool = False,
) -> tuple[int, list[str]]:
    """Return (record_count, errors) for a UTF-8 JSONL manifest.

    When ``check_files`` is true, each safe relative ``media_path`` must exist
    under ``data_root``. The default data root is ``data/identity`` next to the
    repository root inferred from the manifest location.
    """
    manifest_path = Path(manifest_path)
    errors: list[str] = []
    seen_sample_ids: set[str] = set()
    record_count = 0

    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return 0, [f"cannot read manifest {manifest_path}: {exc}"]

    if data_root is None:
        # Expected location: <repo>/data/identity/annotations/manifest.jsonl
        data_root = manifest_path.parent.parent
    data_root = Path(data_root).resolve()

    for line_number, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
            continue

        record_count += 1
        record_errors = _validate_record(record, line_number)
        errors.extend(record_errors)
        if not isinstance(record, dict):
            continue

        sample_id = record.get("sample_id")
        if isinstance(sample_id, str) and sample_id.strip():
            if sample_id in seen_sample_ids:
                errors.append(f"line {line_number}: duplicate sample_id {sample_id!r}")
            seen_sample_ids.add(sample_id)

        media_path = record.get("media_path")
        if check_files and isinstance(media_path, str) and media_path.strip():
            candidate = (data_root / Path(media_path.replace("\\", "/"))).resolve()
            try:
                candidate.relative_to(data_root)
            except ValueError:
                errors.append(f"line {line_number}: media_path escapes data root")
            else:
                if not candidate.is_file():
                    errors.append(f"line {line_number}: media file not found: {media_path}")

    return record_count, errors
