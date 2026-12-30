"""Build a normalized identity gallery index from the JSONL protocol."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np

from .identity_manifest import validate_manifest
from .identity_matcher import GalleryIndex, build_gallery_index


class _EmbeddingExtractor(Protocol):
    def extract(self, frame_bgr: np.ndarray) -> list[dict[str, object]]: ...


def _iou(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def extract_manifest_embeddings(
    records: Sequence[dict[str, object]],
    extractor: _EmbeddingExtractor,
    data_root: str | Path,
) -> np.ndarray:
    """Extract one annotated face vector per still-image or video-frame record."""
    data_root = Path(data_root).expanduser().resolve()
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    captures: dict[Path, cv2.VideoCapture] = {}
    embeddings: list[np.ndarray] = []
    try:
        for record in records:
            media_path = (data_root / str(record["media_path"])).resolve()
            try:
                media_path.relative_to(data_root)
            except ValueError as exc:
                raise ValueError(
                    f"sample {record.get('sample_id')} media_path escapes data root"
                ) from exc
            if media_path.suffix.lower() in image_suffixes:
                image = cv2.imread(str(media_path), cv2.IMREAD_COLOR)
            else:
                frame_index = record.get("source_frame_index")
                if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
                    raise ValueError(
                        f"sample {record.get('sample_id')} needs source_frame_index for video media"
                    )
                capture = captures.get(media_path)
                if capture is None:
                    capture = cv2.VideoCapture(str(media_path))
                    if not capture.isOpened():
                        capture.release()
                        raise ValueError(f"could not open media: {record['media_path']}")
                    captures[media_path] = capture
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, image = capture.read()
                if not ok:
                    image = None
            if image is None:
                raise ValueError(
                    f"sample {record.get('sample_id')} media could not be decoded: "
                    f"{record['media_path']}"
                )

            detections = extractor.extract(image)
            if not detections:
                raise ValueError(f"no face detected for sample {record.get('sample_id')}")
            annotation_box = record.get("bbox_xyxy")
            if annotation_box is None:
                if len(detections) != 1:
                    raise ValueError(
                        f"sample {record.get('sample_id')} has {len(detections)} detected faces; "
                        "add bbox_xyxy to select one"
                    )
                selected = detections[0]
            else:
                gt_box = [float(value) for value in annotation_box]
                overlaps = [
                    _iou(gt_box, [float(value) for value in face["bbox_xyxy"]])
                    for face in detections
                ]
                best = int(np.argmax(overlaps))
                if overlaps[best] <= 0:
                    raise ValueError(
                        f"bbox_xyxy does not overlap a detected face for sample "
                        f"{record.get('sample_id')}"
                    )
                selected = detections[best]
            embeddings.append(np.asarray(selected["embedding"], dtype=np.float32).reshape(-1))
    finally:
        for capture in captures.values():
            capture.release()

    if not embeddings:
        raise ValueError("no manifest records were selected for embedding extraction")
    try:
        return np.stack(embeddings).astype(np.float32, copy=False)
    except ValueError as exc:
        raise ValueError("manifest samples produced inconsistent embedding dimensions") from exc


def load_gallery_index(
    manifest_path: str | Path,
    extractor: _EmbeddingExtractor,
    data_root: str | Path | None = None,
) -> tuple[GalleryIndex, dict[str, object]]:
    """Read gallery image records, extract one face embedding per record, and index them.

    Gallery media must be still images with exactly one detected face, unless a
    manifest bbox is present to select the intended face by positive IoU. This
    loader does not persist the extracted vectors.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    if data_root is None:
        data_root = manifest_path.parent.parent
    data_root = Path(data_root).expanduser().resolve()
    count, errors = validate_manifest(manifest_path, data_root, check_files=True)
    if errors:
        raise ValueError("Invalid identity manifest: " + "; ".join(errors[:8]))
    if count == 0:
        raise ValueError("Identity manifest contains no records")

    gallery_records: list[dict[str, object]] = []
    for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("role") == "gallery":
            record["_line_number"] = line_number
            gallery_records.append(record)
    if not gallery_records:
        raise ValueError("Identity manifest contains no gallery records")
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    for record in gallery_records:
        if record.get("source_frame_index") is not None or Path(str(record["media_path"])).suffix.lower() not in image_suffixes:
            raise ValueError(
                f"gallery sample {record.get('sample_id')} must reference a still image "
                "with source_frame_index=null"
            )

    identity_ids: list[str] = []
    for record in gallery_records:
        identity_ids.append(str(record["identity_id"]))

    embeddings = extract_manifest_embeddings(gallery_records, extractor, data_root)
    index = build_gallery_index(embeddings, identity_ids)
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    metadata: dict[str, object] = {
        "manifest_file": manifest_path.name,
        "manifest_sha256": manifest_hash,
        "gallery_samples": len(gallery_records),
        "gallery_identities": len(index.identity_ids),
    }
    return index, metadata
