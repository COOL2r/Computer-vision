"""Detection-level spatial matching and identity tracking metric evaluation."""
from __future__ import annotations

import math
from typing import Any, Sequence

from .identity_metrics import maximum_weight_assignment, tracking_metrics


def _box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def match_boxes_by_iou(
    ground_truth_boxes: Sequence[Sequence[float]],
    predicted_boxes: Sequence[Sequence[float]],
    iou_threshold: float,
) -> list[tuple[int, int]]:
    """Match boxes one-to-one, maximizing match count before total IoU."""
    if (not isinstance(iou_threshold, (int, float)) or isinstance(iou_threshold, bool)
            or not math.isfinite(float(iou_threshold)) or not 0 < float(iou_threshold) <= 1):
        raise ValueError("iou_threshold must be greater than 0 and at most 1")
    for name, boxes in (("ground_truth_boxes", ground_truth_boxes),
                        ("predicted_boxes", predicted_boxes)):
        for index, box in enumerate(boxes):
            if len(box) != 4:
                raise ValueError(f"{name}[{index}] must contain four coordinates")
            if not all(math.isfinite(float(value)) for value in box):
                raise ValueError(f"{name}[{index}] must contain finite coordinates")
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError(f"{name}[{index}] must have positive area")
    if not ground_truth_boxes or not predicted_boxes:
        return []

    overlaps = [
        [_box_iou(gt_box, pred_box) for pred_box in predicted_boxes]
        for gt_box in ground_truth_boxes
    ]
    reward = min(len(ground_truth_boxes), len(predicted_boxes)) + 1.0
    weights = [
        [reward + overlap if overlap >= iou_threshold else 0.0 for overlap in row]
        for row in overlaps
    ]
    assignment = maximum_weight_assignment(weights)
    return [
        (gt_index, pred_index)
        for gt_index, pred_index in assignment
        if overlaps[gt_index][pred_index] >= iou_threshold
    ]


def evaluate_track_records(
    ground_truth_records: Sequence[dict[str, Any]],
    predicted_records: Sequence[dict[str, Any]],
    iou_threshold: float,
) -> dict[str, float | int]:
    """Evaluate track IDs from frame records with boxes and anonymous IDs.

    Ground-truth records use ``source_frame_index`` (falling back to
    ``frame_index``); predictions use ``frame_index``. Both sides require
    ``bbox_xyxy`` and a non-empty ``track_id``.
    """
    ground_truth_by_frame: dict[int, list[dict[str, Any]]] = {}
    predicted_by_frame: dict[int, list[dict[str, Any]]] = {}

    def collect(records: Sequence[dict[str, Any]], destination: dict[int, list[dict[str, Any]]],
                ground_truth: bool) -> None:
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"record {index} must be an object")
            frame_index = (record.get("source_frame_index", record.get("frame_index"))
                           if ground_truth else record.get("frame_index"))
            track_id = record.get("track_id")
            box = record.get("bbox_xyxy")
            if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
                raise ValueError(f"record {index} has no valid frame index")
            if not isinstance(track_id, str) or not track_id.strip():
                raise ValueError(f"record {index} has no valid track_id")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise ValueError(f"record {index} has no valid bbox_xyxy")
            destination.setdefault(frame_index, []).append(record)

    collect(ground_truth_records, ground_truth_by_frame, ground_truth=True)
    collect(predicted_records, predicted_by_frame, ground_truth=False)

    frame_matches: list[tuple[int, str, str]] = []
    for frame_index in sorted(set(ground_truth_by_frame) | set(predicted_by_frame)):
        gt_records = ground_truth_by_frame.get(frame_index, [])
        pred_records = predicted_by_frame.get(frame_index, [])
        pairs = match_boxes_by_iou(
            [record["bbox_xyxy"] for record in gt_records],
            [record["bbox_xyxy"] for record in pred_records],
            iou_threshold,
        )
        for gt_index, pred_index in pairs:
            frame_matches.append((
                frame_index,
                gt_records[gt_index]["track_id"],
                pred_records[pred_index]["track_id"],
            ))

    results = tracking_metrics(
        frame_matches,
        total_ground_truth_detections=len(ground_truth_records),
        total_predicted_detections=len(predicted_records),
    )
    results["iou_threshold"] = float(iou_threshold)
    return results
