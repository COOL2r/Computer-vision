"""Short-gap within-video track association using face boxes and embeddings."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .identity_metrics import maximum_weight_assignment


@dataclass
class _Track:
    track_id: str
    bbox_xyxy: tuple[float, float, float, float]
    embedding: np.ndarray
    last_frame_index: int


class EmbeddingTrackLinker:
    """Associate frame detections and optionally reconnect dormant cross-shot tracks.

    ``embedding_threshold`` and ``iou_threshold`` are explicit because they
    should be tuned on validation data before recognition results are reported.
    A candidate pair is allowed when either the cosine similarity or box IoU
    reaches its threshold. Active candidate pairs are processed by similarity +
    IoU. Optional cross-shot relinking only compares embeddings against tracks
    that have already expired from the short-gap active set.
    """

    def __init__(
        self,
        embedding_threshold: float,
        iou_threshold: float,
        max_gap_frames: int,
        embedding_momentum: float = 0.7,
        relink_embedding_threshold: float | None = None,
        relink_max_gap_frames: int = 0,
        relink_margin: float = 0.05,
    ) -> None:
        if (not isinstance(embedding_threshold, (int, float))
                or isinstance(embedding_threshold, bool)
                or not math.isfinite(float(embedding_threshold))
                or not -1 <= float(embedding_threshold) <= 1):
            raise ValueError("embedding_threshold must be a finite number from -1 through 1")
        if (not isinstance(iou_threshold, (int, float)) or isinstance(iou_threshold, bool)
                or not math.isfinite(float(iou_threshold)) or not 0 <= float(iou_threshold) <= 1):
            raise ValueError("iou_threshold must be a finite number from 0 through 1")
        if not isinstance(max_gap_frames, int) or isinstance(max_gap_frames, bool) or max_gap_frames < 0:
            raise ValueError("max_gap_frames must be a non-negative integer")
        if (not isinstance(embedding_momentum, (int, float))
                or isinstance(embedding_momentum, bool)
                or not math.isfinite(float(embedding_momentum))
                or not 0 <= float(embedding_momentum) < 1):
            raise ValueError("embedding_momentum must be from 0 inclusive to 1 exclusive")
        if (not isinstance(relink_max_gap_frames, int) or isinstance(relink_max_gap_frames, bool)
                or relink_max_gap_frames < 0):
            raise ValueError("relink_max_gap_frames must be a non-negative integer")
        if relink_embedding_threshold is not None and (
            not isinstance(relink_embedding_threshold, (int, float))
            or isinstance(relink_embedding_threshold, bool)
            or not math.isfinite(float(relink_embedding_threshold))
            or not -1 <= float(relink_embedding_threshold) <= 1
        ):
            raise ValueError("relink_embedding_threshold must be a finite number from -1 through 1")
        if (not isinstance(relink_margin, (int, float)) or isinstance(relink_margin, bool)
                or not math.isfinite(float(relink_margin)) or not 0 <= float(relink_margin) <= 2):
            raise ValueError("relink_margin must be from 0 through 2")
        if relink_embedding_threshold is None and relink_max_gap_frames != 0:
            raise ValueError("relink_embedding_threshold is required when relinking is enabled")
        if relink_embedding_threshold is not None and relink_max_gap_frames <= max_gap_frames:
            raise ValueError("relink_max_gap_frames must exceed max_gap_frames")

        self.embedding_threshold = float(embedding_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_gap_frames = max_gap_frames
        self.embedding_momentum = float(embedding_momentum)
        self.relink_embedding_threshold = (
            None if relink_embedding_threshold is None else float(relink_embedding_threshold)
        )
        self.relink_max_gap_frames = relink_max_gap_frames
        self.relink_margin = float(relink_margin)
        self._active: dict[str, _Track] = {}
        self._dormant: dict[str, _Track] = {}
        self.reconnection_count = 0
        self._next_track_number = 1
        self._last_frame_index: int | None = None

    @staticmethod
    def _validate_detection(detection: Any, index: int) -> tuple[tuple[float, ...], np.ndarray]:
        if not isinstance(detection, dict):
            raise ValueError(f"detection {index} must be an object")
        bbox = detection.get("bbox_xyxy")
        if not isinstance(bbox, (list, tuple, np.ndarray)) or len(bbox) != 4:
            raise ValueError(f"detection {index} bbox_xyxy must contain four numbers")
        try:
            bbox_values = tuple(float(value) for value in bbox)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"detection {index} bbox_xyxy must contain four numbers") from exc
        if not all(math.isfinite(value) for value in bbox_values):
            raise ValueError(f"detection {index} bbox_xyxy must contain finite values")
        if bbox_values[0] < 0 or bbox_values[1] < 0 or bbox_values[2] <= bbox_values[0] or bbox_values[3] <= bbox_values[1]:
            raise ValueError(f"detection {index} bbox_xyxy must have positive area")

        try:
            embedding = np.asarray(detection.get("embedding"), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"detection {index} embedding must be a numeric vector") from exc
        if embedding.ndim != 1 or embedding.size == 0 or not np.isfinite(embedding).all():
            raise ValueError(f"detection {index} embedding must be a finite non-empty vector")
        norm = float(np.linalg.norm(embedding))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"detection {index} embedding must have non-zero norm")
        return bbox_values, embedding / norm

    @staticmethod
    def _iou(first: tuple[float, ...], second: tuple[float, ...]) -> float:
        left = max(first[0], second[0])
        top = max(first[1], second[1])
        right = min(first[2], second[2])
        bottom = min(first[3], second[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        first_area = (first[2] - first[0]) * (first[3] - first[1])
        second_area = (second[2] - second[0]) * (second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    def reset(self) -> None:
        """Start a new video and reset anonymous track numbering."""
        self._active.clear()
        self._dormant.clear()
        self.reconnection_count = 0
        self._next_track_number = 1
        self._last_frame_index = None

    def update(self, frame_index: int, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach stable ``track_id`` values to a frame's detection records."""
        if (not isinstance(frame_index, int) or isinstance(frame_index, bool)
                or frame_index < 0):
            raise ValueError("frame_index must be a non-negative integer")
        if self._last_frame_index is not None and frame_index <= self._last_frame_index:
            raise ValueError("frame_index must increase for every update")
        if not isinstance(detections, list):
            raise TypeError("detections must be a list")

        prepared = [self._validate_detection(detection, index)
                    for index, detection in enumerate(detections)]
        self._last_frame_index = frame_index
        if self.relink_embedding_threshold is not None:
            newly_dormant = {
                track_id: track for track_id, track in self._active.items()
                if frame_index - track.last_frame_index > self.max_gap_frames
                and frame_index - track.last_frame_index <= self.relink_max_gap_frames
            }
            self._dormant.update(newly_dormant)
        self._active = {
            track_id: track
            for track_id, track in self._active.items()
            if frame_index - track.last_frame_index <= self.max_gap_frames
        }
        if self.relink_embedding_threshold is not None:
            self._dormant = {
                track_id: track for track_id, track in self._dormant.items()
                if frame_index - track.last_frame_index <= self.relink_max_gap_frames
            }
        expected_dims = {track.embedding.size for track in self._active.values()}
        expected_dims.update(track.embedding.size for track in self._dormant.values())
        expected_dims.update(embedding.size for _, embedding in prepared)
        if len(expected_dims) > 1:
            raise ValueError("all active track and detection embeddings must have one dimension")

        candidates: list[tuple[float, str, int, float, float]] = []
        for track_id, track in self._active.items():
            for detection_index, (bbox, embedding) in enumerate(prepared):
                similarity = float(np.dot(track.embedding, embedding))
                overlap = self._iou(track.bbox_xyxy, bbox)
                if similarity >= self.embedding_threshold or overlap >= self.iou_threshold:
                    candidates.append((similarity + overlap, track_id, detection_index,
                                       similarity, overlap))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        matched_tracks: set[str] = set()
        matched_detections: dict[int, str] = {}
        for _, track_id, detection_index, _, _ in candidates:
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            matched_tracks.add(track_id)
            matched_detections[detection_index] = track_id

        if self.relink_embedding_threshold is not None and self._dormant:
            dormant_ids = sorted(self._dormant)
            unmatched_detection_indices = [
                index for index in range(len(prepared)) if index not in matched_detections
            ]
            if unmatched_detection_indices:
                scores = np.asarray([
                    [float(np.dot(self._dormant[track_id].embedding,
                                  prepared[detection_index][1]))
                     for detection_index in unmatched_detection_indices]
                    for track_id in dormant_ids
                ], dtype=np.float64)
                track_clear = np.ones(len(dormant_ids), dtype=bool)
                detection_clear = np.ones(len(unmatched_detection_indices), dtype=bool)
                if self.relink_margin > 0:
                    if scores.shape[1] > 1:
                        ordered = np.sort(scores, axis=1)
                        track_clear = ordered[:, -1] - ordered[:, -2] >= self.relink_margin
                    if scores.shape[0] > 1:
                        ordered = np.sort(scores, axis=0)
                        detection_clear = ordered[-1, :] - ordered[-2, :] >= self.relink_margin
                valid = (scores >= self.relink_embedding_threshold)
                valid &= track_clear[:, None] & detection_clear[None, :]
                reward = 2.0 * min(scores.shape) + 1.0
                weights = np.where(valid, reward + scores, 0.0)
                for track_index, candidate_index in maximum_weight_assignment(weights):
                    if not valid[track_index, candidate_index]:
                        continue
                    track_id = dormant_ids[track_index]
                    detection_index = unmatched_detection_indices[candidate_index]
                    track = self._dormant.pop(track_id)
                    bbox = prepared[detection_index][0]
                    self._active[track_id] = _Track(
                        track_id=track_id,
                        bbox_xyxy=bbox,
                        embedding=track.embedding,
                        last_frame_index=frame_index,
                    )
                    matched_detections[detection_index] = track_id
                    self.reconnection_count += 1

        output: list[dict[str, Any]] = []
        for index, (detection, (bbox, embedding)) in enumerate(zip(detections, prepared)):
            track_id = matched_detections.get(index)
            if track_id is None:
                track_id = f"track_{self._next_track_number:06d}"
                self._next_track_number += 1
                updated_embedding = embedding
            else:
                track = self._active[track_id]
                fused = (self.embedding_momentum * track.embedding
                         + (1.0 - self.embedding_momentum) * embedding)
                norm = float(np.linalg.norm(fused))
                updated_embedding = fused / norm if norm > 0 else embedding

            self._active[track_id] = _Track(
                track_id=track_id,
                bbox_xyxy=bbox,
                embedding=updated_embedding.astype(np.float32, copy=False),
                last_frame_index=frame_index,
            )
            result = {key: value for key, value in detection.items() if key != "embedding"}
            result["frame_index"] = frame_index
            result["track_id"] = track_id
            output.append(result)
        return output
