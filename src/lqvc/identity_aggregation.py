"""Aggregate frame embeddings and gallery matches into per-track results."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .identity_matcher import GalleryIndex, match_embedding


class TrackIdentityAggregator:
    """Keep one running feature sum per anonymous track, without saving vectors."""

    def __init__(self) -> None:
        self._tracks: dict[str, dict[str, Any]] = {}

    def update(self, track_id: str, frame_index: int, embedding: object) -> None:
        if not isinstance(track_id, str) or not track_id.strip():
            raise ValueError("track_id must be a non-empty string")
        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")
        try:
            vector = np.asarray(embedding, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("embedding must be a numeric vector") from exc
        if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("embedding must be a finite non-empty vector")
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("embedding must have non-zero norm")
        normalized = vector / norm

        record = self._tracks.get(track_id)
        if record is None:
            self._tracks[track_id] = {
                "embedding_sum": normalized.copy(),
                "observation_count": 1,
                "first_frame_index": frame_index,
                "last_frame_index": frame_index,
            }
            return
        if normalized.size != record["embedding_sum"].size:
            raise ValueError("embedding dimension changed within one track")
        if frame_index < record["last_frame_index"]:
            raise ValueError("frame_index must be non-decreasing within one track")
        record["embedding_sum"] += normalized
        record["observation_count"] += 1
        record["last_frame_index"] = frame_index

    def summaries(
        self,
        gallery: GalleryIndex | None = None,
        identity_threshold: float | None = None,
    ) -> list[dict[str, object]]:
        """Return one summary per track; match its normalized mean to a gallery if given."""
        if gallery is None and identity_threshold is not None:
            raise ValueError("identity_threshold requires a gallery")
        if gallery is not None and identity_threshold is None:
            raise ValueError("identity_threshold is required when a gallery is provided")

        results: list[dict[str, object]] = []
        ordered = sorted(
            self._tracks.items(),
            key=lambda item: (item[1]["first_frame_index"], item[0]),
        )
        for track_id, record in ordered:
            mean_vector = record["embedding_sum"] / record["observation_count"]
            mean_norm = float(np.linalg.norm(mean_vector))
            if not math.isfinite(mean_norm) or mean_norm <= 0:
                identity_result: dict[str, object] = {
                    "predicted_identity_id": "unknown" if gallery is not None else None,
                    "similarity": None,
                    "decision": "degenerate_track_embedding" if gallery is not None else "track_only",
                }
            elif gallery is None:
                identity_result = {
                    "predicted_identity_id": None,
                    "similarity": None,
                    "decision": "track_only",
                }
            else:
                identity_result = match_embedding(mean_vector, gallery, identity_threshold)

            results.append({
                "track_id": track_id,
                "observation_count": record["observation_count"],
                "first_frame_index": record["first_frame_index"],
                "last_frame_index": record["last_frame_index"],
                "span_frames": record["last_frame_index"] - record["first_frame_index"] + 1,
                **identity_result,
            })
        return results
