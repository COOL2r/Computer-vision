"""Gallery matching for face embeddings; model inference is provided elsewhere."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class GalleryIndex:
    """Normalized mean prototypes, one row per sorted identity ID."""

    identity_ids: tuple[str, ...]
    prototypes: np.ndarray


def _as_embedding_matrix(embeddings: object) -> np.ndarray:
    try:
        matrix = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("embeddings must be a rectangular numeric matrix") from exc
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty 2D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("embeddings must contain only finite values")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("embeddings must have non-zero finite L2 norms")
    return matrix / norms[:, np.newaxis]


def build_gallery_index(
    embeddings: object,
    identity_ids: Sequence[str],
) -> GalleryIndex:
    """Build one normalized mean prototype per identity from gallery vectors.

    Each input embedding is L2-normalized first. Embeddings for the same ID are
    averaged, then the mean vector is normalized again. This function does not
    infer a face embedding model or choose an acceptance threshold.
    """
    matrix = _as_embedding_matrix(embeddings)
    ids = tuple(identity_ids)
    if len(ids) != matrix.shape[0]:
        raise ValueError("identity_ids count must match the number of embeddings")
    if any(not isinstance(identity_id, str) or not identity_id.strip() for identity_id in ids):
        raise ValueError("identity IDs must be non-empty strings")
    if any(identity_id == "unknown" for identity_id in ids):
        raise ValueError("'unknown' is an inference result and cannot be a gallery identity")

    unique_ids = tuple(sorted(set(ids)))
    prototypes: list[np.ndarray] = []
    for identity_id in unique_ids:
        identity_vectors = matrix[[index for index, value in enumerate(ids) if value == identity_id]]
        mean_vector = identity_vectors.mean(axis=0)
        norm = float(np.linalg.norm(mean_vector))
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f"gallery vectors for {identity_id!r} cancel to a zero prototype")
        prototypes.append(mean_vector / norm)

    prototype_matrix = np.asarray(prototypes, dtype=np.float32)
    prototype_matrix.setflags(write=False)
    return GalleryIndex(identity_ids=unique_ids, prototypes=prototype_matrix)


def match_embedding(
    query_embedding: object,
    gallery: GalleryIndex,
    threshold: float,
) -> dict[str, str | float]:
    """Return the nearest identity if cosine similarity meets ``threshold``.

    The threshold must be supplied by the caller and should be calibrated on a
    separate validation set before reporting recognition performance.
    """
    if not gallery.identity_ids or gallery.prototypes.ndim != 2:
        raise ValueError("gallery index must contain at least one identity prototype")
    if gallery.prototypes.shape[0] != len(gallery.identity_ids):
        raise ValueError("gallery index identity and prototype counts do not match")
    if (not isinstance(threshold, (int, float, np.integer, np.floating))
            or isinstance(threshold, (bool, np.bool_)) or not math.isfinite(float(threshold))
            or not -1.0 <= float(threshold) <= 1.0):
        raise ValueError("threshold must be a finite number from -1 through 1")

    query = _as_embedding_matrix([query_embedding])
    if query.shape[1] != gallery.prototypes.shape[1]:
        raise ValueError("query embedding dimension must match the gallery")
    similarities = gallery.prototypes @ query[0]
    best_index = int(np.argmax(similarities))
    best_score = float(np.clip(similarities[best_index], -1.0, 1.0))
    accepted = best_score >= float(threshold)
    return {
        "predicted_identity_id": gallery.identity_ids[best_index] if accepted else "unknown",
        "similarity": best_score,
        "decision": "match" if accepted else "unknown",
    }
