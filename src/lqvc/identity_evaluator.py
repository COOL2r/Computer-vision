"""Compute verification and gallery retrieval metrics from face embeddings."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .identity_metrics import retrieval_metrics, verification_metrics
from .identity_matcher import build_gallery_index


def _normalize_embeddings(embeddings: object, name: str) -> np.ndarray:
    try:
        matrix = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric matrix") from exc
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError(f"{name} must contain non-zero finite vectors")
    return matrix / norms[:, None]


def evaluate_identity_embeddings(
    gallery_embeddings: object,
    gallery_identity_ids: Sequence[str],
    query_embeddings: object,
    query_identity_ids: Sequence[str],
    *,
    far_target: float = 0.01,
    identity_threshold: float | None = None,
    verification_threshold: float | None = None,
) -> dict[str, object]:
    """Evaluate 1:1 verification and sample-level 1:N gallery retrieval.

    The gallery is deliberately kept at sample level for retrieval mAP. This
    makes mAP meaningful when an identity has multiple enrolled images.
    ``identity_threshold`` is the validation-calibrated cutoff used by the
    1:N prototype matcher. Pairwise verification metrics keep their separately
    selected 1:1 threshold. A 1:N cutoff can only be calibrated when both
    in-gallery and out-of-gallery query identities are present.
    """
    gallery_ids = tuple(gallery_identity_ids)
    query_ids = tuple(query_identity_ids)
    if len(gallery_ids) == 0 or len(query_ids) == 0:
        raise ValueError("gallery and query identity IDs must both be non-empty")
    if any(not isinstance(value, str) or not value.strip() for value in (*gallery_ids, *query_ids)):
        raise ValueError("gallery and query identity IDs must be non-empty strings")

    gallery = _normalize_embeddings(gallery_embeddings, "gallery_embeddings")
    queries = _normalize_embeddings(query_embeddings, "query_embeddings")
    if gallery.shape[0] != len(gallery_ids) or queries.shape[0] != len(query_ids):
        raise ValueError("embedding row counts must match their identity ID counts")
    if gallery.shape[1] != queries.shape[1]:
        raise ValueError("gallery and query embedding dimensions must match")
    for name, value in (
        ("identity_threshold", identity_threshold),
        ("verification_threshold", verification_threshold),
    ):
        if value is not None and (
            not isinstance(value, (int, float, np.integer, np.floating))
            or isinstance(value, (bool, np.bool_))
            or not np.isfinite(float(value))
            or not -1.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"{name} must be a finite cosine score from -1 through 1")

    similarities = np.clip(queries @ gallery.T, -1.0, 1.0)
    same_identity = np.equal.outer(np.asarray(query_ids, dtype=object),
                                   np.asarray(gallery_ids, dtype=object))
    verification = verification_metrics(
        similarities.reshape(-1),
        same_identity.reshape(-1),
        far_target=far_target,
        threshold=verification_threshold,
    )
    retrieval = retrieval_metrics(similarities, gallery_ids, query_ids)
    gallery_index = build_gallery_index(gallery, gallery_ids)
    prototype_similarities = np.clip(queries @ gallery_index.prototypes.T, -1.0, 1.0)
    best_columns = np.argmax(prototype_similarities, axis=1)
    best_scores = prototype_similarities[np.arange(len(query_ids)), best_columns]
    predicted_ids = np.asarray(gallery_index.identity_ids, dtype=object)[best_columns]
    query_id_array = np.asarray(query_ids, dtype=object)
    known_mask = np.isin(query_id_array, gallery_index.identity_ids)
    unknown_mask = ~known_mask
    known_count = int(np.count_nonzero(known_mask))
    unknown_count = int(np.count_nonzero(unknown_mask))

    if identity_threshold is None and known_count and unknown_count:
        candidates = np.concatenate((
            [np.nextafter(float(np.max(best_scores)), np.inf)],
            np.unique(best_scores)[::-1],
        ))
        candidate_rates: list[tuple[float, float]] = []
        for candidate in candidates:
            accepted = best_scores >= candidate
            correct_known = accepted & known_mask & (predicted_ids == query_id_array)
            accepted_unknown = accepted & unknown_mask
            candidate_rates.append((
                float(np.count_nonzero(correct_known) / known_count),
                float(np.count_nonzero(accepted_unknown) / unknown_count),
            ))
        eligible = [
            index for index, (_, false_accept_rate) in enumerate(candidate_rates)
            if false_accept_rate <= float(far_target)
        ]
        best_index = max(eligible, key=lambda index: candidate_rates[index][0])
        identity_threshold = float(candidates[best_index])

    if identity_threshold is None:
        open_set_identification: dict[str, float | int | None] = {
            "threshold": None,
            "far_target": float(far_target),
            "true_identification_rate": None,
            "false_accept_rate": None,
            "known_queries": known_count,
            "out_of_gallery_queries": unknown_count,
            "correct_identifications": None,
            "accepted_out_of_gallery_queries": None,
        }
    else:
        accepted = best_scores >= float(identity_threshold)
        correct_known = accepted & known_mask & (predicted_ids == query_id_array)
        accepted_unknown = accepted & unknown_mask
        open_set_identification = {
            "threshold": float(identity_threshold),
            "far_target": float(far_target),
            "true_identification_rate": (
                float(np.count_nonzero(correct_known) / known_count) if known_count else None
            ),
            "false_accept_rate": (
                float(np.count_nonzero(accepted_unknown) / unknown_count) if unknown_count else None
            ),
            "known_queries": known_count,
            "out_of_gallery_queries": unknown_count,
            "correct_identifications": int(np.count_nonzero(correct_known)),
            "accepted_out_of_gallery_queries": int(np.count_nonzero(accepted_unknown)),
        }
    return {
        "verification": verification,
        "retrieval": retrieval,
        "open_set_identification": open_set_identification,
        "gallery_samples": len(gallery_ids),
        "gallery_identities": len(set(gallery_ids)),
        "query_samples": len(query_ids),
    }
