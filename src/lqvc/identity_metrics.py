"""Dependency-light verification and open-set gallery retrieval metrics."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def verification_metrics(
    scores: object,
    same_identity: object,
    far_target: float = 0.01,
    threshold: float | None = None,
) -> dict[str, float | int]:
    """Compute ROC AUC, EER, and the best TAR attainable under a FAR target.

    Scores must increase with identity similarity. Labels are 1/True for a
    genuine pair and 0/False for an impostor pair. The returned threshold is
    the inclusive score cutoff selected for ``tar_at_far``. If ``threshold`` is
    supplied, rates are reported at that fixed cutoff instead of selecting one.
    """
    try:
        score_array = np.asarray(scores, dtype=np.float64)
        label_array = np.asarray(same_identity, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("scores and labels must be numeric arrays") from exc
    if score_array.ndim != 1 or label_array.ndim != 1 or score_array.size != label_array.size:
        raise ValueError("scores and labels must be one-dimensional arrays of equal length")
    if score_array.size == 0 or not np.isfinite(score_array).all():
        raise ValueError("scores must be non-empty and finite")
    if not np.isfinite(label_array).all() or not np.isin(label_array, [0.0, 1.0]).all():
        raise ValueError("same_identity labels must contain only 0/1 values")
    positives = label_array == 1.0
    negatives = ~positives
    positive_count = int(np.count_nonzero(positives))
    negative_count = int(np.count_nonzero(negatives))
    if positive_count == 0 or negative_count == 0:
        raise ValueError("verification metrics require both genuine and impostor pairs")
    if (not isinstance(far_target, (int, float, np.integer, np.floating))
            or isinstance(far_target, (bool, np.bool_))
            or not np.isfinite(float(far_target)) or not 0 <= float(far_target) <= 1):
        raise ValueError("far_target must be from 0 through 1")
    if threshold is not None and (
        not isinstance(threshold, (int, float, np.integer, np.floating))
        or isinstance(threshold, (bool, np.bool_))
        or not np.isfinite(float(threshold))
    ):
        raise ValueError("threshold must be a finite number when supplied")

    thresholds = np.concatenate((
        [np.nextafter(float(np.max(score_array)), np.inf)],
        np.unique(score_array)[::-1],
    ))
    false_accept_rates = np.empty(thresholds.size, dtype=np.float64)
    true_accept_rates = np.empty(thresholds.size, dtype=np.float64)
    for index, candidate_threshold in enumerate(thresholds):
        accepted = score_array >= candidate_threshold
        false_accept_rates[index] = np.count_nonzero(accepted & negatives) / negative_count
        true_accept_rates[index] = np.count_nonzero(accepted & positives) / positive_count

    auc = float(np.sum(
        np.diff(false_accept_rates)
        * (true_accept_rates[:-1] + true_accept_rates[1:])
        * 0.5
    ))
    false_reject_rates = 1.0 - true_accept_rates
    difference = false_accept_rates - false_reject_rates
    crossing = np.flatnonzero(difference >= 0)
    if crossing.size == 0:
        eer = float((false_accept_rates[-1] + false_reject_rates[-1]) * 0.5)
    else:
        right = int(crossing[0])
        if right == 0 or difference[right] == 0:
            eer = float((false_accept_rates[right] + false_reject_rates[right]) * 0.5)
        else:
            left = right - 1
            fraction = -difference[left] / (difference[right] - difference[left])
            far_at_crossing = false_accept_rates[left] + fraction * (
                false_accept_rates[right] - false_accept_rates[left]
            )
            frr_at_crossing = false_reject_rates[left] + fraction * (
                false_reject_rates[right] - false_reject_rates[left]
            )
            eer = float((far_at_crossing + frr_at_crossing) * 0.5)

    if threshold is None:
        eligible = np.flatnonzero(false_accept_rates <= float(far_target))
        best = int(eligible[np.argmax(true_accept_rates[eligible])])
        selected_threshold = float(thresholds[best])
        tar = float(true_accept_rates[best])
        actual_far = float(false_accept_rates[best])
    else:
        selected_threshold = float(threshold)
        accepted = score_array >= selected_threshold
        tar = float(np.count_nonzero(accepted & positives) / positive_count)
        actual_far = float(np.count_nonzero(accepted & negatives) / negative_count)
    return {
        "auc": auc,
        "eer": eer,
        "far_target": float(far_target),
        "tar_at_far": tar,
        "actual_far": actual_far,
        "threshold": selected_threshold,
        "genuine_pairs": positive_count,
        "impostor_pairs": negative_count,
    }


def retrieval_metrics(
    similarity_matrix: object,
    gallery_identity_ids: Sequence[str],
    query_identity_ids: Sequence[str],
    top_k: Sequence[int] = (1, 5),
) -> dict[str, float | int]:
    """Compute Rank-k and sample-level mAP for known gallery identities.

    Each query is ranked against gallery samples. Queries whose identity has no
    gallery sample are counted as out-of-gallery and excluded from closed-set
    Rank-k/mAP; callers should evaluate those with an open-set protocol.
    """
    try:
        scores = np.asarray(similarity_matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("similarity_matrix must be a numeric 2D array") from exc
    gallery_ids = tuple(gallery_identity_ids)
    query_ids = tuple(query_identity_ids)
    if scores.ndim != 2 or scores.shape != (len(query_ids), len(gallery_ids)):
        raise ValueError("similarity_matrix shape must match query and gallery ID counts")
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("similarity_matrix must be non-empty and finite")
    if any(not isinstance(value, str) or not value.strip() for value in (*gallery_ids, *query_ids)):
        raise ValueError("gallery and query identity IDs must be non-empty strings")
    if not top_k or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in top_k):
        raise ValueError("top_k must contain positive integers")

    gallery_identity_set = set(gallery_ids)
    known_rows = [index for index, identity_id in enumerate(query_ids)
                  if identity_id in gallery_identity_set]
    out_of_gallery_count = len(query_ids) - len(known_rows)
    if not known_rows:
        raise ValueError("retrieval metrics require at least one query identity in the gallery")

    rank_hits = {k: 0 for k in top_k}
    average_precisions: list[float] = []
    for row_index in known_rows:
        identity_id = query_ids[row_index]
        order = np.argsort(-scores[row_index], kind="stable")
        ranked_ids = np.asarray(gallery_ids, dtype=object)[order]
        relevant = ranked_ids == identity_id
        relevant_count = int(np.count_nonzero(relevant))
        if relevant_count == 0:
            continue
        for k in rank_hits:
            rank_hits[k] += int(np.any(ranked_ids[:min(k, len(ranked_ids))] == identity_id))
        precisions = np.cumsum(relevant) / (np.arange(len(relevant)) + 1)
        average_precisions.append(float(np.sum(precisions[relevant]) / relevant_count))

    if not average_precisions:
        raise ValueError("no known query has a matching gallery identity")
    known_count = len(average_precisions)
    results: dict[str, float | int] = {
        f"rank_{k}": hits / known_count for k, hits in rank_hits.items()
    }
    results.update({
        "map": float(np.mean(average_precisions)),
        "known_queries": known_count,
        "out_of_gallery_queries": out_of_gallery_count,
    })
    return results


def maximum_weight_assignment(weights: object) -> list[tuple[int, int]]:
    """Return row/column pairs maximizing total weight for a rectangular matrix."""
    try:
        original = np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("assignment weights must be a numeric 2D matrix") from exc
    if original.ndim != 2 or not np.isfinite(original).all():
        raise ValueError("assignment weights must be a finite 2D matrix")
    if original.size == 0:
        return []
    transposed = original.shape[0] > original.shape[1]
    matrix = original.T if transposed else original
    row_count, column_count = matrix.shape
    max_weight = float(np.max(matrix))
    costs = max_weight - matrix
    u = [0.0] * (row_count + 1)
    v = [0.0] * (column_count + 1)
    p = [0] * (column_count + 1)
    way = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        p[0] = row
        column0 = 0
        minimum = [float("inf")] * (column_count + 1)
        used = [False] * (column_count + 1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta = float("inf")
            column1 = 0
            for column in range(1, column_count + 1):
                if used[column]:
                    continue
                current = float(costs[row0 - 1, column - 1]) - u[row0] - v[column]
                if current < minimum[column]:
                    minimum[column] = current
                    way[column] = column0
                if minimum[column] < delta:
                    delta = minimum[column]
                    column1 = column
            for column in range(column_count + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break

    assignment: list[tuple[int, int]] = []
    for column in range(1, column_count + 1):
        if p[column] == 0:
            continue
        row_index, column_index = p[column] - 1, column - 1
        assignment.append((column_index, row_index) if transposed else (row_index, column_index))
    return assignment


def _maximum_assignment_sum(weights: np.ndarray) -> int:
    assignment = maximum_weight_assignment(weights)
    return int(sum(weights[row, column] for row, column in assignment))


def tracking_metrics(
    frame_matches: Sequence[tuple[int, str, str]],
    total_ground_truth_detections: int,
    total_predicted_detections: int,
) -> dict[str, float | int]:
    """Compute IDF1 and ID switches from per-frame spatially matched track pairs.

    Each tuple is ``(frame_index, ground_truth_track_id, predicted_track_id)``
    after detection-level spatial matching. Unmatched detections are represented
    by the two total detection counts, not by tuples. ID switches are counted
    when a ground-truth track changes predicted ID between its matched
    observations; unmatched gaps do not reset its previous matched ID.
    """
    for name, count in (
        ("total_ground_truth_detections", total_ground_truth_detections),
        ("total_predicted_detections", total_predicted_detections),
    ):
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if total_ground_truth_detections < len(frame_matches):
        raise ValueError("total_ground_truth_detections cannot be less than matched pair count")
    if total_predicted_detections < len(frame_matches):
        raise ValueError("total_predicted_detections cannot be less than matched pair count")

    normalized_matches: list[tuple[int, str, str]] = []
    seen_ground_truth: set[tuple[int, str]] = set()
    seen_prediction: set[tuple[int, str]] = set()
    for index, item in enumerate(frame_matches):
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError(f"frame_matches item {index} must be (frame_index, gt_id, pred_id)")
        frame_index, ground_truth_id, predicted_id = item
        if not isinstance(frame_index, int) or isinstance(frame_index, bool) or frame_index < 0:
            raise ValueError(f"frame_matches item {index} frame_index must be non-negative")
        if (not isinstance(ground_truth_id, str) or not ground_truth_id.strip()
                or not isinstance(predicted_id, str) or not predicted_id.strip()):
            raise ValueError(f"frame_matches item {index} track IDs must be non-empty strings")
        gt_key = (frame_index, ground_truth_id)
        pred_key = (frame_index, predicted_id)
        if gt_key in seen_ground_truth or pred_key in seen_prediction:
            raise ValueError("frame_matches must be one-to-one within each frame")
        seen_ground_truth.add(gt_key)
        seen_prediction.add(pred_key)
        normalized_matches.append((frame_index, ground_truth_id, predicted_id))

    gt_ids = tuple(sorted({item[1] for item in normalized_matches}))
    pred_ids = tuple(sorted({item[2] for item in normalized_matches}))
    gt_index = {identity_id: index for index, identity_id in enumerate(gt_ids)}
    pred_index = {identity_id: index for index, identity_id in enumerate(pred_ids)}
    counts = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
    previous_match: dict[str, str] = {}
    id_switches = 0
    for frame_index, ground_truth_id, predicted_id in sorted(normalized_matches):
        counts[gt_index[ground_truth_id], pred_index[predicted_id]] += 1
        previous_id = previous_match.get(ground_truth_id)
        if previous_id is not None and previous_id != predicted_id:
            id_switches += 1
        previous_match[ground_truth_id] = predicted_id

    id_true_positives = _maximum_assignment_sum(counts)
    id_false_negatives = total_ground_truth_detections - id_true_positives
    id_false_positives = total_predicted_detections - id_true_positives
    denominator = 2 * id_true_positives + id_false_negatives + id_false_positives
    idf1 = 1.0 if denominator == 0 else 2 * id_true_positives / denominator
    return {
        "idf1": float(idf1),
        "id_true_positives": id_true_positives,
        "id_false_positives": id_false_positives,
        "id_false_negatives": id_false_negatives,
        "id_switches": id_switches,
        "matched_detections": len(normalized_matches),
        "ground_truth_tracks": len(gt_ids),
        "predicted_tracks": len(pred_ids),
    }
