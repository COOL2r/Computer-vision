"""Manifest loading, training samples and classification metrics."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .quality_classifier import (
    QUALITY_CLASSES,
    bgr_patch_to_tensor,
    sample_bgr_patches,
)


def read_quality_manifest(path) -> list[dict]:
    """Read JSONL records with ``path`` and ``class_label``/``label`` fields."""
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Quality manifest does not exist: {manifest_path}")

    records = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {manifest_path} at line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"Manifest line {line_number} must be a JSON object.")

            image_path = record.get("path")
            if not isinstance(image_path, str) or not image_path.strip():
                raise ValueError(f"Manifest line {line_number} needs a non-empty 'path'.")
            resolved_path = Path(image_path)
            if not resolved_path.is_absolute():
                resolved_path = manifest_path.parent / resolved_path
            if not resolved_path.is_file():
                raise FileNotFoundError(
                    f"Image from manifest line {line_number} does not exist: {resolved_path}"
                )

            label = record.get("class_label", record.get("label"))
            if isinstance(label, str):
                try:
                    label = QUALITY_CLASSES.index(label.lower())
                except ValueError as exc:
                    raise ValueError(
                        f"Unknown quality label {label!r} at manifest line {line_number}."
                    ) from exc
            if (not isinstance(label, int) or isinstance(label, bool)
                    or label < 0 or label >= len(QUALITY_CLASSES)):
                raise ValueError(
                    f"Manifest line {line_number} label must be one of {QUALITY_CLASSES} or 0, 1, 2."
                )

            normalized = dict(record)
            normalized["class_label"] = label
            normalized["_resolved_path"] = resolved_path
            normalized["_line_number"] = line_number
            records.append(normalized)
    if not records:
        raise ValueError(f"Quality manifest is empty: {manifest_path}")
    return records


class QualityPatchDataset(Dataset):
    """Sample one random 64x64 patch per manifest image/frame."""

    def __init__(self, manifest_path, input_size=64, training=False, seed=42,
                 horizontal_flip=True, vertical_flip=False, rotate_90=True):
        if (not isinstance(input_size, int) or isinstance(input_size, bool)
                or input_size < 1):
            raise ValueError("input_size must be a positive integer.")
        self.manifest_path = Path(manifest_path).resolve()
        self.records = read_quality_manifest(self.manifest_path)
        self.input_size = input_size
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        self.horizontal_flip = bool(horizontal_flip)
        self.vertical_flip = bool(vertical_flip)
        self.rotate_90 = bool(rotate_90)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        encoded = np.fromfile(str(record["_resolved_path"]), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(
                f"Could not decode quality sample at manifest line {record['_line_number']}: "
                f"{record['_resolved_path']}"
            )

        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        patch = sample_bgr_patches(image, self.input_size, 1, rng)[0]
        if self.training:
            if self.horizontal_flip and rng.random() < 0.5:
                patch = np.flip(patch, axis=1)
            if self.vertical_flip and rng.random() < 0.5:
                patch = np.flip(patch, axis=0)
            if self.rotate_90:
                patch = np.rot90(patch, k=int(rng.integers(0, 4)))
        tensor = torch.from_numpy(bgr_patch_to_tensor(np.ascontiguousarray(patch)))
        target = torch.tensor(record["class_label"], dtype=torch.long)
        return tensor, target


def classification_metrics(targets, predictions) -> dict:
    """Return accuracy, macro F1, per-class scores and row-normalizable confusion data."""
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if targets.ndim != 1 or predictions.ndim != 1 or len(targets) != len(predictions):
        raise ValueError("targets and predictions must be one-dimensional arrays of equal length.")
    if len(targets) == 0:
        raise ValueError("Cannot calculate metrics for an empty dataset.")
    if (np.any(targets < 0) or np.any(targets >= len(QUALITY_CLASSES))
            or np.any(predictions < 0) or np.any(predictions >= len(QUALITY_CLASSES))):
        raise ValueError("Quality class indices must be 0, 1 or 2.")

    confusion = np.zeros((len(QUALITY_CLASSES), len(QUALITY_CLASSES)), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)
    per_class = {}
    f1_values = []
    for index, name in enumerate(QUALITY_CLASSES):
        true_positive = int(confusion[index, index])
        support = int(confusion[index, :].sum())
        predicted_count = int(confusion[:, index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        f1_values.append(f1)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "sample_count": int(len(targets)),
        "accuracy": float(np.mean(targets == predictions)),
        "macro_f1": float(np.mean(f1_values)),
        "class_order": list(QUALITY_CLASSES),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def evaluate_model(model, loader, device) -> tuple[dict, list[int], list[int]]:
    """Evaluate logits from a DataLoader without updating the model."""
    model.eval()
    all_targets = []
    all_predictions = []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu().tolist()
            all_predictions.extend(int(value) for value in predictions)
            all_targets.extend(int(value) for value in targets.tolist())
    metrics = classification_metrics(all_targets, all_predictions)
    return metrics, all_targets, all_predictions


def grouped_metrics(records, targets, predictions,
                    fields=("scale_condition", "qp")) -> dict:
    """Calculate optional condition-specific metrics from manifest metadata."""
    output = {}
    for field in fields:
        values = sorted({str(record[field]) for record in records if field in record})
        if not values:
            continue
        output[field] = {}
        for value in values:
            indices = [index for index, record in enumerate(records)
                       if field in record and str(record[field]) == value]
            output[field][value] = classification_metrics(
                [targets[index] for index in indices],
                [predictions[index] for index in indices],
            )
    return output
