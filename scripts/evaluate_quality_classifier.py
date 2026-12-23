"""Evaluate a trained quality checkpoint from a JSONL manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.quality_classifier import QualityClassifier  # noqa: E402
from lqvc.quality_data import (  # noqa: E402
    QualityPatchDataset,
    evaluate_model,
    grouped_metrics,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "quality_baseline.yaml"))
    parser.add_argument("--manifest", default=None, help="JSONL manifest; defaults to test_manifest")
    parser.add_argument("--weights", default=None, help="trained checkpoint; defaults to model_path")
    parser.add_argument("--output", default=None, help="JSON report path")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        quality = (yaml.safe_load(handle) or {}).get("quality", {})
    data = quality.get("data", {})
    manifest = Path(args.manifest or data.get("test_manifest", ""))
    if not manifest.is_absolute():
        manifest = ROOT / manifest
    weights = Path(args.weights or quality.get("model_path", ""))
    if not weights.is_absolute():
        weights = ROOT / weights
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive.")

    classifier = QualityClassifier(
        weights=weights,
        device=args.device or quality.get("device", "auto"),
        num_patches=int(quality.get("num_patches", 5)),
        input_size=int(quality.get("input_size", 64)),
        seed=int(quality.get("seed", 42)),
        model_config=quality.get("model"),
    )
    dataset = QualityPatchDataset(
        manifest,
        input_size=classifier.input_size,
        training=False,
        seed=int(quality.get("seed", 42)),
        horizontal_flip=False,
        vertical_flip=False,
        rotate_90=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=classifier.device.type == "cuda",
    )
    metrics, targets, predictions = evaluate_model(
        classifier.model, loader, classifier.device
    )
    report = {
        "manifest": str(manifest.resolve()),
        "checkpoint": str(classifier.checkpoint_path),
        "device": str(classifier.device),
        "metrics": metrics,
        "grouped_metrics": grouped_metrics(dataset.records, targets, predictions),
    }
    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        print(f"Evaluation report: {output}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
