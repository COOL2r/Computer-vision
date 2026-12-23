"""Train the three-class quality classifier from JSONL image manifests."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.quality_classifier import (  # noqa: E402
    CHECKPOINT_FORMAT_VERSION,
    QUALITY_CLASSES,
    QualityClassifierNet,
    normalize_model_config,
    resolve_device,
)
from lqvc.quality_data import (  # noqa: E402
    QualityPatchDataset,
    evaluate_model,
)


def _load_config(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    quality = config.get("quality")
    if not isinstance(quality, dict):
        raise ValueError("Configuration must contain a 'quality' mapping.")
    if tuple(quality.get("classes", ())) != QUALITY_CLASSES:
        raise ValueError(f"quality.classes must be {list(QUALITY_CLASSES)} in this order.")
    return quality


def _save_checkpoint(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(payload, path):
    path = Path(path)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                            suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "quality_baseline.yaml"))
    parser.add_argument("--train-manifest", default=None)
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--output-dir", default=str(ROOT / "weights" / "quality_classifier"))
    parser.add_argument("--device", default=None, help="auto, cpu, or an available CUDA device")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    args = parser.parse_args()

    quality = _load_config(args.config)
    training = dict(quality.get("training") or {})
    data = dict(quality.get("data") or {})
    train_manifest = Path(args.train_manifest or data.get("train_manifest", ""))
    val_manifest = Path(args.val_manifest or data.get("val_manifest", ""))
    if not str(train_manifest) or not str(val_manifest):
        raise ValueError("Provide both training and validation manifests in config or arguments.")
    if not train_manifest.is_absolute():
        train_manifest = ROOT / train_manifest
    if not val_manifest.is_absolute():
        val_manifest = ROOT / val_manifest

    seed = int(quality.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    epochs = args.epochs if args.epochs is not None else int(training.get("epochs", 150))
    batch_size = args.batch_size if args.batch_size is not None else int(training.get("batch_size", 32))
    learning_rate = (args.learning_rate if args.learning_rate is not None
                     else float(training.get("learning_rate", 1e-4)))
    weight_decay = float(training.get("weight_decay", 0.0))
    num_workers = int(training.get("num_workers", 0))
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or weight_decay < 0 or num_workers < 0:
        raise ValueError("epochs/batch_size must be positive; learning_rate positive; other values non-negative.")

    input_size = int(quality.get("input_size", 64))
    model_config = normalize_model_config(quality.get("model"))
    device = resolve_device(args.device or quality.get("device", "auto"))
    augmentation = {
        "horizontal_flip": bool(training.get("horizontal_flip", True)),
        "vertical_flip": bool(training.get("vertical_flip", False)),
        "rotate_90": bool(training.get("rotate_90", True)),
    }
    train_dataset = QualityPatchDataset(
        train_manifest, input_size=input_size, training=True, seed=seed, **augmentation
    )
    val_dataset = QualityPatchDataset(
        val_manifest, input_size=input_size, training=False, seed=seed,
        horizontal_flip=False, vertical_flip=False, rotate_90=False,
    )
    if train_manifest.resolve() == val_manifest.resolve():
        raise ValueError("Training and validation manifests must be separate files.")
    for dataset, accepted_splits, dataset_name in (
        (train_dataset, {"train", "training"}, "training"),
        (val_dataset, {"val", "validation", "valid"}, "validation"),
    ):
        missing_ids = [record["_line_number"] for record in dataset.records
                       if not record.get("source_video_id")]
        missing_splits = [record["_line_number"] for record in dataset.records
                          if not record.get("split")]
        wrong_splits = [record["_line_number"] for record in dataset.records
                        if record.get("split")
                        and str(record["split"]).lower() not in accepted_splits]
        if missing_ids:
            raise ValueError(
                f"Every {dataset_name} manifest record needs source_video_id; "
                f"missing at lines {missing_ids[:5]}."
            )
        if missing_splits or wrong_splits:
            raise ValueError(
                f"{dataset_name} manifest split values must be one of "
                f"{sorted(accepted_splits)}; missing at {missing_splits[:5]}, "
                f"unexpected at {wrong_splits[:5]}."
            )
    train_video_ids = {
        str(record["source_video_id"])
        for record in train_dataset.records
    }
    val_video_ids = {
        str(record["source_video_id"])
        for record in val_dataset.records
    }
    leaked_video_ids = sorted(train_video_ids & val_video_ids)
    if leaked_video_ids:
        sample = leaked_video_ids[:5]
        raise ValueError(
            "Source-video leakage detected between train and validation manifests "
            f"({len(leaked_video_ids)} ids; examples: {sample})."
        )

    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=device.type == "cuda", generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = QualityClassifierNet(input_size=input_size, model_config=model_config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    training_config = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "num_workers": num_workers,
        "augmentation": augmentation,
        "device": str(device),
    }
    history = []
    best_key = (-1.0, -1.0)

    for epoch in range(epochs):
        train_dataset.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            count = int(targets.shape[0])
            loss_sum += float(loss.detach().item()) * count
            sample_count += count

        val_metrics, _, _ = evaluate_model(model, val_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(sample_count, 1),
            "validation": val_metrics,
        }
        history.append(record)
        payload = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "state_dict": model.state_dict(),
            "class_names": list(QUALITY_CLASSES),
            "input_size": input_size,
            "model_config": model_config,
            "epoch": epoch + 1,
            "validation_metrics": val_metrics,
            "training_config": training_config,
            "dataset_id": f"{train_manifest.name}|{val_manifest.name}",
            "source_manifests": {
                "train": str(train_manifest.resolve()),
                "validation": str(val_manifest.resolve()),
            },
        }
        _save_checkpoint(payload, output_dir / "last.pth")
        current_key = (val_metrics["accuracy"], val_metrics["macro_f1"])
        if current_key > best_key:
            best_key = current_key
            _save_checkpoint(payload, output_dir / "best.pth")
        _atomic_write_json(history, output_dir / "history.json")
        print(json.dumps(record, ensure_ascii=False))

    print(f"Best checkpoint: {output_dir / 'best.pth'}")
    print(f"Training history: {output_dir / 'history.json'}")


if __name__ == "__main__":
    main()
