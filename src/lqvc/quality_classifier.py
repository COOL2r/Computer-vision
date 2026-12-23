"""Three-class frame-quality classification.

The network below implements the VGG-style architecture recorded in the
project's current paper notes. Paper-specific training details remain
configurable until they have been checked against the full paper.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Mapping

import numpy as np
import torch
from torch import nn

QUALITY_CLASSES = ("high", "medium", "low")
INPUT_SIZE = 64
CHECKPOINT_FORMAT_VERSION = 1

DEFAULT_MODEL_CONFIG = {
    "channels": [16, 32, 64, 128],
    "fc_features": 256,
    "dropout": 0.5,
}


def normalize_model_config(config=None) -> dict:
    """Return and validate the architecture settings stored in checkpoints."""
    normalized = dict(DEFAULT_MODEL_CONFIG)
    if config is not None:
        if not isinstance(config, Mapping):
            raise ValueError("model_config must be a mapping.")
        unknown = set(config) - set(DEFAULT_MODEL_CONFIG)
        if unknown:
            raise ValueError(f"Unsupported quality model settings: {sorted(unknown)}")
        normalized.update(config)

    channels = normalized["channels"]
    if (not isinstance(channels, (list, tuple)) or len(channels) != 4
            or any(not isinstance(value, int) or isinstance(value, bool) or value < 1
                   for value in channels)):
        raise ValueError("model_config.channels must contain four positive integers.")
    normalized["channels"] = list(channels)

    fc_features = normalized["fc_features"]
    if not isinstance(fc_features, int) or isinstance(fc_features, bool) or fc_features < 1:
        raise ValueError("model_config.fc_features must be a positive integer.")
    dropout = normalized["dropout"]
    if (not isinstance(dropout, (int, float)) or isinstance(dropout, bool)
            or not 0 <= dropout < 1):
        raise ValueError("model_config.dropout must be in [0, 1).")
    normalized["dropout"] = float(dropout)
    return normalized


class QualityClassifierNet(nn.Module):
    """Four VGG-style convolution stages followed by a three-class head."""

    def __init__(self, input_size: int = INPUT_SIZE, model_config=None):
        super().__init__()
        if (not isinstance(input_size, int) or isinstance(input_size, bool)
                or input_size < 16 or input_size % 16 != 0):
            raise ValueError("input_size must be a positive multiple of 16 and at least 16.")
        config = normalize_model_config(model_config)

        layers = []
        in_channels = 3
        for out_channels in config["channels"]:
            layers.extend((
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)

        spatial_size = input_size // (2 ** len(config["channels"]))
        flattened = config["channels"][-1] * spatial_size * spatial_size
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, config["fc_features"]),
            nn.ReLU(inplace=True),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["fc_features"], config["fc_features"]),
            nn.ReLU(inplace=True),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["fc_features"], len(QUALITY_CLASSES)),
        )
        self.input_size = input_size
        self.model_config = config

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("QualityClassifierNet expects input shaped [batch, 3, H, W].")
        return self.classifier(self.features(images))


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve auto to CUDA when available, or validate an explicit CUDA choice."""
    if isinstance(device, torch.device):
        resolved = device
    elif device == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for quality inference/training, but this PyTorch "
            "environment cannot access CUDA. Use device='cpu' or prepare a CUDA-enabled environment."
        )
    return resolved


def sample_bgr_patches(frame_bgr: np.ndarray, input_size: int, count: int,
                       rng: np.random.Generator) -> list[np.ndarray]:
    """Sample square BGR patches, padding undersized frames at their edges."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must be a three-channel BGR image.")
    if frame_bgr.dtype != np.uint8:
        raise ValueError("frame_bgr must use uint8 pixel values in [0, 255].")
    height, width = frame_bgr.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("frame_bgr cannot be empty.")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer.")

    pad_h = max(0, input_size - height)
    pad_w = max(0, input_size - width)
    if pad_h or pad_w:
        mode = "reflect" if height > 1 and width > 1 else "edge"
        frame_bgr = np.pad(frame_bgr, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)
        height, width = frame_bgr.shape[:2]

    patches = []
    for _ in range(count):
        top = int(rng.integers(0, height - input_size + 1))
        left = int(rng.integers(0, width - input_size + 1))
        patches.append(frame_bgr[top:top + input_size, left:left + input_size].copy())
    return patches


def bgr_patch_to_tensor(patch_bgr: np.ndarray) -> np.ndarray:
    """Convert a uint8 BGR patch to an RGB float32 CHW tensor array in [0, 1]."""
    if (not isinstance(patch_bgr, np.ndarray) or patch_bgr.ndim != 3
            or patch_bgr.shape[2] != 3 or patch_bgr.dtype != np.uint8):
        raise ValueError("patch_bgr must be a three-channel uint8 BGR patch.")
    rgb = patch_bgr[:, :, ::-1].copy()
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0


class QualityClassifier:
    """Load a trained checkpoint and classify BGR frames.

    The public ``classify_frame`` and ``classify_video`` methods retain the
    string-label interface used by ``LQVCPipeline``. Detailed probabilities
    are available through ``predict_frame`` and ``predict_video``.
    """

    def __init__(self, weights=None, device="auto", num_patches=5, input_size=INPUT_SIZE,
                 seed=42, model_config=None):
        if weights is None:
            raise ValueError("A trained quality checkpoint is required; weights cannot be None.")
        checkpoint_path = Path(weights)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Quality checkpoint does not exist: {checkpoint_path}")
        if not isinstance(num_patches, int) or isinstance(num_patches, bool) or num_patches < 1:
            raise ValueError("num_patches must be a positive integer.")
        if (not isinstance(input_size, int) or isinstance(input_size, bool)
                or input_size < 16 or input_size % 16 != 0):
            raise ValueError("input_size must be a positive multiple of 16 and at least 16.")

        self.device = resolve_device(device)
        self.num_patches = num_patches
        self.input_size = input_size
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise RuntimeError(
                "This PyTorch version does not support safe weights_only checkpoint loading. "
                "Upgrade to the project's supported PyTorch version before loading this model."
            ) from exc
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Quality checkpoint must be a mapping with model metadata.")
        if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError("Unsupported quality checkpoint format_version.")
        checkpoint_classes = checkpoint.get("class_names")
        if tuple(checkpoint_classes or ()) != QUALITY_CLASSES:
            raise ValueError(
                f"Checkpoint class order must be {QUALITY_CLASSES}; got {checkpoint_classes}."
            )
        checkpoint_input_size = checkpoint.get("input_size")
        if checkpoint_input_size != input_size:
            raise ValueError(
                f"Checkpoint input_size is {checkpoint_input_size}, but configuration requested {input_size}."
            )
        checkpoint_model_config = normalize_model_config(checkpoint.get("model_config"))
        if model_config is not None and normalize_model_config(model_config) != checkpoint_model_config:
            raise ValueError("Configured quality model architecture does not match the checkpoint.")
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, Mapping):
            raise ValueError("Quality checkpoint is missing a valid state_dict.")

        self.model = QualityClassifierNet(input_size, checkpoint_model_config)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_path = checkpoint_path.resolve()
        self.metadata = {
            "class_names": list(QUALITY_CLASSES),
            **{
                key: checkpoint.get(key)
                for key in ("dataset_id", "epoch", "validation_metrics", "training_config")
            },
        }

    def predict_frame(self, frame_bgr: np.ndarray) -> dict:
        """Return label, class probabilities, patch predictions and elapsed time."""
        started = perf_counter()
        patches = sample_bgr_patches(
            frame_bgr, self.input_size, self.num_patches, self._rng
        )
        batch = np.stack([bgr_patch_to_tensor(patch) for patch in patches])
        images = torch.from_numpy(batch).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(images), dim=1).cpu().numpy()

        patch_indices = probabilities.argmax(axis=1)
        mean_class_index = float(patch_indices.mean())
        # Round half upward, matching the project's documented class-index aggregation.
        class_index = min(len(QUALITY_CLASSES) - 1, int(np.floor(mean_class_index + 0.5)))
        mean_probabilities = probabilities.mean(axis=0)
        return {
            "label": QUALITY_CLASSES[class_index],
            "class_index": class_index,
            "probabilities": {
                name: float(mean_probabilities[index])
                for index, name in enumerate(QUALITY_CLASSES)
            },
            "patch_class_indices": [int(value) for value in patch_indices],
            "num_patches": len(patches),
            "inference_seconds": round(perf_counter() - started, 6),
        }

    def classify_frame(self, frame_bgr: np.ndarray) -> str:
        """Return a single high/medium/low label for a BGR frame."""
        return self.predict_frame(frame_bgr)["label"]

    def predict_video(self, frames) -> list[dict]:
        """Return detailed per-frame predictions for an iterable of BGR frames."""
        return [self.predict_frame(frame) for frame in frames]

    def classify_video(self, frames) -> list[str]:
        """Return labels in the list format expected by the existing pipeline."""
        return [prediction["label"] for prediction in self.predict_video(frames)]
