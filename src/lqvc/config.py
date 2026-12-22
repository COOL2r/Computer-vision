"""YAML config loader."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a pipeline configuration is incomplete or invalid."""


def validate_config(config: dict) -> dict:
    """Validate the pipeline's required structure and common parameter ranges."""
    if not isinstance(config, Mapping):
        raise ConfigError("Configuration root must be a mapping.")

    def section(parent, key, path):
        value = parent.get(key)
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path} must be a mapping.")
        return value

    project = section(config, "project", "project")
    device = project.get("device")
    if not isinstance(device, str) or not device.strip():
        raise ConfigError("project.device must be a non-empty string.")

    quality = section(config, "quality", "quality")
    enhance = section(config, "enhance", "enhance")
    sr = section(enhance, "sr", "enhance.sr")
    face = section(enhance, "face", "enhance.face")
    caption = section(config, "caption", "caption")

    for path, stage in (("quality", quality), ("enhance.sr", sr),
                        ("enhance.face", face), ("caption", caption)):
        if not isinstance(stage.get("enabled"), bool):
            raise ConfigError(f"{path}.enabled must be a boolean.")

    if quality["enabled"]:
        patches = quality.get("num_patches", 5)
        if not isinstance(patches, int) or isinstance(patches, bool) or patches < 1:
            raise ConfigError("quality.num_patches must be a positive integer.")

    if sr["enabled"]:
        routing = sr.get("routing", "single")
        if routing not in {"single", "quality_group"}:
            raise ConfigError("enhance.sr.routing must be 'single' or 'quality_group'.")
        if routing == "single":
            _validate_sr_model(sr, "enhance.sr")
        else:
            if not quality["enabled"]:
                raise ConfigError("Quality-group SR routing requires quality.enabled=true.")
            models = sr.get("models")
            if not isinstance(models, Mapping):
                raise ConfigError("enhance.sr.models must define high, medium, and low models.")
            for label in ("high", "medium", "low"):
                _validate_sr_model(section(models, label, f"enhance.sr.models.{label}"),
                                   f"enhance.sr.models.{label}")

    if face["enabled"]:
        if face.get("method") not in {"codeformer", "gfpgan"}:
            raise ConfigError("enhance.face.method is missing or unsupported.")
        weight = face.get("weight", 0.7)
        if not isinstance(weight, (int, float)) or not 0 <= weight <= 1:
            raise ConfigError("enhance.face.weight must be between 0 and 1.")

    if caption["enabled"]:
        if caption.get("method") not in {"qwen2vl", "videollama2", "s2vt", "clip4caption"}:
            raise ConfigError("caption.method is missing or unsupported.")
        tokens = caption.get("max_new_tokens", 64)
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1:
            raise ConfigError("caption.max_new_tokens must be a positive integer.")
        max_frames = caption.get("max_frames", 16)
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
            raise ConfigError("caption.max_frames must be a positive integer.")

    return dict(config)


def _validate_sr_model(model, path):
    if model.get("method") not in {"realesrgan", "realviformer", "basicvsrpp", "erbn"}:
        raise ConfigError(f"{path}.method is missing or unsupported.")
    scale = model.get("scale", 2)
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        raise ConfigError(f"{path}.scale must be a positive integer.")


def load_config(path) -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return validate_config(config)
