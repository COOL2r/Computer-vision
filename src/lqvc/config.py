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
    if "quality" in config:
        raise ConfigError(
            "The quality-classification stage was removed from the main project; "
            "remove the top-level 'quality' section from this config."
        )

    def section(parent, key, path):
        value = parent.get(key)
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path} must be a mapping.")
        return value

    project = section(config, "project", "project")
    device = project.get("device")
    if not isinstance(device, str) or not device.strip():
        raise ConfigError("project.device must be a non-empty string.")
    if device not in {"cpu", "cuda"} and not (
        device.startswith("cuda:") and device[5:].isdigit()
    ):
        raise ConfigError("project.device must be 'cpu', 'cuda', or a CUDA device such as 'cuda:0'.")

    enhance = section(config, "enhance", "enhance")
    sr = section(enhance, "sr", "enhance.sr")
    face = section(enhance, "face", "enhance.face")
    caption = section(config, "caption", "caption")

    for path, stage in (("enhance.sr", sr), ("enhance.face", face), ("caption", caption)):
        if not isinstance(stage.get("enabled"), bool):
            raise ConfigError(f"{path}.enabled must be a boolean.")

    if sr["enabled"]:
        if sr.get("routing", "single") != "single" or "models" in sr:
            raise ConfigError(
                "Only single-model SR is implemented; quality-group SR routing was removed."
            )
        _validate_sr_model(sr, "enhance.sr")

    if face["enabled"]:
        if "gate_by_quality" in face:
            raise ConfigError(
                "enhance.face.gate_by_quality was removed with quality classification; "
                "remove this option."
            )
        if face.get("method") != "codeformer":
            raise ConfigError("enhance.face.method must be 'codeformer'.")
        weight = face.get("weight", 0.7)
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not 0 <= weight <= 1:
            raise ConfigError("enhance.face.weight must be between 0 and 1.")
        detector = face.get("det_model", "retinaface_resnet50")
        if detector not in {"retinaface_resnet50", "retinaface_mobile0.25"}:
            raise ConfigError(
                "enhance.face.det_model must be 'retinaface_resnet50' or 'retinaface_mobile0.25'."
            )
        confidence = face.get("confidence_threshold", 0.65)
        if (not isinstance(confidence, (int, float)) or isinstance(confidence, bool)
                or not 0 <= confidence <= 1):
            raise ConfigError("enhance.face.confidence_threshold must be between 0 and 1.")
        face_size = face.get("face_size", 512)
        if not isinstance(face_size, int) or isinstance(face_size, bool) or face_size != 512:
            raise ConfigError("enhance.face.face_size must be 512 for CodeFormer.")
        min_face_size = face.get("min_face_size", 32)
        if (not isinstance(min_face_size, int) or isinstance(min_face_size, bool)
                or min_face_size < 1):
            raise ConfigError("enhance.face.min_face_size must be a positive integer.")
        model_path = face.get("model_path", "weights/CodeFormer/codeformer.pth")
        if not isinstance(model_path, str) or not model_path.strip():
            raise ConfigError("enhance.face.model_path must be a non-empty path.")
        temporal_smooth = face.get("temporal_smooth", False)
        if not isinstance(temporal_smooth, bool):
            raise ConfigError("enhance.face.temporal_smooth must be a boolean.")
        if temporal_smooth:
            raise ConfigError("enhance.face.temporal_smooth is not implemented yet; set it to false.")

    if caption["enabled"]:
        if caption.get("method") != "qwen2vl":
            raise ConfigError("caption.method must be 'qwen2vl'; other captioners are not implemented.")
        model_name = caption.get("model_name")
        if model_name is not None and (not isinstance(model_name, str) or not model_name.strip()):
            raise ConfigError("caption.model_name must be a non-empty model identifier.")
        tokens = caption.get("max_new_tokens", 64)
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 1:
            raise ConfigError("caption.max_new_tokens must be a positive integer.")
        max_frames = caption.get("max_frames", 16)
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
            raise ConfigError("caption.max_frames must be a positive integer.")

    return dict(config)


def _validate_sr_model(model, path):
    method = model.get("method")
    if method != "realesrgan":
        raise ConfigError(f"{path}.method must be 'realesrgan'; other SR models are not implemented.")
    scale = model.get("scale", 2)
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        raise ConfigError(f"{path}.scale must be a positive integer.")
    if method == "realesrgan" and scale != 2:
        raise ConfigError(f"{path}.scale must be 2 for RealESRGAN_x2plus.")
    tile = model.get("tile", 400)
    if not isinstance(tile, int) or isinstance(tile, bool) or tile < 0:
        raise ConfigError(f"{path}.tile must be a non-negative integer.")
    tile_pad = model.get("tile_pad", 40)
    if not isinstance(tile_pad, int) or isinstance(tile_pad, bool) or tile_pad < 0:
        raise ConfigError(f"{path}.tile_pad must be a non-negative integer.")
    fp16 = model.get("fp16")
    if fp16 is not None and not isinstance(fp16, bool):
        raise ConfigError(f"{path}.fp16 must be a boolean when provided.")
    model_path = model.get("model_path")
    if model_path is not None and (not isinstance(model_path, str) or not model_path.strip()):
        raise ConfigError(f"{path}.model_path must be a non-empty path when provided.")


def load_config(path) -> dict:
    with open(Path(path), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return validate_config(config)
