"""End-to-end orchestration:

    frames -> QualityClassifier -> SuperResolver -> FaceEnhancer -> VideoCaptioner
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from . import io
from .captioner import VideoCaptioner
from .config import validate_config
from .face_enhancer import FaceEnhancer
from .quality_classifier import QualityClassifier
from .sr_enhancer import SuperResolver


class LQVCPipeline:
    """Stages are built from the config; a stage with enabled=false is skipped."""

    def __init__(self, config: dict):
        self.cfg = validate_config(config)
        self.quality = None
        self.sr = None
        self.sr_by_quality = None
        self.face = None
        self.captioner = None
        self._build_stages()

    def _build_stages(self):
        cfg = self.cfg
        device = cfg["project"]["device"]

        if cfg["quality"]["enabled"]:
            q = cfg["quality"]
            self.quality = QualityClassifier(
                weights=q.get("model_path"),
                device=device,
                num_patches=q.get("num_patches", 5),
            )

        if cfg["enhance"]["sr"]["enabled"]:
            sr = cfg["enhance"]["sr"]
            if sr.get("routing", "single") == "quality_group":
                self.sr_by_quality = {
                    label: self._build_sr(model_cfg, device)
                    for label, model_cfg in sr["models"].items()
                }
            else:
                self.sr = self._build_sr(sr, device)

        if cfg["enhance"]["face"]["enabled"]:
            face = cfg["enhance"]["face"]
            self.face = FaceEnhancer(
                method=face["method"],
                weight=face.get("weight", 0.7),
                det_model=face.get("det_model", "retinaface_resnet50"),
                confidence_threshold=face.get("confidence_threshold", 0.65),
                model_path=face.get("model_path", "weights/CodeFormer/codeformer.pth"),
                face_size=face.get("face_size", 512),
                min_face_size=face.get("min_face_size", 32),
                device=device,
                gate_by_quality=face.get("gate_by_quality", True),
                temporal_smooth=face.get("temporal_smooth", False),
            )

        if cfg["caption"]["enabled"]:
            cap = cfg["caption"]
            self.captioner = VideoCaptioner(
                method=cap["method"],
                model_name=cap.get("model_name"),
                device=device,
                max_new_tokens=cap.get("max_new_tokens", 64),
                language=cap.get("language", "zh"),
                max_frames=cap.get("max_frames", 16),
            )

    @staticmethod
    def _build_sr(config, device):
        return SuperResolver(
            method=config["method"],
            scale=config.get("scale", 2),
            weights=config.get("model_path"),
            device=device,
        )

    def _enhance_by_quality(self, frames, labels):
        if labels is None or len(labels) != len(frames):
            raise ValueError("Quality-group SR routing requires one quality label per frame.")
        unknown = sorted(set(labels) - set(self.sr_by_quality))
        if unknown:
            raise ValueError(f"No SR model configured for quality labels: {unknown}")
        output = [None] * len(frames)
        for label, resolver in self.sr_by_quality.items():
            indices = [index for index, value in enumerate(labels) if value == label]
            if not indices:
                continue
            enhanced = resolver.enhance_video([frames[index] for index in indices])
            if len(enhanced) != len(indices):
                raise ValueError(f"SR model for '{label}' changed the number of frames.")
            for index, frame in zip(indices, enhanced):
                output[index] = frame
        if any(frame is None for frame in output):
            raise RuntimeError("Quality-group SR routing left one or more frames unprocessed.")
        return output

    def run(self, video_path, save_path=None, manifest_path=None) -> dict:
        """Run the pipeline and optionally save a JSON execution manifest."""
        video_path = Path(video_path)
        run_id = uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            "run_id": run_id,
            "status": "running",
            "started_at": started_at,
            "input": str(video_path.resolve()),
            "output": str(Path(save_path).resolve()) if save_path else None,
            "config": self.cfg,
            "stages": {},
        }
        if manifest_path is None:
            if save_path is not None:
                manifest_path = Path(save_path).with_suffix(
                    Path(save_path).suffix + ".manifest.json"
                )
            else:
                manifest_path = Path("outputs") / "run-manifests" / f"{run_id}.json"

        def run_stage(name, action):
            stage_start = perf_counter()
            try:
                result = action()
            except Exception as exc:
                manifest["stages"][name] = {
                    "status": "failed",
                    "duration_seconds": round(perf_counter() - stage_start, 4),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                raise
            manifest["stages"][name] = {
                "status": "succeeded",
                "duration_seconds": round(perf_counter() - stage_start, 4),
            }
            return result

        try:
            metadata = run_stage("video_probe", lambda: io.probe_video(video_path))
            frames, fps = run_stage("video_decode", lambda: io.read_frames(video_path))
            decoded_frame_count = len(frames)
            labels = None
            if self.quality is not None:
                labels = run_stage("quality", lambda: self.quality.classify_video(frames))
                if len(labels) != len(frames):
                    raise ValueError("Quality classifier returned a different number of labels than frames.")
            if self.sr is not None or self.sr_by_quality is not None:
                if self.sr_by_quality is not None:
                    frames = run_stage("super_resolution", lambda: self._enhance_by_quality(frames, labels))
                else:
                    frames = run_stage("super_resolution", lambda: self.sr.enhance_video(frames))
                if len(frames) != decoded_frame_count:
                    raise ValueError("Super-resolution stage changed the number of video frames.")
            if self.face is not None:
                if labels is not None and len(labels) != len(frames):
                    raise ValueError("Face enhancement requires one quality label per frame.")
                frames = run_stage("face_enhancement", lambda: self.face.enhance_video(
                    frames, quality_labels=labels
                ))
            caption = run_stage(
                "caption",
                lambda: self.captioner.caption(frames, fps) if self.captioner is not None else "",
            )
            if save_path is not None:
                run_stage("video_encode", lambda: io.write_video(frames, fps, save_path))

            manifest["status"] = "succeeded"
            manifest["video_metadata"] = metadata
            manifest["frame_count_out"] = len(frames)
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            result = {"caption": caption, "frame_quality": labels, "run_id": run_id}
            if manifest_path is not None:
                result["manifest_path"] = str(io.write_manifest(manifest, manifest_path))
            return result
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            if manifest_path is not None:
                io.write_manifest(manifest, manifest_path)
            raise
