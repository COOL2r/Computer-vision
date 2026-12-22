"""End-to-end orchestration:

    frames -> QualityClassifier -> SuperResolver -> FaceEnhancer -> VideoCaptioner
"""
from __future__ import annotations

from . import io
from .captioner import VideoCaptioner
from .face_enhancer import FaceEnhancer
from .quality_classifier import QualityClassifier
from .sr_enhancer import SuperResolver


class LQVCPipeline:
    """Stages are built from the config; a stage with enabled=false is skipped."""

    def __init__(self, config: dict):
        self.cfg = config
        self.quality = None
        self.sr = None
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
            self.sr = SuperResolver(
                method=sr["method"],
                scale=sr.get("scale", 2),
                weights=sr.get("model_path"),
                device=device,
            )

        if cfg["enhance"]["face"]["enabled"]:
            face = cfg["enhance"]["face"]
            self.face = FaceEnhancer(
                method=face["method"],
                weight=face.get("weight", 0.7),
                det_model=face.get("det_model", "retinaface_resnet50"),
                face_size=face.get("face_size", 512),
                min_face_size=face.get("min_face_size", 32),
                device=device,
                gate_by_quality=face.get("gate_by_quality", True),
                temporal_smooth=face.get("temporal_smooth", False),
                temporal_beta=face.get("temporal_beta", 0.4),
            )

        if cfg["caption"]["enabled"]:
            cap = cfg["caption"]
            self.captioner = VideoCaptioner(
                method=cap["method"],
                model_name=cap.get("model_name"),
                device=device,
                max_new_tokens=cap.get("max_new_tokens", 64),
                language=cap.get("language", "zh"),
            )

    def run(self, video_path, save_path=None) -> dict:
        """Run the full pipeline on one video; return caption + per-frame labels."""
        frames, fps = io.read_frames(video_path)

        labels = None
        if self.quality is not None:
            labels = self.quality.classify_video(frames)

        if self.sr is not None:
            frames = self.sr.enhance_video(frames)

        if self.face is not None:
            frames = self.face.enhance_video(frames, quality_labels=labels)

        caption = self.captioner.caption(frames, fps) if self.captioner is not None else ""

        if save_path is not None:
            io.write_video(frames, fps, save_path)

        return {"caption": caption, "frame_quality": labels}
