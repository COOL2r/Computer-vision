"""End-to-end orchestration: SR -> face restoration -> video captioning."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from . import io
from .captioner import VideoCaptioner
from .config import validate_config
from .face_enhancer import FaceEnhancer
from .sr_enhancer import SuperResolver


class LQVCPipeline:
    """Stages are built from the config; a stage with enabled=false is skipped."""

    def __init__(self, config: dict):
        self.cfg = validate_config(config)
        self.sr = None
        self.face = None
        self.captioner = None
        self._build_stages()

    def _build_stages(self):
        cfg = self.cfg
        device = cfg["project"]["device"]

        if cfg["enhance"]["sr"]["enabled"]:
            sr = cfg["enhance"]["sr"]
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
                character_focus=bool(cap.get("character_focus", False)),
                focus_options=cap.get("character_focus_options"),
            )

    @staticmethod
    def _build_sr(config, device):
        return SuperResolver(
            method=config["method"],
            scale=config.get("scale", 2),
            weights=config.get("model_path"),
            device=device,
            tile=config.get("tile", 400),
            tile_pad=config.get("tile_pad", 40),
            fp16=config.get("fp16"),
        )

    def run(self, video_path, save_path=None, manifest_path=None) -> dict:
        """Run the pipeline and optionally save a JSON execution manifest."""
        video_path = Path(video_path).expanduser().resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video does not exist: {video_path}")
        save_path = Path(save_path).expanduser().resolve() if save_path is not None else None
        if save_path == video_path:
            raise ValueError("Input and output video paths must be different.")
        run_id = uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            "run_id": run_id,
            "status": "running",
            "started_at": started_at,
            "input": str(video_path.resolve()),
            "output": str(save_path) if save_path else None,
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
        else:
            manifest_path = Path(manifest_path).expanduser().resolve()
        if manifest_path in {video_path, save_path}:
            raise ValueError("Manifest path must differ from input and output paths.")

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
            if self.sr is not None:
                frames = run_stage("super_resolution", lambda: self.sr.enhance_video(frames))
                if len(frames) != decoded_frame_count:
                    raise ValueError("Super-resolution stage changed the number of video frames.")
            if self.face is not None:
                frames = run_stage("face_enhancement", lambda: self.face.enhance_video(
                    frames
                ))
            if save_path is not None:
                output_audio = run_stage(
                    "video_encode",
                    lambda: io.write_video_with_source_audio(
                        frames, fps, video_path, save_path
                    ),
                )
                manifest["audio_status"] = output_audio["audio_status"]
                manifest["source_audio_preserved"] = output_audio["source_audio_preserved"]
            manifest["video_metadata"] = metadata
            manifest["frame_count_out"] = len(frames)
            caption = run_stage(
                "caption",
                lambda: self.captioner.caption(frames, fps) if self.captioner is not None else "",
            )

            manifest["status"] = "succeeded"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            result = {"caption": caption, "run_id": run_id}
            if manifest_path is not None:
                result["manifest_path"] = str(io.write_manifest(manifest, manifest_path))
            return result
        except Exception as exc:
            caption_failed_after_encode = (
                manifest["stages"].get("caption", {}).get("status") == "failed"
                and manifest["stages"].get("video_encode", {}).get("status") == "succeeded"
            )
            manifest["status"] = "partial" if caption_failed_after_encode else "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
            if manifest_path is not None:
                io.write_manifest(manifest, manifest_path)
            raise
