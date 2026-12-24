"""Single-frame Real-ESRGAN x2 inference used by the fixed SR route."""
from __future__ import annotations

from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import torch


class SuperResolver:
    """Upscale BGR frames with the pretrained RealESRGAN_x2plus model.

    The x2plus checkpoint is a single-frame model. Video frames are processed
    in order and independently; this class does not claim temporal consistency.
    """

    SUPPORTED_METHODS = {"realesrgan"}
    MODEL_SCALE = 2

    def __init__(self, method="realesrgan", scale=2, weights=None, device="cuda",
                 tile=400, tile_pad=40, fp16=None):
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported SR method {method!r}; currently supported: realesrgan."
            )
        if (not isinstance(scale, int) or isinstance(scale, bool)
                or scale != self.MODEL_SCALE):
            raise ValueError("RealESRGAN_x2plus requires scale=2.")
        if not isinstance(tile, int) or isinstance(tile, bool) or tile < 0:
            raise ValueError("tile must be a non-negative integer; 0 disables tiling.")
        if not isinstance(tile_pad, int) or isinstance(tile_pad, bool) or tile_pad < 0:
            raise ValueError("tile_pad must be a non-negative integer.")

        self.method = method
        self.scale = scale
        self.tile = tile
        self.tile_pad = tile_pad
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"SR was configured for {self.device}, but this PyTorch environment "
                "cannot access CUDA."
            )
        if self.device.type not in {"cuda", "cpu"}:
            raise ValueError("SR device must be a CUDA or CPU device.")

        if fp16 is None:
            fp16 = self.device.type == "cuda"
        if not isinstance(fp16, bool):
            raise ValueError("fp16 must be a boolean.")
        if fp16 and self.device.type != "cuda":
            raise ValueError("fp16 inference is supported only on CUDA in this baseline.")
        self.fp16 = fp16

        project_root = Path(__file__).resolve().parents[2]
        model_path = Path(weights or "weights/RealESRGAN_x2plus.pth").expanduser()
        if not model_path.is_absolute():
            model_path = project_root / model_path
        self.weights = model_path.resolve()
        if not self.weights.is_file() or self.weights.stat().st_size == 0:
            raise FileNotFoundError(
                f"Real-ESRGAN checkpoint is missing or empty: {self.weights}. "
                "Run scripts/download_sr_weights.py to fetch the official x2plus checkpoint."
            )

        try:
            # CodeFormer's vendored BasicSR imports vqgan_arch from its arch
            # registry; this build uses the private script decorator fallback.
            if not hasattr(torch.jit, "script"):
                from torch.jit._script import script
                torch.jit.script = script
            from codeformer.basicsr.archs.rrdbnet_arch import RRDBNet
            from codeformer.basicsr.utils.realesrgan_utils import RealESRGANer
        except ImportError as exc:
            raise RuntimeError(
                "Real-ESRGAN inference requires the BasicSR modules bundled with "
                "codeformer-pip. Install the project requirements first."
            ) from exc

        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=self.MODEL_SCALE,
        )
        self._upsampler = RealESRGANer(
            scale=self.MODEL_SCALE,
            model_path=str(self.weights),
            model=model,
            tile=self.tile,
            tile_pad=self.tile_pad,
            pre_pad=0,
            half=self.fp16,
            device=self.device,
        )
        self._lock = RLock()

    @staticmethod
    def _validate_frame(frame_bgr):
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError("frame_bgr must be a NumPy BGR image.")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape (height, width, 3).")
        if frame_bgr.dtype != np.uint8:
            raise ValueError("frame_bgr must use uint8 pixel values in [0, 255].")
        if frame_bgr.shape[0] < 2 or frame_bgr.shape[1] < 2:
            raise ValueError("frame_bgr must be at least 2x2 pixels.")

    def enhance_frame(self, frame_bgr):
        """Return one 2x BGR frame and preserve its content without mutation."""
        self._validate_frame(frame_bgr)
        frame = np.ascontiguousarray(frame_bgr)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        with self._lock, torch.inference_mode():
            try:
                self._upsampler.pre_process(rgb)
                if self.tile > 0:
                    self._upsampler.tile_process()
                else:
                    self._upsampler.process()
                output_tensor = self._upsampler.post_process()
                output_rgb = output_tensor[0].detach().float().cpu().clamp(0, 1).numpy()
            except (RuntimeError, UnboundLocalError) as exc:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    f"Real-ESRGAN failed on a {frame.shape[1]}x{frame.shape[0]} frame "
                    f"using tile={self.tile}. Reduce the tile size if CUDA ran out of memory."
                ) from exc

        output_rgb = np.transpose(output_rgb, (1, 2, 0))
        output_bgr = cv2.cvtColor(
            np.rint(output_rgb * 255.0).clip(0, 255).astype(np.uint8),
            cv2.COLOR_RGB2BGR,
        )
        expected_size = (frame.shape[1] * self.scale, frame.shape[0] * self.scale)
        if output_bgr.shape[:2] != (expected_size[1], expected_size[0]):
            raise RuntimeError(
                f"Real-ESRGAN returned {output_bgr.shape[1]}x{output_bgr.shape[0]}; "
                f"expected {expected_size[0]}x{expected_size[1]}."
            )
        return np.ascontiguousarray(output_bgr)

    def enhance_video(self, frames):
        """Upscale an iterable in order, returning one output per input frame."""
        return [self.enhance_frame(frame) for frame in frames]
