"""Stage 2 - global super-resolution / video enhancement.

Methods (config: enhance.sr.method):
    realesrgan    single-frame baseline, pretrained weights (easiest)
    realviformer  temporal VSR, ECCV 2024 (recommended upgrade)
    basicvsrpp    temporal VSR, CVPR 2022
    erbn          paper's lightweight SR network (1.34M params, Sec. III-B)
"""
from __future__ import annotations


class SuperResolver:
    def __init__(self, method="realesrgan", scale=2, weights=None, device="cuda"):
        self.method = method
        self.scale = scale
        self.weights = weights
        self.device = device
        # TODO(P2): load the chosen backbone (realesrgan / realviformer / erbn).

    def enhance_frame(self, frame_bgr):
        raise NotImplementedError(
            f"TODO(P2): implement enhance_frame for method={self.method}"
        )

    def enhance_video(self, frames):
        # Temporal methods (realviformer / basicvsrpp) should override this to
        # process the sequence jointly instead of frame by frame.
        return [self.enhance_frame(frame) for frame in frames]
