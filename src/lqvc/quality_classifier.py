"""Stage 1 - per-frame quality classification (high / medium / low).

Reference: Le & Lee, "Quality Enhancement Based Video Captioning in Video
Communication Systems", IEEE Access 2024, Sec. III-A.

Network (VGG-style, input 64x64x3 RGB patch):
    2Conv3-16 -> AvgPool2 -> 2Conv3-32 -> AvgPool2 -> 2Conv3-64 -> AvgPool2
    -> 2Conv3-128 -> AvgPool2 -> Flatten -> 2FC-256 (dropout) -> FC-3 (softmax)

Test time: sample N=5 random patches per frame, average class indices
(high=0, medium=1, low=2) and round to get the frame label.
"""
from __future__ import annotations

QUALITY_CLASSES = ("high", "medium", "low")


class QualityClassifier:
    def __init__(self, weights=None, device="cuda", num_patches=5):
        self.weights = weights
        self.device = device
        self.num_patches = num_patches
        # TODO(P2): define the VGG-style CNN, load `weights`
        # (trained via scripts/train_quality_classifier.py) and move to `device`.

    def classify_frame(self, frame_bgr) -> str:
        """Return one of QUALITY_CLASSES for a single BGR frame."""
        raise NotImplementedError("TODO(P2): patch sampling -> CNN -> mean class index")

    def classify_video(self, frames):
        """Return a list of per-frame labels."""
        return [self.classify_frame(frame) for frame in frames]
