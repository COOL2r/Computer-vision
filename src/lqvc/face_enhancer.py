"""Stage 3 - image-level face restoration branch, applied per frame.

Inserted between global SR and captioning:

    1. detect     RetinaFace/SCRFD -> bbox + 5 landmarks
    2. align      5-point similarity transform to a 512x512 FFHQ template
    3. restore    CodeFormer (fidelity weight w) or GFPGAN
    4. blend back inverse affine warp + feathered mask

Reference implementations: basicsr.utils.face_util.FaceRestoreHelper (CodeFormer)
and gfpgan.utils.FaceRestoreHelper (GFPGAN). Pretrained inference, no training.
"""
from __future__ import annotations


class FaceEnhancer:
    def __init__(self, method="codeformer", weight=0.7, det_model="retinaface_resnet50",
                 face_size=512, min_face_size=32, device="cuda",
                 gate_by_quality=True, temporal_smooth=False, temporal_beta=0.4):
        self.method = method
        self.weight = weight
        self.det_model = det_model
        self.face_size = face_size
        self.min_face_size = min_face_size
        self.device = device
        self.gate_by_quality = gate_by_quality
        self.temporal_smooth = temporal_smooth
        self.temporal_beta = temporal_beta
        # TODO(P3): build FaceRestoreHelper (detection + 5-point alignment) and
        # load the CodeFormer / GFPGAN network.

    def _should_run(self, quality_label) -> bool:
        if not self.gate_by_quality or quality_label is None:
            return True
        return quality_label in ("low", "medium")

    def enhance_frame(self, frame_bgr):
        """Detect -> align -> restore -> paste restored faces back into the frame."""
        raise NotImplementedError("TODO(P3): implement the 4-step face restoration")

    def enhance_video(self, frames, quality_labels=None):
        out = []
        for i, frame in enumerate(frames):
            label = quality_labels[i] if quality_labels is not None else None
            out.append(self.enhance_frame(frame) if self._should_run(label) else frame)
        return out
