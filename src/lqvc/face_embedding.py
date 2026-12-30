"""Face detection and SFace embedding extraction using local OpenCV Zoo models."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
from threading import RLock

import numpy as np


class FaceEmbeddingExtractor:
    """Extract one aligned SFace embedding for each YuNet detection in a BGR frame.

    Model files are local and are not downloaded at import or construction time.
    Embeddings are intermediate features; callers should avoid persisting them in
    ordinary run manifests.
    """

    def __init__(
        self,
        detector_model_path: str | Path = "weights/identity/face_detection_yunet_2023mar.onnx",
        recognizer_model_path: str | Path = "weights/identity/face_recognition_sface_2021dec.onnx",
        score_threshold: float = 0.8,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        include_landmarks: bool = False,
    ) -> None:
        if (not isinstance(score_threshold, (int, float)) or isinstance(score_threshold, bool)
                or not 0 <= score_threshold <= 1):
            raise ValueError("score_threshold must be between 0 and 1")
        if (not isinstance(nms_threshold, (int, float)) or isinstance(nms_threshold, bool)
                or not 0 <= nms_threshold <= 1):
            raise ValueError("nms_threshold must be between 0 and 1")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        root = Path(__file__).resolve().parents[2]
        self.detector_model_path = self._resolve_model_path(detector_model_path, root)
        self.recognizer_model_path = self._resolve_model_path(recognizer_model_path, root)
        for model_path in (self.detector_model_path, self.recognizer_model_path):
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Face model not found: {model_path}. Run "
                    "python scripts/download_identity_models.py to fetch the pinned models."
                )

        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required for face embedding extraction") from exc
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError(
                "This OpenCV build must expose FaceDetectorYN and FaceRecognizerSF; "
                "the project currently uses opencv-python 4.13.0."
            )

        self._cv2 = cv2
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = top_k
        self.include_landmarks = bool(include_landmarks)
        self._lock = RLock()
        detector_path = self._opencv_compatible_path(self.detector_model_path)
        recognizer_path = self._opencv_compatible_path(self.recognizer_model_path)
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path),
            "",
            (320, 320),
            self.score_threshold,
            self.nms_threshold,
            self.top_k,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")

    @staticmethod
    def _resolve_model_path(path: str | Path, root: Path) -> Path:
        resolved = Path(path).expanduser()
        if not resolved.is_absolute():
            resolved = root / resolved
        return resolved.resolve()

    @staticmethod
    def _opencv_compatible_path(path: Path) -> Path:
        """Mirror models to an ASCII temp path for OpenCV builds with narrow paths."""
        if str(path).isascii():
            return path
        cache_dir = Path(tempfile.gettempdir()) / "lqvc_identity_models"
        if not str(cache_dir).isascii():
            raise RuntimeError(
                "OpenCV cannot load model paths with non-ASCII characters, and the system "
                "temporary directory is also non-ASCII. Set TEMP/TMP to an ASCII path."
            )
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_path = cache_dir / path.name
        if (not cached_path.is_file() or cached_path.stat().st_size != path.stat().st_size
                or cached_path.stat().st_mtime < path.stat().st_mtime):
            temporary_path = cached_path.with_suffix(cached_path.suffix + ".copy")
            shutil.copyfile(path, temporary_path)
            temporary_path.replace(cached_path)
        return cached_path

    @staticmethod
    def _validate_frame(frame_bgr: object) -> np.ndarray:
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError("frame_bgr must be a NumPy BGR image")
        if frame_bgr.dtype != np.uint8:
            raise ValueError("frame_bgr must use uint8 pixel values")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape (height, width, 3)")
        if frame_bgr.shape[0] < 1 or frame_bgr.shape[1] < 1:
            raise ValueError("frame_bgr cannot be empty")
        return np.ascontiguousarray(frame_bgr)

    def extract(self, frame_bgr: np.ndarray) -> list[dict[str, object]]:
        """Return face boxes, detector scores, and normalized embeddings for a frame."""
        frame = self._validate_frame(frame_bgr)
        height, width = frame.shape[:2]
        results: list[dict[str, object]] = []

        with self._lock:
            self._detector.setInputSize((width, height))
            _, detections = self._detector.detect(frame)
            if detections is None or len(detections) == 0:
                return results

            for detection in detections:
                aligned_face = self._recognizer.alignCrop(frame, detection)
                raw_embedding = np.asarray(
                    self._recognizer.feature(aligned_face), dtype=np.float32
                ).reshape(-1)
                if raw_embedding.size == 0 or not np.isfinite(raw_embedding).all():
                    continue
                norm = float(np.linalg.norm(raw_embedding))
                if not np.isfinite(norm) or norm <= 0:
                    continue

                x, y, box_width, box_height = map(float, detection[:4])
                x1 = max(0, min(width, int(np.floor(x))))
                y1 = max(0, min(height, int(np.floor(y))))
                x2 = max(x1, min(width, int(np.ceil(x + box_width))))
                y2 = max(y1, min(height, int(np.ceil(y + box_height))))
                face = {
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "detection_score": float(detection[14]),
                    "embedding": raw_embedding / norm,
                }
                if self.include_landmarks:
                    face["landmarks_5"] = np.asarray(detection[4:14], dtype=np.float32).reshape(5, 2).tolist()
                results.append(face)
        return results
