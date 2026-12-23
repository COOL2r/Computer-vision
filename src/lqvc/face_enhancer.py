"""Per-frame CodeFormer face restoration for BGR images and video frames."""
from __future__ import annotations

from pathlib import Path
from threading import RLock

import numpy as np


_HELPER_INIT_LOCK = RLock()


class FaceEnhancer:
    """Detect, align, restore, and paste faces with CodeFormer.

    CodeFormer fidelity ``weight`` is in [0, 1]. RetinaFace performs detection
    and five-point alignment; the face restoration helper composites results
    back with a parsing mask. The model and helper are loaded once per instance.
    """

    SUPPORTED_METHODS = {"codeformer"}
    SUPPORTED_DETECTORS = {"retinaface_resnet50", "retinaface_mobile0.25"}

    def __init__(
        self,
        method="codeformer",
        weight=0.7,
        det_model="retinaface_resnet50",
        confidence_threshold=0.65,
        model_path="weights/CodeFormer/codeformer.pth",
        face_size=512,
        min_face_size=32,
        device="cuda",
        gate_by_quality=True,
        temporal_smooth=False,
    ):
        if method not in self.SUPPORTED_METHODS:
            raise ValueError("Only the CodeFormer face restorer is implemented.")
        if det_model not in self.SUPPORTED_DETECTORS:
            raise ValueError(
                f"Unsupported CodeFormer detector '{det_model}'. "
                f"Choose one of {sorted(self.SUPPORTED_DETECTORS)}."
            )
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not 0 <= weight <= 1:
            raise ValueError("CodeFormer fidelity weight must be between 0 and 1.")
        if (not isinstance(confidence_threshold, (int, float))
                or isinstance(confidence_threshold, bool)
                or not 0 <= confidence_threshold <= 1):
            raise ValueError("Face detection confidence_threshold must be between 0 and 1.")
        if not isinstance(face_size, int) or isinstance(face_size, bool) or face_size != 512:
            raise ValueError("CodeFormer requires face_size=512.")
        if not isinstance(min_face_size, int) or isinstance(min_face_size, bool) or min_face_size < 1:
            raise ValueError("min_face_size must be a positive integer.")
        if temporal_smooth:
            raise ValueError("Temporal face smoothing is not implemented; set temporal_smooth=false.")

        self.method = method
        self.weight = float(weight)
        self.det_model = det_model
        self.confidence_threshold = float(confidence_threshold)
        self.model_path = Path(model_path).expanduser()
        self.face_size = face_size
        self.min_face_size = min_face_size
        self.device_name = str(device)
        self.gate_by_quality = bool(gate_by_quality)
        self._lock = RLock()

        if not self.model_path.is_absolute() and not self.model_path.exists():
            repo_relative_path = Path(__file__).resolve().parents[2] / self.model_path
            if repo_relative_path.exists():
                self.model_path = repo_relative_path
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"CodeFormer checkpoint not found: {self.model_path}. Download "
                "codeformer.pth from the official CodeFormer v0.1.0 release and "
                "place it at this path."
            )

        try:
            import cv2
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "CodeFormer dependencies are missing. Install codeformer-pip "
                "and the packages listed in requirements.txt."
            ) from exc

        # The installed PyTorch build omits torch.jit.script from the public
        # torch.jit namespace while retaining its implementation. The vendored
        # CodeFormer VQGAN module uses it as a decorator during import.
        if not hasattr(torch.jit, "script"):
            from torch.jit._script import script
            torch.jit.script = script

        try:
            from codeformer.basicsr.archs.codeformer_arch import CodeFormer
            from codeformer.basicsr.utils import img2tensor, tensor2img
            from codeformer.facelib.utils import misc as facelib_misc
            from codeformer.facelib.utils.face_restoration_helper import FaceRestoreHelper
            from torchvision.transforms.functional import normalize
        except ImportError as exc:
            raise RuntimeError(
                "CodeFormer modules are missing. Install codeformer-pip and its dependencies."
            ) from exc

        self._cv2 = cv2
        self._torch = torch
        self._img2tensor = img2tensor
        self._tensor2img = tensor2img
        self._normalize = normalize

        self.device = torch.device(self.device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"Configured face device '{self.device}' is unavailable. "
                "Use device='cpu' or install a CUDA-enabled PyTorch build."
            )

        self._model = CodeFormer(
            dim_embd=512,
            codebook_size=1024,
            n_head=8,
            n_layers=9,
            connect_list=["32", "64", "128", "256"],
        )
        checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("params_ema"), dict):
            raise ValueError(
                f"Invalid CodeFormer checkpoint; expected a 'params_ema' state dict: {self.model_path}"
            )
        self._model.load_state_dict(checkpoint["params_ema"], strict=True)
        self._model.eval().to(self.device)

        # Keep FaceLib downloads inside the repository instead of site-packages.
        project_root = Path(__file__).resolve().parents[2]
        facelib_misc.ROOT_DIR = str(project_root)

        # These official legacy .pth detector/parser files require
        # weights_only=False; scope that compatibility override to trusted
        # FaceLib initialization only.
        with _HELPER_INIT_LOCK:
            original_torch_load = torch.load

            def load_trusted_facelib_checkpoint(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original_torch_load(*args, **kwargs)

            torch.load = load_trusted_facelib_checkpoint
            try:
                self._face_helper = FaceRestoreHelper(
                    upscale_factor=1,
                    face_size=self.face_size,
                    crop_ratio=(1, 1),
                    det_model=self.det_model,
                    use_parse=True,
                    device=self.device,
                )
            finally:
                torch.load = original_torch_load

    def _should_run(self, quality_label) -> bool:
        if not self.gate_by_quality or quality_label is None:
            return True
        if not isinstance(quality_label, str):
            raise ValueError("quality labels must be strings: high, medium, or low.")
        label = quality_label.casefold()
        if label not in {"high", "medium", "low"}:
            raise ValueError(f"Unsupported quality label: {quality_label!r}")
        return label in {"low", "medium"}

    @staticmethod
    def _validate_frame(frame_bgr):
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError("frame_bgr must be a NumPy BGR image.")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr must have shape (height, width, 3).")
        if frame_bgr.dtype != np.uint8:
            raise ValueError("frame_bgr must use uint8 pixel values in [0, 255].")
        if frame_bgr.shape[0] < 1 or frame_bgr.shape[1] < 1:
            raise ValueError("frame_bgr cannot be empty.")

    def _detect_and_align(self, frame_bgr, original_shape):
        helper = self._face_helper
        helper.clean_all()
        helper.read_image(frame_bgr)

        input_h, input_w = helper.input_img.shape[:2]
        original_h, original_w = original_shape
        scale_x = input_w / original_w
        scale_y = input_h / original_h
        with self._torch.inference_mode():
            detections = helper.face_detector.detect_faces(
                helper.input_img, self.confidence_threshold
            )
        if detections is None or len(detections) == 0:
            return 0

        valid_boxes = []
        valid_landmarks = []
        for detection in detections:
            detection = np.asarray(detection)
            if detection.size < 15 or not np.isfinite(detection[:15]).all():
                continue
            x1, y1, x2, y2 = detection[:4]
            box_width = (x2 - x1) / scale_x
            box_height = (y2 - y1) / scale_y
            if min(box_width, box_height) < self.min_face_size:
                continue
            valid_boxes.append(detection[:5].copy())
            valid_landmarks.append(detection[5:15].reshape(5, 2).copy())

        helper.det_faces = valid_boxes
        helper.all_landmarks_5 = valid_landmarks
        if not valid_landmarks:
            return 0
        helper.align_warp_face()
        return len(helper.cropped_faces)

    def enhance_frame(self, frame_bgr):
        """Restore every qualifying face and return an image of the input size."""
        self._validate_frame(frame_bgr)
        frame = np.ascontiguousarray(frame_bgr)
        original_shape = frame.shape[:2]
        with self._lock:
            face_count = self._detect_and_align(frame, original_shape)
            if face_count == 0:
                return frame.copy()

            helper = self._face_helper
            with self._torch.inference_mode():
                for cropped_face in helper.cropped_faces:
                    face_tensor = self._img2tensor(
                        cropped_face.astype(np.float32) / 255.0,
                        bgr2rgb=True,
                        float32=True,
                    )
                    self._normalize(face_tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
                    face_tensor = face_tensor.unsqueeze(0).to(self.device)
                    restored = self._model(face_tensor, w=self.weight, adain=True)[0]
                    restored_face = self._tensor2img(
                        restored, rgb2bgr=True, min_max=(-1, 1)
                    ).astype(np.uint8)
                    helper.add_restored_face(restored_face)

            helper.get_inverse_affine()
            restored_frame = helper.paste_faces_to_input_image()
            if restored_frame is None:
                raise RuntimeError("CodeFormer compositing returned no frame.")
            if restored_frame.shape[:2] != original_shape:
                restored_frame = self._cv2.resize(
                    restored_frame,
                    (frame.shape[1], frame.shape[0]),
                    interpolation=self._cv2.INTER_AREA,
                )
            if restored_frame.shape != frame.shape:
                raise RuntimeError("CodeFormer compositing returned an invalid frame shape.")
            return np.ascontiguousarray(restored_frame, dtype=np.uint8)

    def enhance_video(self, frames, quality_labels=None):
        """Apply CodeFormer to a frame iterable, preserving frame count."""
        frame_list = list(frames)
        labels = None if quality_labels is None else list(quality_labels)
        if labels is not None and len(labels) != len(frame_list):
            raise ValueError("quality_labels must contain exactly one label per frame.")

        output = []
        for index, frame in enumerate(frame_list):
            label = labels[index] if labels is not None else None
            if self._should_run(label):
                output.append(self.enhance_frame(frame))
            else:
                self._validate_frame(frame)
                output.append(frame.copy())
        return output
