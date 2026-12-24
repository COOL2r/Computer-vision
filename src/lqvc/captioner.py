"""Stage 3 - Qwen2-VL video captioning."""
from __future__ import annotations

import math

import numpy as np


class VideoCaptioner:
    def __init__(self, method="qwen2vl", model_name=None, device="cuda",
                 max_new_tokens=64, language="zh", max_frames=16):
        if method != "qwen2vl":
            raise ValueError("Only the qwen2vl captioning method is implemented.")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer.")
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
            raise ValueError("max_frames must be a positive integer.")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty string.")
        self.method = method
        self.model_name = model_name or "Qwen/Qwen2-VL-2B-Instruct"
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.language = language
        self.max_frames = max_frames
        self.model = None
        self.processor = None
        if self.method == "qwen2vl":
            self._load_qwen2vl()
        else:
            raise ValueError(
                f"Caption method '{self.method}' is not implemented; currently supported: qwen2vl."
            )

    def _load_qwen2vl(self):
        try:
            import torch
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Qwen2-VL captioning requires torch and transformers. "
                "Install the dependencies from requirements.txt."
            ) from exc

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype="auto",
        ).to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.model_name)

    def _sample_indices(self, frame_count):
        if frame_count <= self.max_frames:
            return list(range(frame_count))
        return np.linspace(0, frame_count - 1, self.max_frames, dtype=int).tolist()

    def caption(self, frames, fps, timestamps=None) -> str:
        if len(frames) == 0:
            raise ValueError("Cannot caption a video with no frames.")
        if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        if timestamps is not None:
            timestamps = list(timestamps)
            if len(timestamps) != len(frames):
                raise ValueError("timestamps must contain one value per frame.")
            if any(
                not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or value < 0
                for value in timestamps
            ):
                raise ValueError("timestamps must contain finite, non-negative numbers.")

        import cv2
        import torch
        from PIL import Image

        indices = self._sample_indices(len(frames))
        content = []
        sampled_times = []
        for index in indices:
            frame = frames[index]
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Frame {index} must be a 3-channel BGR image.")
            if frame.dtype != np.uint8:
                raise ValueError(f"Frame {index} must use uint8 pixel values.")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            content.append({"type": "image", "image": Image.fromarray(rgb)})
            sampled_times.append(
                round(timestamps[index], 2) if timestamps is not None
                else round(index / fps, 2)
            )

        if self.language.lower().startswith("zh"):
            instruction = (
                f"以下图像是同一段视频按时间顺序抽取的帧，时间戳（秒）为 {sampled_times}。"
                "请用简洁自然的中文概括主要事件及其先后变化，不要逐张说明，也不要补充画面中无法确认的信息。"
            )
        else:
            instruction = (
                f"The images are uniformly sampled frames from one video in chronological order. "
                f"Their timestamps in seconds are {sampled_times}. Describe the main events and "
                f"their temporal order in concise {self.language}. Do not list the images separately."
            )
        content.append({
            "type": "text",
            "text": instruction,
        })
        messages = [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        from qwen_vl_utils import process_vision_info

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[prompt], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generated = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        return self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
