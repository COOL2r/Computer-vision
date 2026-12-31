"""Stage 3 - Qwen2-VL video captioning."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np


class VideoCaptioner:
    def __init__(self, method="qwen2vl", model_name=None, device="cuda",
                 max_new_tokens=64, language="zh", max_frames=16,
                 character_focus=False, focus_options=None):
        if method != "qwen2vl":
            raise ValueError("Only the qwen2vl captioning method is implemented.")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer.")
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
            raise ValueError("max_frames must be a positive integer.")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty string.")
        if not isinstance(character_focus, bool):
            raise ValueError("character_focus must be a boolean.")
        if focus_options is not None and not isinstance(focus_options, dict):
            raise ValueError("focus_options must be a mapping when provided.")
        self.method = method
        self.model_name = model_name or "Qwen/Qwen2-VL-2B-Instruct"
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.language = language
        self.max_frames = max_frames
        self.character_focus = character_focus
        self.focus_options = dict(focus_options or {})
        self.last_focus_info = None
        self._perception = None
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

    def _get_perception(self):
        if self._perception is None:
            from .character_focus import CharacterPerception

            options = self.focus_options
            self._perception = CharacterPerception(
                det_model=options.get("det_model", "retinaface_resnet50"),
                conf_threshold=options.get("conf_threshold", 0.7),
                iou_gate=options.get("iou_gate", 0.30),
                sim_gate=options.get("sim_gate", 0.86),
                max_characters=options.get("max_characters", 4),
                device=self.device,
            )
        return self._perception

    def _baseline_instruction(self, sampled_times, keyframes: bool = False) -> str:
        if keyframes:
            if self.language.lower().startswith("zh"):
                return (
                    f"以下图像是从同一段视频中选出的代表关键帧，按时间顺序排列，时间戳（秒）为 {sampled_times}。"
                    "请概括关键时刻中可见的人物、场景和变化；不要推断关键帧之间未显示的动作，也不要补充无法确认的信息。"
                )
            return (
                "The images are representative keyframes selected from one video in chronological order. "
                f"Their timestamps in seconds are {sampled_times}. Describe the visible people, scenes, "
                f"and changes in concise {self.language}. Do not infer actions between unseen moments."
            )
        if self.language.lower().startswith("zh"):
            return (
                f"以下图像是同一段视频按时间顺序抽取的帧，时间戳（秒）为 {sampled_times}。"
                "请用简洁自然的中文概括主要事件及其先后变化，不要逐张说明，也不要补充画面中无法确认的信息。"
            )
        return (
            "The images are uniformly sampled frames from one video in chronological order. "
            f"Their timestamps in seconds are {sampled_times}. Describe the main events and "
            f"their temporal order in concise {self.language}. Do not list the images separately."
        )

    def _generate(self, bgr_images, instruction: str) -> str:
        import cv2
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        content = []
        for frame in bgr_images:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            content.append({"type": "image", "image": Image.fromarray(rgb)})
        content.append({"type": "text", "text": instruction})
        messages = [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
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

    def _caption_focused(self, sampled, sampled_times, prior_context, keyframes=False) -> str:
        from .character_focus import build_instruction

        options = self.focus_options
        mark_frames = bool(options.get("mark_frames", True))
        append_crops = bool(options.get("append_crops", True))
        started = perf_counter()
        perception = self._get_perception()
        annotated, crops, info = perception.analyze(sampled, language=self.language)
        info["perception_seconds"] = round(perf_counter() - started, 4)
        info["mark_frames"] = mark_frames
        info["append_crops"] = append_crops
        info["prior_context_used"] = bool(prior_context)
        instruction = build_instruction(
            info,
            sampled_times,
            language=self.language,
            prior_context=prior_context,
            mark_frames=mark_frames,
            append_crops=append_crops,
            keyframes=keyframes,
        )
        info["instruction"] = instruction
        images = (annotated if mark_frames else sampled) + (crops if append_crops else [])
        caption = self._generate(images, instruction)
        self.last_focus_info = info
        return caption

    def caption(self, frames, fps, timestamps=None, prior_context=None, keyframes=False) -> str:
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
        if prior_context is not None:
            if not isinstance(prior_context, str):
                raise ValueError("prior_context must be a string when provided.")
            prior_context = prior_context.strip() or None
        self.last_focus_info = None

        indices = self._sample_indices(len(frames))
        sampled = []
        sampled_times = []
        for index in indices:
            frame = frames[index]
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"Frame {index} must be a 3-channel BGR image.")
            if frame.dtype != np.uint8:
                raise ValueError(f"Frame {index} must use uint8 pixel values.")
            sampled.append(frame)
            sampled_times.append(
                round(timestamps[index], 2) if timestamps is not None
                else round(index / fps, 2)
            )

        if self.character_focus:
            return self._caption_focused(sampled, sampled_times, prior_context, keyframes=keyframes)
        return self._generate(sampled, self._baseline_instruction(sampled_times, keyframes=keyframes))
