"""Stage 4 - video captioning.

Methods (config: caption.method):
    s2vt          paper's baseline (Inception-v4 features + 2-layer LSTM)
    clip4caption  CLIP-enhanced captioner
    qwen2vl       video MLLM (recommended, supports Chinese)
    videollama2   video MLLM alternative
"""
from __future__ import annotations


class VideoCaptioner:
    def __init__(self, method="qwen2vl", model_name=None, device="cuda",
                 max_new_tokens=64, language="zh"):
        self.method = method
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.language = language
        # TODO(P4): load the chosen captioner (S2VT checkpoint or HF model).

    def caption(self, frames, fps) -> str:
        raise NotImplementedError(f"TODO(P4): implement caption for method={self.method}")
