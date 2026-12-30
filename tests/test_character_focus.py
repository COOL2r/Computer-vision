"""Unit checks for the FocusedAD-style character focus helpers (CPU only)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.character_focus import _crop_box, _iou, _track, build_instruction, default_labels  # noqa: E402


def face(box, desc, score=0.99, area=None):
    return {
        "box": [float(v) for v in box],
        "score": score,
        "area": float(area if area is not None else (box[2] - box[0]) * (box[3] - box[1])),
        "desc": np.asarray(desc, dtype=np.float32),
        "sharpness": 100.0,
    }


class CharacterFocusTests(unittest.TestCase):
    def test_default_labels(self):
        self.assertEqual(default_labels("zh", 2), ["人物A", "人物B"])
        self.assertEqual(default_labels("en", 1), ["Person A"])

    def test_iou(self):
        self.assertAlmostEqual(_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_crop_box_is_clipped(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        crop = _crop_box(frame, [-20, 70, 40, 130], margin=1.0)
        self.assertEqual(crop.shape[:2], (30, 40))

    def test_track_links_by_iou_and_similarity(self):
        a, b, c = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
        per_frame = [
            [face([10, 10, 60, 60], a), face([100, 100, 150, 150], b)],
            [face([12, 12, 62, 62], a), face([300, 300, 360, 360], c)],
        ]
        clusters = _track(per_frame, iou_gate=0.3, sim_gate=0.86)
        self.assertEqual(len(clusters), 3)
        self.assertEqual([len(cl["members"]) for cl in clusters], [2, 1, 1])
        first = clusters[0]["members"]
        self.assertEqual([(m["frame_index"], m["face_index"]) for m in first], [(0, 0), (1, 0)])

    def test_build_instruction_modes(self):
        times = [0.0, 0.38, 0.79, 1.21]
        base_info = {"characters": []}
        base = build_instruction(base_info, times)
        self.assertEqual(base_info["prompt_mode"], "base")
        self.assertIn("请用简洁自然的中文概括主要事件及其先后变化", base)

        single_info = {"characters": [{"label": "人物A"}]}
        single = build_instruction(single_info, times)
        self.assertEqual(single_info["prompt_mode"], "single")
        self.assertIn("人物A", single)
        self.assertIn("彩色框", single)
        self.assertIn("参考头像", single)

        multi_info = {"characters": [{"label": "人物A"}, {"label": "人物B"}]}
        multi = build_instruction(multi_info, times, mark_frames=False, append_crops=False)
        self.assertEqual(multi_info["prompt_mode"], "multi")
        self.assertIn("人物A、人物B", multi)
        self.assertNotIn("彩色框", multi)
        self.assertNotIn("参考头像", multi)

        prior_info = {"characters": [{"label": "人物A"}]}
        with_prior = build_instruction(prior_info, times, prior_context="上一段描述。")
        self.assertTrue(with_prior.startswith("前文描述（同一视频上一片段）：上一段描述。"))

        en_info = {"characters": [{"label": "Person A"}]}
        en_text = build_instruction(en_info, times, language="en")
        self.assertIn("Person A", en_text)
        self.assertIn("chronological order", en_text)


if __name__ == "__main__":
    unittest.main()
