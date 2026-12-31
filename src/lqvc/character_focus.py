"""FocusedAD-style character perception and prompt building for video captioning.

Training-free adaptation of the Character Perception Module (CPM) and Dynamic
Prior Module (DPM) from FocusedAD (Ye et al., arXiv:2504.12157): RetinaFace
detects faces on sampled frames, a lightweight appearance descriptor links them
across adjacent frames into character tracks, the best-query crop of each
character is selected, and a dynamic instruction template (optionally with a
previous-clip caption as text prior) feeds the captioner.
"""
from __future__ import annotations

from pathlib import Path
from threading import RLock

import numpy as np

_LABEL_LETTERS = "ABCD"
_COLOR_BGR = [(80, 220, 80), (255, 150, 60), (60, 150, 255), (210, 90, 255)]
_FONT_PATHS = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
)
_FONT_CACHE: dict[int, object | None] = {}


def default_labels(language: str, count: int) -> list[str]:
    letters = _LABEL_LETTERS[:count]
    if str(language).lower().startswith("zh"):
        return [f"人物{letter}" for letter in letters]
    return [f"Person {letter}" for letter in letters]


def _load_font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    try:
        from PIL import ImageFont
    except ImportError:
        ImageFont = None
    if ImageFont is not None:
        for path in _FONT_PATHS:
            if Path(path).is_file():
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except OSError:
                    continue
    _FONT_CACHE[size] = font
    return font


def _iou(a, b) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _crop_box(frame, box, margin: float = 1.35):
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = max(x2 - x1, y2 - y1) * margin / 2.0
    height, width = frame.shape[:2]
    left = int(max(0, cx - half))
    top = int(max(0, cy - half))
    right = int(min(width, cx + half))
    bottom = int(min(height, cy + half))
    return frame[top:bottom, left:right]


def _descriptor(crop_bgr) -> np.ndarray:
    import cv2

    img = cv2.resize(crop_bgr, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (hist.sum() + 1e-6)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0
    grid = lab.reshape(4, 12, 4, 12, 3).mean(axis=(1, 3)).flatten()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = np.sqrt(gx * gx + gy * gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180
    hog = np.histogram(angle, bins=9, range=(0, 180), weights=magnitude)[0]
    hog = hog / (hog.sum() + 1e-6)
    feat = np.concatenate([hist * 2.0, (grid - grid.mean()) * 3.0, hog * 1.5])
    return (feat / (np.linalg.norm(feat) + 1e-8)).astype(np.float32)


def _sharpness(crop_bgr) -> float:
    import cv2

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _draw_labels(image_bgr, items, font_size: int):
    """Draw text labels (with colored background) using PIL; items: (text, (x, y), color_bgr, place_inside)."""
    import cv2
    from PIL import Image, ImageDraw

    if not items:
        return image_bgr
    font = _load_font(font_size)
    if font is None:
        for text, (x, y), color, _inside in items:
            cv2.putText(image_bgr, text, (int(x), int(max(12, y - 4))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        return image_bgr
    height, width = image_bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for text, (x, y), color, place_inside in items:
        box = draw.textbbox((0, 0), text, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        tx = int(min(max(2, x), max(2, width - tw - 8)))
        ty = int(y) if place_inside else int(y - th - 8)
        if ty < 0:
            ty = int(y) + 4
        rgb = (color[2], color[1], color[0])
        draw.rectangle([tx - 3, ty - 3, tx + tw + 5, ty + th + 6], fill=rgb)
        draw.text((tx - box[0], ty - box[1]), text, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def annotate_frame(frame_bgr, detections):
    """Draw labeled boxes for the given per-frame detections [{box, label, label_index}]."""
    import cv2

    if not detections:
        return frame_bgr
    out = frame_bgr.copy()
    height, width = out.shape[:2]
    font_size = max(16, int(min(height, width) * 0.035))
    items = []
    for det in detections:
        x1, y1, x2, y2 = [int(round(float(v))) for v in det["box"]]
        color = _COLOR_BGR[det["label_index"] % len(_COLOR_BGR)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        items.append((det["label"], (x1, y1), color, False))
    return _draw_labels(out, items, font_size)


def annotate_crop(crop_bgr, label: str, label_index: int):
    out = crop_bgr.copy()
    height = out.shape[0]
    font_size = max(16, int(height * 0.14))
    items = [(label, (4, 4), _COLOR_BGR[label_index % len(_COLOR_BGR)], True)]
    return _draw_labels(out, items, font_size)


def _track(per_frame_faces, iou_gate: float, sim_gate: float):
    """Link faces of adjacent frames into tracks by IoU or appearance similarity."""
    clusters: list[dict] = []
    for frame_index, faces in enumerate(per_frame_faces):
        active = [c for c in clusters if c["last_frame"] == frame_index - 1]
        pairs = []
        for face_index, face in enumerate(faces):
            for active_index, cluster in enumerate(active):
                overlap = _iou(face["box"], cluster["last_box"])
                similarity = float(np.dot(face["desc"], cluster["last_desc"]))
                if overlap >= iou_gate or similarity >= sim_gate:
                    pairs.append((overlap + 0.5 * similarity, face_index, active_index))
        pairs.sort(reverse=True)
        matched_faces: set[int] = set()
        matched_active: set[int] = set()
        for _score, face_index, active_index in pairs:
            if face_index in matched_faces or active_index in matched_active:
                continue
            cluster = active[active_index]
            face = faces[face_index]
            cluster["members"].append({**face, "frame_index": frame_index, "face_index": face_index})
            cluster["last_box"] = face["box"]
            cluster["last_desc"] = face["desc"]
            cluster["last_frame"] = frame_index
            matched_faces.add(face_index)
            matched_active.add(active_index)
        for face_index, face in enumerate(faces):
            if face_index in matched_faces:
                continue
            clusters.append({
                "members": [{**face, "frame_index": frame_index, "face_index": face_index}],
                "last_box": face["box"],
                "last_desc": face["desc"],
                "last_frame": frame_index,
            })
    for cluster in clusters:
        cluster["mean_area"] = float(np.mean([m["area"] for m in cluster["members"]]))
    return clusters


def _best_query_quality(member) -> float:
    return float(member["area"]) * float(member["score"]) * float(np.sqrt(max(member["sharpness"], 1.0)))


def build_instruction(info, timestamps, language="zh", prior_context=None,
                      mark_frames=True, append_crops=True, keyframes=False) -> str:
    """Dynamic instruction template (FocusedAD Eq. 7 analogue): base / single / multi."""
    zh = str(language).lower().startswith("zh")
    labels = [c["label"] for c in info["characters"]]
    count = len(labels)
    info["prompt_mode"] = "base" if count == 0 else ("single" if count == 1 else "multi")
    times = timestamps
    prior = (prior_context or "").strip()
    zh_intro = (
        f"以下图像是同一段视频中选出的代表关键帧，按时间顺序排列，时间戳（秒）为 {times}。"
        if keyframes else
        f"以下图像是同一段视频按时间顺序抽取的帧，时间戳（秒）为 {times}。"
    )
    en_intro = (
        "The images are representative keyframes selected from one video in chronological order. "
        if keyframes else
        "The images are uniformly sampled frames from one video in chronological order. "
    )
    if zh:
        request = (
            "请概括关键时刻中可见的人物、场景和变化；不要推断关键帧之间未显示的动作，也不要补充无法确认的信息。"
            if keyframes else
            "请用简洁自然的中文概括主要事件及其先后变化，不要逐张说明，也不要补充画面中无法确认的信息。"
        )
        base = f"{zh_intro}{request}"
        if count == 0:
            return f"前文描述（同一视频上一片段）：{prior}\n{base}" if prior else base
        parts = [zh_intro]
        if keyframes:
            parts.append("这些关键帧不连续；只描述画面可见内容，不推断帧间动作。")
        if mark_frames:
            parts.append(f"视频帧中用彩色框标出了检测到的主要人物，框旁的标签为 {'、'.join(labels)}。")
        if append_crops:
            parts.append(
                f"视频帧之后附有 {count} 张人物参考头像，依次为 {'、'.join(labels)}，"
                "仅用于辨认人物身份，不要在描述中提及或描述这些头像。"
            )
        if count == 1:
            parts.append(
                f"请以{labels[0]}为中心，用 2 到 3 句简洁自然的中文描述此人的外貌特征、正在做的动作以及场景变化，"
                "不要逐张说明，也不要提及标注或头像本身，不要补充画面中无法确认的信息。"
            )
        else:
            parts.append(
                f"请区分{'、'.join(labels)}这几个人物，用 2 到 3 句简洁自然的中文描述他们各自的外貌特征、动作与互动，"
                "不要逐张说明，也不要提及标注或头像本身，不要补充画面中无法确认的信息。"
            )
        text = "".join(parts)
        if prior:
            text = (
                f"前文描述（同一视频上一片段）：{prior}\n"
                "请结合前文描述保持情节连贯，但不要重复前文已说过的内容。\n"
                f"{text}"
            )
        return text
    request = (
        f"Describe the visible people, scenes, and changes in concise {language}. "
        "Do not list the images separately or infer actions between unseen moments."
        if keyframes else
        f"Describe the main events and their temporal order in concise {language}. Do not list the images separately."
    )
    base = f"{en_intro}Their timestamps in seconds are {times}. {request}"
    if count == 0:
        return f"Previous description of the same video: {prior}\n{base}" if prior else base
    parts = [f"{en_intro}Their timestamps in seconds are {times}."]
    if keyframes:
        parts.append("These keyframes are not continuous; describe only visible content and do not infer actions between them.")
    if mark_frames:
        parts.append(f"Main characters are marked with colored boxes labeled {', '.join(labels)}.")
    if append_crops:
        parts.append(
            f"After the frames come {count} reference portraits ({', '.join(labels)}); "
            "use them only to identify the characters and do not describe the portraits themselves."
        )
    if count == 1:
        parts.append(f"Center the description on {labels[0]}: appearance, action and scene changes, in 2-3 concise {language} sentences. "
                     "Do not list the images separately, do not mention the boxes or portraits, and do not add details not visible in the images.")
    else:
        parts.append(f"Distinguish {', '.join(labels)} and describe each one's appearance, action and interaction "
                     f"in 2-3 concise {language} sentences. Do not list the images separately, do not mention the boxes or portraits, "
                     "and do not add details not visible in the images.")
    text = " ".join(parts)
    if prior:
        text = (f"Previous description of the same video: {prior}\n"
                "Keep the story coherent with the previous description but do not repeat what it already said.\n"
                f"{text}")
    return text


class CharacterPerception:
    """RetinaFace detection + cross-frame character tracking + best-query crops."""

    def __init__(self, det_model="retinaface_resnet50", conf_threshold=0.7,
                 iou_gate=0.30, sim_gate=0.86, max_characters=4, device="cuda"):
        self.det_model = det_model
        self.conf_threshold = float(conf_threshold)
        self.iou_gate = float(iou_gate)
        self.sim_gate = float(sim_gate)
        self.max_characters = int(max_characters)
        self.device = str(device)
        self._helper = None
        self._torch = None
        self._lock = RLock()

    def _ensure_helper(self):
        if self._helper is not None:
            return
        import torch

        # Same torch.jit.script compatibility shim as face_enhancer.py.
        if not hasattr(torch.jit, "script"):
            from torch.jit._script import script
            torch.jit.script = script
        from codeformer.facelib.utils.face_restoration_helper import FaceRestoreHelper
        from codeformer.facelib.utils import misc as facelib_misc

        facelib_misc.ROOT_DIR = str(Path(__file__).resolve().parents[2])
        self._torch = torch
        self._helper = FaceRestoreHelper(
            upscale_factor=1,
            face_size=512,
            crop_ratio=(1, 1),
            det_model=self.det_model,
            use_parse=False,
            device=torch.device(self.device),
        )

    def _detect(self, frame_bgr):
        helper = self._helper
        torch = self._torch
        height, width = frame_bgr.shape[:2]
        helper.clean_all()
        helper.read_image(frame_bgr)
        with torch.inference_mode():
            detections = helper.face_detector.detect_faces(helper.input_img, self.conf_threshold)
        if detections is None:
            return []
        results = []
        for det in np.asarray(detections):
            if det.size < 5 or not np.isfinite(det[:5]).all():
                continue
            x1, y1, x2, y2 = [float(v) for v in det[:4]]
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(width), x2), min(float(height), y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            results.append({
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "score": round(float(det[4]), 4),
            })
        return results

    def analyze(self, frames, language="zh"):
        """Return (annotated_frames, best_query_crops, info) for BGR frames."""
        with self._lock:
            self._ensure_helper()
            per_frame_faces = []
            for frame in frames:
                faces = []
                for det in self._detect(frame):
                    crop = _crop_box(frame, det["box"])
                    if crop.size == 0 or min(crop.shape[:2]) < 4:
                        continue
                    faces.append({
                        **det,
                        "area": float((det["box"][2] - det["box"][0]) * (det["box"][3] - det["box"][1])),
                        "desc": _descriptor(crop),
                        "sharpness": _sharpness(crop),
                    })
                per_frame_faces.append(faces)
            clusters = _track(per_frame_faces, self.iou_gate, self.sim_gate)
            clusters.sort(key=lambda c: (-len(c["members"]), -c["mean_area"]))
            labelled = clusters[: self.max_characters]
            labels = default_labels(language, len(labelled))
            crops = []
            characters = []
            for index, cluster in enumerate(labelled):
                best = max(cluster["members"], key=_best_query_quality)
                frame_index = best["frame_index"]
                best_box = best["box"]
                crop = _crop_box(frames[frame_index], best_box)
                crops.append(annotate_crop(crop, labels[index], index))
                characters.append({
                    "label": labels[index],
                    "appearances": len(cluster["members"]),
                    "frame_indices": [m["frame_index"] for m in cluster["members"]],
                    "mean_area": round(cluster["mean_area"], 1),
                    "best_frame": frame_index,
                    "best_box": best_box,
                    "best_score": best["score"],
                })
            annotated = []
            for frame_index, frame in enumerate(frames):
                detections = []
                for index, cluster in enumerate(labelled):
                    for member in cluster["members"]:
                        if member["frame_index"] == frame_index:
                            detections.append({
                                "box": member["box"],
                                "label": labels[index],
                                "label_index": index,
                            })
                annotated.append(annotate_frame(frame, detections))
            info = {
                "detector": self.det_model,
                "confidence_threshold": self.conf_threshold,
                "iou_gate": self.iou_gate,
                "sim_gate": self.sim_gate,
                "frames_sampled": len(frames),
                "frames_with_faces": sum(1 for faces in per_frame_faces if faces),
                "faces_per_frame": [len(faces) for faces in per_frame_faces],
                "num_characters": len(clusters),
                "num_labeled_characters": len(characters),
                "characters": characters,
            }
            return annotated, crops, info
