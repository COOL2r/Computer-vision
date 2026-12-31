"""Select and restore representative face frames for a video preview gallery."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.config import load_config  # noqa: E402
from lqvc.face_embedding import FaceEmbeddingExtractor  # noqa: E402
from lqvc.face_enhancer import FaceEnhancer  # noqa: E402
from lqvc.identity_tracker import EmbeddingTrackLinker  # noqa: E402
from lqvc.sr_enhancer import SuperResolver  # noqa: E402


def _pose_proxy(landmarks: object) -> float | None:
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        return None
    eye_distance = float(np.linalg.norm(points[0] - points[1]))
    if eye_distance < 1:
        return None
    eye_midpoint = (points[0] + points[1]) / 2
    return float(abs(points[2, 0] - eye_midpoint[0]) / eye_distance)


def _pose_hint(value: float | None) -> str:
    if value is None:
        return "角度未知"
    if value < 0.08:
        return "较正面（关键点估计）"
    if value >= 0.16:
        return "侧转较多（关键点估计）"
    return "有一定侧转（关键点估计）"


def _candidate(frame_bgr: np.ndarray, detection: dict, frame_index: int, fps: float) -> dict | None:
    x1, y1, x2, y2 = [int(value) for value in detection["bbox_xyxy"]]
    crop = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    area = max(1, (x2 - x1) * (y2 - y1))
    size_score = min(1.0, math.sqrt(area) / 160.0)
    sharpness_score = min(1.0, math.sqrt(max(0.0, sharpness)) / 20.0)
    detection_score = float(detection["detection_score"])
    quality_proxy = detection_score * (0.2 + 0.4 * size_score + 0.4 * sharpness_score)
    pose_proxy = _pose_proxy(detection.get("landmarks_5"))
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        return None
    return {
        "frame_index": frame_index,
        "timestamp_sec": round(frame_index / fps, 3),
        "bbox_xyxy": [x1, y1, x2, y2],
        "detection_score": detection_score,
        "face_area": area,
        "sharpness_reference": round(sharpness, 2),
        "quality_proxy": quality_proxy,
        "pose_proxy": pose_proxy,
        "pose_hint": _pose_hint(pose_proxy),
        "jpeg": encoded.tobytes(),
    }


def _remember(pool: list[tuple[float, dict]], rank: float, item: dict, limit: int = 8) -> None:
    if any(existing["frame_index"] == item["frame_index"] for _, existing in pool):
        return
    pool.append((rank, item))
    pool.sort(key=lambda entry: entry[0], reverse=True)
    del pool[limit:]


def _select(candidates_by_track: dict[str, dict[str, list[tuple[float, dict]]]], maximum: int) -> list[dict]:
    track_ids = sorted(candidates_by_track)
    selected: list[dict] = []
    for slot in ("clear", "alternate"):
        for track_id in track_ids:
            if len(selected) >= maximum:
                return selected
            track_candidates = candidates_by_track[track_id]
            pool = track_candidates[slot]
            chosen = next(
                (item for _, item in pool
                 if not any(entry["track_id"] == track_id and entry["frame_index"] == item["frame_index"]
                            for entry in selected)),
                None,
            )
            if chosen is None and slot == "alternate":
                chosen = next(
                    (item for _, item in track_candidates["clear"]
                     if not any(entry["track_id"] == track_id and entry["frame_index"] == item["frame_index"]
                                for entry in selected)),
                    None,
                )
            if chosen is None:
                continue
            selected.append({
                **{key: value for key, value in chosen.items() if key != "jpeg"},
                "track_id": track_id,
                "selected_for": "清晰代表帧" if slot == "clear" else "角度/画质变化",
                "jpeg": chosen["jpeg"],
            })
    return selected


def _write_image(path: Path, image: np.ndarray, quality: int = 92) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not encode keyframe image: {path.name}")
    path.write_bytes(encoded.tobytes())


def process(args: argparse.Namespace) -> dict:
    source_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {source_path}")
    if args.start_frame < 0 or args.end_frame < args.start_frame:
        raise ValueError("start-frame must be non-negative and end-frame must be >= start-frame")
    if not 1 <= args.sample_every_frames <= 240:
        raise ValueError("sample-every-frames must be from 1 through 240")
    if not 1 <= args.max_keyframes <= 12:
        raise ValueError("max-keyframes must be from 1 through 12")
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing manifest: {manifest_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Input video metadata has invalid FPS or frame dimensions")
    end_frame = min(args.end_frame, max(0, frame_count - 1)) if frame_count > 0 else args.end_frame
    if args.start_frame > end_frame:
        capture.release()
        raise ValueError("The requested clip contains no readable frames")
    if args.start_frame:
        capture.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    extractor = FaceEmbeddingExtractor(
        score_threshold=args.detection_score_threshold,
        include_landmarks=True,
    )
    linker = EmbeddingTrackLinker(
        embedding_threshold=args.embedding_threshold,
        iou_threshold=args.iou_threshold,
        max_gap_frames=args.max_gap_frames,
    )
    total_samples = (end_frame - args.start_frame) // args.sample_every_frames + 1
    progress_interval = max(1, math.ceil(total_samples / 50))
    candidates_by_track: dict[str, dict[str, list[tuple[float, dict]]]] = {}
    faces_by_frame: dict[int, list[dict]] = {}
    samples_read = 0
    frame_index = args.start_frame
    started = perf_counter()
    print("[phase] 正在扫描人物并挑选代表帧", flush=True)
    try:
        while frame_index <= end_frame:
            ok, frame = capture.read()
            if not ok:
                break
            if (frame_index - args.start_frame) % args.sample_every_frames == 0:
                detections = extractor.extract(frame)
                tracked = linker.update(frame_index, detections)
                frame_faces = []
                for detection, tracked_face in zip(detections, tracked):
                    track_id = str(tracked_face["track_id"])
                    bbox = [int(round(float(value))) for value in detection["bbox_xyxy"]]
                    frame_faces.append({"track_id": track_id, "bbox_xyxy": bbox})
                    item = _candidate(frame, detection, frame_index, fps)
                    if item is None:
                        continue
                    pool = candidates_by_track.setdefault(track_id, {"clear": [], "alternate": []})
                    pose = min(1.0, (item["pose_proxy"] or 0.0) / 0.35)
                    clear_rank = item["quality_proxy"] * (1.0 - 0.5 * pose)
                    alternate_rank = 0.65 * pose + 0.35 * item["quality_proxy"]
                    _remember(pool["clear"], clear_rank, item)
                    _remember(pool["alternate"], alternate_rank, item)
                if frame_faces:
                    faces_by_frame[frame_index] = frame_faces
                samples_read += 1
                if samples_read % progress_interval == 0 or samples_read >= total_samples:
                    print(
                        f"progress {samples_read}/{total_samples + args.max_keyframes}",
                        flush=True,
                    )
            frame_index += 1
    finally:
        capture.release()

    selected = _select(candidates_by_track, args.max_keyframes)
    keyframes = []
    restoration = {"super_resolution": False, "face_enhancement": False}
    total_work = max(1, samples_read + len(selected))
    print(f"progress {max(1, samples_read)}/{total_work}", flush=True)
    if selected:
        config = load_config(args.config)
        device = args.device or config["project"]["device"]
        sr_cfg = config["enhance"]["sr"]
        face_cfg = config["enhance"]["face"]
        restoration = {
            "super_resolution": bool(sr_cfg.get("enabled", False)),
            "face_enhancement": bool(face_cfg.get("enabled", False)),
        }
        resolver = None
        face = None
        if restoration["super_resolution"]:
            resolver = SuperResolver(
                method=sr_cfg["method"],
                scale=sr_cfg.get("scale", 2),
                weights=sr_cfg.get("model_path"),
                device=device,
                tile=sr_cfg.get("tile", 400),
                tile_pad=sr_cfg.get("tile_pad", 40),
                fp16=sr_cfg.get("fp16"),
            )
        if restoration["face_enhancement"]:
            face = FaceEnhancer(
                method=face_cfg["method"],
                weight=face_cfg.get("weight", 0.7),
                det_model=face_cfg.get("det_model", "retinaface_resnet50"),
                confidence_threshold=face_cfg.get("confidence_threshold", 0.65),
                model_path=face_cfg.get("model_path", "weights/CodeFormer/codeformer.pth"),
                face_size=face_cfg.get("face_size", 512),
                min_face_size=face_cfg.get("min_face_size", 32),
                device=device,
                temporal_smooth=False,
            )
        print(
            "[phase] 正在增强入选关键帧" if resolver is not None or face is not None
            else "[phase] 正在保存入选关键帧预览",
            flush=True,
        )
        for index, item in enumerate(selected, start=1):
            frame = cv2.imdecode(np.frombuffer(item.pop("jpeg"), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"Could not decode selected frame {item['frame_index']}")
            restored = resolver.enhance_frame(frame) if resolver is not None else frame
            if face is not None:
                restored = face.enhance_frame(restored)
            stem = f"{item['track_id']}_frame_{item['frame_index']:09d}"
            original_name = f"{stem}_original.jpg"
            enhanced_name = f"{stem}_enhanced.jpg"
            _write_image(output_dir / original_name, frame)
            _write_image(output_dir / enhanced_name, restored)
            keyframes.append({
                **item,
                "frame_width": width,
                "frame_height": height,
                "frame_faces": faces_by_frame.get(
                    int(item["frame_index"]),
                    [{"track_id": item["track_id"], "bbox_xyxy": item["bbox_xyxy"]}],
                ),
                "original_file": original_name,
                "enhanced_file": enhanced_name,
            })
            print(f"progress {samples_read + index}/{total_work}", flush=True)

    manifest = {
        "mode": "anonymous_keyframe_preview",
        "input_file": source_path.name,
        "fps": fps,
        "frame_count": frame_count,
        "frame_width": width,
        "frame_height": height,
        "start_frame": args.start_frame,
        "end_frame": end_frame,
        "sample_every_frames": args.sample_every_frames,
        "samples_scanned": samples_read,
        "tracks_observed": len(candidates_by_track),
        "selected_count": len(keyframes),
        "restoration": restoration,
        "max_keyframes": args.max_keyframes,
        "elapsed_seconds": round(perf_counter() - started, 3),
        "keyframes": keyframes,
        "note": "人物编号是视频内的匿名轨迹；角度描述由 YuNet 五点关键点估计，属于参考提示。",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_name(f".{manifest_path.name}.partial")
    temporary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--sample-every-frames", type=int, default=15)
    parser.add_argument("--max-keyframes", type=int, default=8)
    parser.add_argument("--detection-score-threshold", type=float, default=0.8)
    parser.add_argument("--embedding-threshold", type=float, default=0.45)
    parser.add_argument("--iou-threshold", type=float, default=0.2)
    parser.add_argument("--max-gap-frames", type=int, default=48)
    process(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
