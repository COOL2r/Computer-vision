"""Classify an image or video with a trained quality checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.quality_classifier import QualityClassifier  # noqa: E402

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _read_image(path: Path):
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="image or video path")
    parser.add_argument("--config", default=str(ROOT / "configs" / "quality_baseline.yaml"))
    parser.add_argument("--weights", default=None, help="trained checkpoint; defaults to model_path")
    parser.add_argument("--output", default=None, help="write JSON predictions to this path")
    parser.add_argument("--device", default=None)
    parser.add_argument("--frame-step", type=int, default=1, help="classify every Nth video frame")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    if args.frame_step < 1:
        raise ValueError("frame-step must be positive.")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max-frames must be positive when provided.")

    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    with Path(args.config).open("r", encoding="utf-8") as handle:
        quality = (yaml.safe_load(handle) or {}).get("quality", {})
    weights = Path(args.weights or quality.get("model_path", ""))
    if not weights.is_absolute():
        weights = ROOT / weights
    classifier = QualityClassifier(
        weights=weights,
        device=args.device or quality.get("device", "auto"),
        num_patches=int(quality.get("num_patches", 5)),
        input_size=int(quality.get("input_size", 64)),
        seed=int(quality.get("seed", 42)),
        model_config=quality.get("model"),
    )

    predictions = []
    video_metadata = None
    if input_path.suffix.lower() in IMAGE_EXTENSIONS:
        prediction = classifier.predict_frame(_read_image(input_path))
        predictions.append({"frame_index": 0, "timestamp_seconds": 0.0, **prediction})
        input_type = "image"
    else:
        capture = cv2.VideoCapture(str(input_path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open input as an image or video: {input_path}")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if fps <= 0:
                fps = 30.0
            declared_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            video_metadata = {
                "fps": fps,
                "declared_frame_count": declared_count,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            }
            frame_index = 0
            while args.max_frames is None or len(predictions) < args.max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % args.frame_step == 0:
                    prediction = classifier.predict_frame(frame)
                    predictions.append({
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_index / fps,
                        **prediction,
                    })
                frame_index += 1
        finally:
            capture.release()
        if not predictions:
            raise ValueError(f"No video frames were decoded from: {input_path}")
        input_type = "video"

    labels = [item["label"] for item in predictions]
    report = {
        "input": str(input_path),
        "input_type": input_type,
        "checkpoint": str(classifier.checkpoint_path),
        "device": str(classifier.device),
        "class_order": list(classifier.metadata.get("class_names") or ("high", "medium", "low")),
        "prediction_count": len(predictions),
        "label_counts": dict(Counter(labels)),
        "video_metadata": video_metadata,
        "predictions": predictions,
    }
    if args.output:
        output = Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        print(f"Quality predictions: {output}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
