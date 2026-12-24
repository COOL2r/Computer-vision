"""Run the configured face restorer on one image."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from lqvc.config import load_config
from lqvc.face_enhancer import FaceEnhancer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="input image path")
    parser.add_argument("--output", required=True, help="restored image path")
    parser.add_argument("--config", default=str(ROOT / "configs" / "face_baseline.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    face = config["enhance"]["face"]
    if not face["enabled"]:
        raise ValueError("The selected config has enhance.face.enabled=false.")

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if input_path == output_path:
        raise ValueError("Input and output image paths must be different.")
    frame_data = np.fromfile(str(input_path), dtype=np.uint8)
    frame = cv2.imdecode(frame_data, cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"Could not read input image: {input_path}")

    enhancer = FaceEnhancer(
        method=face["method"],
        weight=face.get("weight", 0.7),
        det_model=face.get("det_model", "retinaface_resnet50"),
        confidence_threshold=face.get("confidence_threshold", 0.65),
        model_path=face.get("model_path", "weights/CodeFormer/codeformer.pth"),
        face_size=face.get("face_size", 512),
        min_face_size=face.get("min_face_size", 32),
        device=config["project"]["device"],
        temporal_smooth=face.get("temporal_smooth", False),
    )
    restored = enhancer.enhance_frame(frame)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    extension = output_path.suffix or ".png"
    encoded_ok, encoded = cv2.imencode(extension, restored)
    if not encoded_ok:
        raise OSError(f"Could not encode restored image as {extension}.")
    try:
        encoded.tofile(str(output_path))
    except OSError as exc:
        raise OSError(f"Could not write output image: {output_path}") from exc
    print(f"Restored image written to {output_path.resolve()}")


if __name__ == "__main__":
    main()
