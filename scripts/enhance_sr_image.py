"""Run the configured single-model SR stage on one image."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.config import load_config  # noqa: E402
from lqvc.sr_enhancer import SuperResolver  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="input image")
    parser.add_argument("--output", required=True, help="output image")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--weights", default=None, help="override the SR checkpoint path")
    parser.add_argument("--device", default=None, help="override project.device")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {input_path}")
    if input_path == output_path:
        raise ValueError("Input and output paths must be different.")

    config = load_config(args.config)
    sr_config = config["enhance"]["sr"]
    if not sr_config.get("enabled", False):
        raise ValueError("The configured SR stage is disabled.")

    resolver = SuperResolver(
        method=sr_config["method"],
        scale=sr_config.get("scale", 2),
        weights=args.weights or sr_config.get("model_path"),
        device=args.device or config["project"]["device"],
        tile=sr_config.get("tile", 400),
        tile_pad=sr_config.get("tile_pad", 40),
        fp16=sr_config.get("fp16"),
    )
    image = cv2.imdecode(np.fromfile(str(input_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode input image: {input_path}")

    enhanced = resolver.enhance_frame(image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_extension = output_path.suffix or ".png"
    encoded_ok, encoded = cv2.imencode(output_extension, enhanced)
    if not encoded_ok:
        raise OSError(f"Could not encode enhanced image as {output_extension}.")
    try:
        encoded.tofile(str(output_path))
    except OSError as exc:
        raise OSError(f"Could not write enhanced image: {output_path}") from exc
    print(f"Device: {resolver.device}")
    print(f"Input: {image.shape[1]}x{image.shape[0]}")
    print(f"Output: {enhanced.shape[1]}x{enhanced.shape[0]}")
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
