"""Run the full pipeline on one video."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.config import load_config
from lqvc.pipeline import LQVCPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="input video path")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--output", default=None, help="where to write the enhanced video")
    args = parser.parse_args()

    pipeline = LQVCPipeline(load_config(args.config))
    result = pipeline.run(args.input, save_path=args.output)

    print("caption:", result["caption"])
    if result["frame_quality"]:
        print("quality:", dict(Counter(result["frame_quality"])))
    print("output:", args.output)


if __name__ == "__main__":
    main()
