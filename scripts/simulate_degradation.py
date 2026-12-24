"""Generate the six degraded conditions (HO/MO/LO/HD/MD/LD) for one video."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.degrade import CONDITIONS, degrade_video, has_libx265


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="source video path")
    parser.add_argument("--out_dir", default=str(ROOT / "outputs" / "degraded"))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                        choices=list(CONDITIONS))
    args = parser.parse_args()

    if not has_libx265():
        raise SystemExit("FFmpeg with the libx265 encoder was not found. Install it before generating degraded videos.")

    src = Path(args.input)
    out_dir = Path(args.out_dir)
    for name in args.conditions:
        cfg = CONDITIONS[name]
        dst = out_dir / f"{src.stem}_{name}.mp4"
        degrade_video(src, dst, qp=cfg["qp"], scale=cfg["scale"])
        print(f"[ok] {name}: {dst}")


if __name__ == "__main__":
    main()
