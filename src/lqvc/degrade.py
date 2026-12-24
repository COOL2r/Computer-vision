"""Video degradation simulation: optional down-sampling + HEVC (libx265) compression.

Matches the six input conditions of Le & Lee (IEEE Access 2024):
    HO/MO/LO = original resolution, HEVC QP 0/37/47
    HD/MD/LD = 0.5x down-sampled,   HEVC QP 0/37/47
QP 0 is HEVC lossless mode (highest quality).
"""
from __future__ import annotations

import subprocess
import math
from functools import lru_cache
from pathlib import Path

from .media_tools import find_media_tool

CONDITIONS = {
    "HO": {"qp": 0, "scale": 1.0},
    "MO": {"qp": 37, "scale": 1.0},
    "LO": {"qp": 47, "scale": 1.0},
    "HD": {"qp": 0, "scale": 0.5},
    "MD": {"qp": 37, "scale": 0.5},
    "LD": {"qp": 47, "scale": 0.5},
}


@lru_cache(maxsize=1)
def has_libx265() -> bool:
    executable = find_media_tool("ffmpeg")
    if executable is None:
        return False
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return "libx265" in (result.stdout + result.stderr)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def degrade_video(src, dst, qp: int = 0, scale: float = 1.0) -> Path:
    """Compress `src` with HEVC at constant QP, optionally down-sampling first."""
    src, dst = Path(src).expanduser().resolve(), Path(dst).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Source video does not exist: {src}")
    if src == dst:
        raise ValueError("Source and degraded output paths must be different.")
    if not isinstance(qp, int) or isinstance(qp, bool) or not 0 <= qp <= 51:
        raise ValueError("qp must be an integer from 0 through 51.")
    if (not isinstance(scale, (int, float)) or isinstance(scale, bool)
            or not math.isfinite(scale) or not 0 < scale <= 1):
        raise ValueError("scale must be a finite number greater than 0 and at most 1.")
    if not has_libx265():
        raise RuntimeError("FFmpeg with the libx265 encoder is required for HEVC degradation.")
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [find_media_tool("ffmpeg"), "-y", "-loglevel", "error", "-i", str(src)]
    if scale != 1.0:
        cmd += ["-vf", f"scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2"]
    params = "lossless=1" if qp == 0 else f"qp={qp}"
    cmd += [
        "-c:v", "libx265",
        "-x265-params", f"{params}:log-level=error",
        "-tag:v", "hvc1",
        "-an",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst
