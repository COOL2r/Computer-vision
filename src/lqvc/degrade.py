"""Video degradation simulation: optional down-sampling + HEVC (libx265) compression.

Matches the six input conditions of Le & Lee (IEEE Access 2024):
    HO/MO/LO = original resolution, HEVC QP 0/37/47
    HD/MD/LD = 0.5x down-sampled,   HEVC QP 0/37/47
QP 0 is HEVC lossless mode (highest quality).
"""
from __future__ import annotations

import subprocess
from pathlib import Path

CONDITIONS = {
    "HO": {"qp": 0, "scale": 1.0},
    "MO": {"qp": 37, "scale": 1.0},
    "LO": {"qp": 47, "scale": 1.0},
    "HD": {"qp": 0, "scale": 0.5},
    "MD": {"qp": 37, "scale": 0.5},
    "LD": {"qp": 47, "scale": 0.5},
}


def has_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def degrade_video(src, dst, qp: int = 0, scale: float = 1.0) -> Path:
    """Compress `src` with HEVC at constant QP, optionally down-sampling first."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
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
