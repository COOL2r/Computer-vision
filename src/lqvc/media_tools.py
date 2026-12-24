"""Resolve optional local media executables such as FFmpeg."""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def find_media_tool(name: str) -> str | None:
    """Find an executable on PATH or in a supported local Windows install."""
    executable = shutil.which(name)
    if executable:
        return executable

    configured_dir = os.environ.get("LQVC_FFMPEG_BIN")
    if configured_dir:
        candidate = Path(configured_dir).expanduser() / f"{name}.exe"
        if candidate.is_file():
            return str(candidate)

    if os.name != "nt":
        return None
    local_app_data_roots = []
    if local_app_data := os.environ.get("LOCALAPPDATA"):
        local_app_data_roots.append(Path(local_app_data))
    local_app_data_roots.append(Path.home() / "AppData" / "Local")
    for local_app_data_root in dict.fromkeys(local_app_data_roots):
        packages = local_app_data_root / "Microsoft" / "WinGet" / "Packages"
        if not packages.is_dir():
            continue
        for package in sorted(packages.glob("Gyan.FFmpeg_*")):
            for candidate in sorted(package.glob(f"ffmpeg*/bin/{name}.exe")):
                if candidate.is_file():
                    return str(candidate)
    return None
