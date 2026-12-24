"""Download the official RealESRGAN_x2plus checkpoint atomically."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/"
    "v0.2.1/RealESRGAN_x2plus.pth"
)
CHUNK_SIZE = 1024 * 1024


def download_checkpoint(destination: Path, overwrite: bool = False) -> tuple[int, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Checkpoint already exists: {destination}. Use --force to replace it."
        )

    temporary_path = None
    digest = hashlib.sha256()
    downloaded = 0
    request = Request(MODEL_URL, headers={"User-Agent": "ComputerVisionProject/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            total = response.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            with NamedTemporaryFile(
                mode="wb", dir=destination.parent, suffix=".download", delete=False
            ) as handle:
                temporary_path = Path(handle.name)
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        percent = downloaded * 100 / total_bytes
                        print(
                            f"Downloaded {downloaded / 1024**2:.1f} / "
                            f"{total_bytes / 1024**2:.1f} MiB ({percent:.1f}%)",
                            flush=True,
                        )
                    else:
                        print(f"Downloaded {downloaded / 1024**2:.1f} MiB", flush=True)

        if downloaded < 1024 * 1024:
            raise OSError(f"Downloaded checkpoint is unexpectedly small ({downloaded} bytes).")
        os.replace(temporary_path, destination)
        temporary_path = None
        return downloaded, digest.hexdigest()
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(ROOT / "weights" / "RealESRGAN_x2plus.pth"),
        help="checkpoint destination (default: weights/RealESRGAN_x2plus.pth)",
    )
    parser.add_argument("--force", action="store_true", help="replace an existing checkpoint")
    args = parser.parse_args()
    destination = Path(args.output)
    if not destination.is_absolute():
        destination = ROOT / destination
    size, sha256 = download_checkpoint(destination, overwrite=args.force)
    print(f"Saved: {destination.resolve()}")
    print(f"Size: {size} bytes")
    print(f"SHA256: {sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
