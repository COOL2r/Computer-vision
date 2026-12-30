"""Download pinned OpenCV Zoo YuNet and SFace ONNX models with SHA-256 checks."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "weights" / "identity"

MODELS = {
    "face_detection_yunet_2023mar.onnx": {
        "url": (
            "https://huggingface.co/opencv/opencv_zoo/resolve/main/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
    "face_recognition_sface_2021dec.onnx": {
        "url": (
            "https://huggingface.co/opencv/opencv_zoo/resolve/main/"
            "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(name: str, force: bool = False) -> Path:
    spec = MODELS[name]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    destination = MODEL_DIR / name
    if destination.exists() and not force:
        actual_hash = _sha256(destination)
        if actual_hash == spec["sha256"]:
            return destination
        raise ValueError(
            f"Existing model checksum mismatch: {destination}. "
            "Use --force to replace it."
        )

    temporary = destination.with_suffix(destination.suffix + ".download")
    digest = hashlib.sha256()
    request = Request(spec["url"], headers={"User-Agent": "Computer-vision-project/1.0"})
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
        actual_hash = digest.hexdigest()
        if actual_hash != spec["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {name}: expected {spec['sha256']}, got {actual_hash}"
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["all", *MODELS],
        default="all",
        help="model to fetch (default: all)",
    )
    parser.add_argument("--force", action="store_true", help="replace an existing local model")
    args = parser.parse_args()

    selected = list(MODELS) if args.model == "all" else [args.model]
    try:
        for name in selected:
            path = download_model(name, force=args.force)
            print(f"[ok] {name}: {path} (sha256 verified)")
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
