"""Run the local product UI and its v1 video-processing API."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.api_server import DEFAULT_MAX_UPLOAD_BYTES, serve_product  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address; defaults to loopback for local-only use")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-upload-gb", type=float, default=10.0)
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("port must be between 1 and 65535")
    if args.max_upload_gb <= 0:
        parser.error("max-upload-gb must be positive")
    max_upload_bytes = int(args.max_upload_gb * 1024 * 1024 * 1024)
    if max_upload_bytes <= 0:
        max_upload_bytes = DEFAULT_MAX_UPLOAD_BYTES
    serve_product(args.host, args.port, max_upload_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
