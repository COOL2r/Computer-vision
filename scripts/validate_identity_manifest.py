"""Validate the video identity recognition JSONL manifest."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.identity_manifest import validate_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        nargs="?",
        default=str(ROOT / "data" / "identity" / "annotations" / "manifest.jsonl"),
        help="JSONL manifest path",
    )
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "identity"),
        help="root used to resolve media_path values",
    )
    parser.add_argument(
        "--check-files",
        action="store_true",
        help="also require every media_path to point to an existing file",
    )
    args = parser.parse_args()

    count, errors = validate_manifest(args.manifest, args.data_root, args.check_files)
    if errors:
        for error in errors:
            print(f"[error] {error}", file=sys.stderr)
        print(f"Invalid manifest: {len(errors)} error(s), {count} record(s).", file=sys.stderr)
        return 1

    print(f"Valid manifest: {count} record(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
