"""Check local runtime readiness for a selected pipeline configuration."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lqvc.config import load_config


IMPORTS = {
    "torch": "torch",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "qwen-vl-utils": "qwen_vl_utils",
    "opencv-python": "cv2",
    "PyYAML": "yaml",
    "Pillow": "PIL",
    "codeformer-pip": "codeformer",
}


def check_ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable is None:
        return {"installed": False, "libx265": False}
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        return {"installed": result.returncode == 0, "libx265": "libx265" in result.stdout}
    except (OSError, subprocess.TimeoutExpired):
        return {"installed": True, "libx265": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "caption_baseline.yaml"))
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()

    config = load_config(args.config)
    packages = {name: importlib.util.find_spec(module) is not None
                for name, module in IMPORTS.items()}
    cuda = None
    if packages["torch"]:
        import torch
        cuda = {"available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
    device = config["project"]["device"]
    device_mismatch = device.startswith("cuda") and (cuda is None or not cuda["available"])

    enabled_unimplemented = []
    if config["quality"]["enabled"]:
        enabled_unimplemented.append("quality classifier")
    if config["enhance"]["sr"]["enabled"]:
        enabled_unimplemented.append("super-resolution inference")
    if config["caption"]["enabled"] and config["caption"].get("method") != "qwen2vl":
        enabled_unimplemented.append(f"caption method {config['caption'].get('method')}")

    required = ["torch", "opencv-python", "PyYAML"]
    if config["caption"]["enabled"] and config["caption"].get("method") == "qwen2vl":
        required.extend(["transformers", "accelerate", "qwen-vl-utils", "Pillow"])
    if config["enhance"]["face"]["enabled"]:
        required.append("codeformer-pip")
    missing = [name for name in required if not packages[name]]
    missing_weights = []
    if config["enhance"]["face"]["enabled"]:
        model_path = Path(config["enhance"]["face"].get(
            "model_path", "weights/CodeFormer/codeformer.pth"
        ))
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        if not model_path.is_file():
            missing_weights.append(str(model_path))
    ready = not missing and not missing_weights and not enabled_unimplemented and not device_mismatch
    report = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "config": str(Path(args.config).resolve()),
        "caption_model": config["caption"].get("model_name") if config["caption"]["enabled"] else None,
        "packages": packages,
        "cuda": cuda,
        "configured_device": device,
        "device_mismatch": device_mismatch,
        "ffmpeg": check_ffmpeg(),
        "missing_dependencies": missing,
        "missing_model_weights": missing_weights,
        "enabled_unimplemented_stages": enabled_unimplemented,
        "selected_config_runtime_ready": ready,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Python: {report['python']} ({report['python_executable']})")
        print(f"Config: {report['config']}")
        print("Packages:")
        for name, installed in packages.items():
            print(f"  {'OK' if installed else 'MISSING'}  {name}")
        print(f"CUDA: {cuda if cuda is not None else 'PyTorch unavailable'}")
        if device_mismatch:
            print(f"Configured device '{device}' is unavailable.")
        print(f"ffmpeg/libx265: {report['ffmpeg']}")
        if missing:
            print("Missing dependencies: " + ", ".join(missing))
        if missing_weights:
            print("Missing model weights: " + ", ".join(missing_weights))
        if enabled_unimplemented:
            print("Enabled stages without inference implementation: " + ", ".join(enabled_unimplemented))
        print("Selected config runtime: " + ("ready for model loading" if ready else "not ready"))
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
