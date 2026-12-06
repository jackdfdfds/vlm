#!/usr/bin/env python3
"""Environment diagnostics for both CPU-only (无卡模式) and GPU (24GB/48GB) modes."""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import sys
from pathlib import Path

import torch


def check_module(name: str) -> str:
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "installed")
    except Exception as exc:
        return f"MISSING ({exc.__class__.__name__})"


def find_local_models() -> list[str]:
    candidates = []
    for base in [
        Path("/root/vlm"),
        Path("/model/HuggingFace/Qwen"),
        Path("/model/ModelScope/Qwen"),
        Path(os.environ.get("VLM_DATA_DIR", "/root/vlm_data")) / "models",
    ]:
        if base.exists():
            for child in sorted(base.iterdir()):
                if "vl" in child.name.lower():
                    candidates.append(str(child))
    return candidates


def main() -> None:
    print("=" * 68)
    print("VLM SpatialShelf Environment Health Check")
    print("=" * 68)
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"Platform     : {platform.platform()}")
    print(f"CPU Count    : {os.cpu_count()}")
    print(f"PyTorch      : {torch.__version__} (built with CUDA={torch.version.cuda})")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA Active  : {cuda_ok}")
    if cuda_ok:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}      : {props.name} ({props.total_memory / 1024**3:.1f} GiB)")
    else:
        print("  Mode       : CPU-only (无卡模式) -> using sdpa + CPU staging fallback")

    try:
        mem_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        print(f"Host RAM     : {mem_bytes / 1024**3:.1f} GiB")
    except (AttributeError, ValueError):
        pass

    usage = shutil.disk_usage("/")
    print(f"Root Disk    : {usage.free / 1024**3:.1f} GiB free / {usage.total / 1024**3:.1f} GiB total")

    pkgs = [
        "transformers",
        "accelerate",
        "qwen_vl_utils",
        "datasets",
        "modelscope",
        "PIL",
        "cv2",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "seaborn",
        "yaml",
        "tabulate",
        "einops",
        "rouge_score",
        "pytest",
        "flash_attn",
        "vlm_shelf",
    ]
    print("\nPackages:")
    for p in pkgs:
        print(f"  {p:<16s}: {check_module(p)}")

    models = find_local_models()
    print(f"\nDetected local VL models ({len(models)}):")
    for m in models:
        print(f"  - {m}")
    print("=" * 68)


if __name__ == "__main__":
    main()
