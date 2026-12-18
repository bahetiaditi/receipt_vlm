"""Environment snapshot written next to every GPU result, so numbers stay traceable."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = [
    "rvlm", "numpy", "pillow", "pydantic", "torch", "torchvision", "transformers",
    "peft", "bitsandbytes", "accelerate", "tokenizers", "huggingface-hub",
]  # fmt: skip


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _ram_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _disk_free_gb(path: str) -> float | None:
    p = Path(path)
    return round(shutil.disk_usage(p).free / 1e9, 1) if p.exists() else None


def gpu_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"cuda": False, "reason": "torch not installed"}
    if not torch.cuda.is_available():
        return {"cuda": False, "torch_cuda_build": torch.version.cuda}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "device_count": torch.cuda.device_count(),
        "name": props.name,
        "total_memory_gb": round(props.total_memory / 1e9, 2),
        "compute_capability": f"{props.major}.{props.minor}",
        # torch reports bf16 "supported" on a T4 (cc 7.5) through emulation; only
        # cc >= 8.0 runs it natively, which is what decides fp16 vs bf16 training.
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "bf16_native": props.major >= 8,
        "torch_cuda_build": torch.version.cuda,
    }


def collect_env() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "disk_free_gb": {
            "cwd": _disk_free_gb("."),
            "kaggle_working": _disk_free_gb("/kaggle/working"),
        },
        "on_kaggle": Path("/kaggle").exists(),
        "packages": {p: _version(p) for p in PACKAGES},
        "gpu": gpu_info(),
    }
