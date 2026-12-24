"""Find the trained adapter, merge it into the fp16 base, save a standalone model.

The adapter was trained on the 4-bit NF4 base but is merged into the fp16 base, which is
what vLLM, llama.cpp (C25) and the Space load. C11 showed that serving the adapter on the
fp16 base scores like the 4-bit model on the sanity receipts; C14's check compares the
merged model with the served adapter on all validation receipts.
"""

from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def file_sha16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def find_adapter(roots: list[Path], tag: str, sha: str, unzip_to: Path) -> Path:
    """Locate the adapter whose weights hash to ``sha`` under ``roots`` (for example a
    Kaggle dataset under /kaggle/input), as a folder or inside ``adapter_<tag>.zip``.
    The hash check means a wrong seed's adapter can never be merged by mistake."""
    seen: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for conf in sorted(root.rglob("adapter_config.json")):
            weights = conf.parent / "adapter_model.safetensors"
            if weights.exists():
                got = file_sha16(weights)
                if got == sha:
                    return conf.parent
                seen.append(f"{conf.parent} ({got})")
        for zp in sorted(root.rglob(f"*{tag}*.zip")):
            dest = unzip_to / zp.stem
            shutil.rmtree(dest, ignore_errors=True)
            with zipfile.ZipFile(zp) as z:
                z.extractall(dest)
            for conf in sorted(dest.rglob("adapter_config.json")):
                got = file_sha16(conf.parent / "adapter_model.safetensors")
                if got == sha:
                    return conf.parent
                seen.append(f"{zp} ({got})")
    raise FileNotFoundError(f"no adapter with sha {sha} for {tag} under {roots}; "
                            f"found: {seen or 'none'}")  # fmt: skip


def load_fp16_base(base_id: str, device: str):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_id, dtype=torch.float16, device_map={"": device})  # fmt: skip
    return model, AutoProcessor.from_pretrained(base_id)


def merge(base_model, processor, adapter_dir: Path, out_dir: Path) -> dict:
    """Merge LoRA into ``base_model`` and save model + processor to ``out_dir``."""
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    n_lora = sum(1 for n, _ in peft_model.named_modules() if n.endswith(".lora_A"))
    merged = peft_model.merge_and_unload()
    left = [n for n, _ in merged.named_parameters() if "lora_" in n]
    if left:
        raise RuntimeError(f"merge left LoRA parameters behind: {left[:3]}")
    shutil.rmtree(out_dir, ignore_errors=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))
    size = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    files = sorted(p.name for p in out_dir.iterdir())
    return {"lora_layers_merged": n_lora, "out_dir": str(out_dir),
            "size_gb": round(size / 1e9, 2), "files": files}  # fmt: skip
