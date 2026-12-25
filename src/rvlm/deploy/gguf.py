"""GGUF export and the llama.cpp backend (C24).

The release (merged F-JSON seed 1, Hugging Face Aditibaheti/receipt-vlm-qwen3vl-2b) is
converted with llama.cpp's own converter, pinned to one commit, into a language-model GGUF
and a vision-projector GGUF (``mmproj``). The language model is then quantized; the
projector stays F16, since the vision encoder is small next to the language model and
its precision sets what the model can read.

llama-server speaks the OpenAI chat API, so the API and the evaluation harness talk to it
through the same client as to vLLM. Images arrive already resized to the serving
resolution and aligned to 32 px, so llama.cpp's own smart resize leaves them unchanged.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

LLAMA_CPP_COMMIT = "0376b39f91ade6d482b3a863771cb18114c6fa9e"  # 2026-12-25
STEM = "receipt-vlm-2b"
QUANTS = ("F16", "Q8_0", "Q4_K_M")  # largest first
MMPROJ = f"mmproj-{STEM}-F16.gguf"


BINARIES = ("llama-server", "llama-quantize")


def gguf_name(quant: str) -> str:
    return f"{STEM}-{quant}.gguf"


def find_binaries(tools_dir: Path) -> dict[str, str | None]:
    """llama-server and llama-quantize: the build at the pinned commit made by
    scripts/setup_gguf_env.sh (data/tools/llama.cpp/build/bin) first, else PATH."""
    built = tools_dir / "llama.cpp" / "build" / "bin"
    return {b: str(built / b) if os.access(built / b, os.X_OK) else shutil.which(b)
            for b in BINARIES}  # fmt: skip


def cleanup_paths(data_dir: Path, keep_quant: str | None) -> list[Path]:
    """What scripts/clean_gguf.py deletes. With ``keep_quant`` (the GGUF chosen in C24):
    the downloaded release, the converter's virtualenv and every other GGUF; the chosen
    GGUF, its projector and the llama.cpp build stay for C27. Without it: everything C24
    put under data/ (merged/, gguf/, tools/)."""
    if keep_quant is None:
        return [p for p in (data_dir / "merged", data_dir / "gguf", data_dir / "tools")
                if p.exists()]  # fmt: skip
    keep = {gguf_name(keep_quant), MMPROJ}
    gdir = data_dir / "gguf"
    paths = [data_dir / "merged", data_dir / "tools" / "gguf-env"]
    paths += sorted(p for p in gdir.glob("*.gguf") if p.name not in keep) if gdir.exists() else []
    return [p for p in paths if p.exists()]


def size_gb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1e9
    files = (f for f in path.rglob("*") if f.is_file() and not f.is_symlink())
    return sum(f.stat().st_size for f in files) / 1e9


def prepare_source(model_dir: Path, src_dir: Path) -> list[str]:
    """A view of the release that llama.cpp's converter can read.

    The release was saved with transformers 5, which writes ``extra_special_tokens`` in
    tokenizer_config.json as a list; the converter pins transformers 4.57, which expects
    a dict and fails ('list' object has no attribute 'keys'). The tokens it names are
    also in tokenizer.json's added tokens, so the key is dropped. Every other file is a
    symlink to the download, so no weights are copied and the download stays as published.
    Returns what was changed."""
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_dir.mkdir(parents=True)
    changes = []
    for f in sorted(model_dir.iterdir()):
        if f.name == "tokenizer_config.json":
            cfg = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(cfg.get("extra_special_tokens"), list):
                cfg.pop("extra_special_tokens")
                changes.append("tokenizer_config.json: dropped list-form extra_special_tokens")
            (src_dir / f.name).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
        elif f.is_file():
            (src_dir / f.name).symlink_to(f.resolve())
    return changes


def convert_commands(python: str, llama_dir: Path, model_dir: Path, out_dir: Path,
                     suffix: str = "") -> list[list]:  # fmt: skip
    """Language model at F16, then the projector, each to its own file. The converter adds
    the 'mmproj-' prefix only when --outfile is a directory; given a file name it writes
    the projector there, so the same --outfile would overwrite the language model."""
    base = [python, str(llama_dir / "convert_hf_to_gguf.py"), str(model_dir), "--outtype", "f16"]
    return [base + ["--outfile", str(out_dir / gguf_name("F16")) + suffix],
            base + ["--outfile", str(out_dir / MMPROJ) + suffix, "--mmproj"]]  # fmt: skip


def quantize_command(quantize_bin: str, out_dir: Path, quant: str, suffix: str = "") -> list[str]:
    """``suffix`` (e.g. '.part') lets the caller write under a temporary name and rename on
    success, so a crash never leaves a file that a rerun would take as finished."""
    return [quantize_bin, str(out_dir / gguf_name("F16")),
            str(out_dir / gguf_name(quant)) + suffix, quant]  # fmt: skip


def server_device(log_text: str) -> str:
    """Where llama-server put the model, from its log: 'Metal MTL0 (29/29 layers)' or 'CPU'."""
    dev = re.search(r"using device (MTL\d+)", log_text)
    off = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
    if dev and off and int(off.group(1)) > 0:
        return f"Metal {dev.group(1)} ({off.group(1)}/{off.group(2)} layers)"
    return "CPU"


def server_command(server_bin: str, model: Path, mmproj: Path, port: int, ctx: int = 4096,
                   gpu_layers: int = 99, threads: int | None = None) -> list[str]:  # fmt: skip
    """One slot (-np 1): requests run one at a time, so outputs do not depend on batching.
    ``--alias`` makes the served model name the GGUF file name, which clients send."""
    cmd = [server_bin, "-m", str(model), "--mmproj", str(mmproj), "--port", str(port),
           "--host", "127.0.0.1", "-c", str(ctx), "-np", "1", "-ngl", str(gpu_layers),
           "--jinja", "--no-webui", "--alias", model.name]  # fmt: skip
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def start_server(cmd: list[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")  # noqa: SIM115 - kept open for the child's lifetime
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))


def choose_quant(f1: dict[str, float], max_loss_points: float) -> dict:
    """Rule fixed before the run: the release ships the smallest quantization whose
    validation F1 at the serving resolution is within ``max_loss_points`` of F16 GGUF."""
    ref = f1["F16"]
    loss = {q: round(100 * (ref - f1[q]), 2) for q in QUANTS if q in f1}
    ok = [q for q in reversed(QUANTS) if q in loss and loss[q] <= max_loss_points]
    return {"chosen": ok[0] if ok else "F16", "loss_points_vs_f16": loss,
            "max_loss_points": max_loss_points}  # fmt: skip
