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
import sys
from pathlib import Path

LLAMA_CPP_COMMIT = "0376b39f91ade6d482b3a863771cb18114c6fa9e"  # 2026-12-25
# The official build of that commit (release tag b13712) for Apple Silicon: built on
# macOS 26 with a current Xcode, minimum macOS 13.3. Used on Macs instead of a local build
# because AppleClang 15.0.0 (Command Line Tools 15.0) miscompiled ggml-base on an M1: an
# unallocated encoding (0x1e01c840) in quantize_row_q2_K_ref, SIGILL in llama-quantize.
# Checked before pinning: no i8mm, bf16 or SME instructions in libggml-cpu (only sdot,
# which every M1 has) and nothing undecodable in libggml-base.
RELEASE_TAG = "b13712"
MAC_ARM64_TARBALL = f"llama-{RELEASE_TAG}-bin-macos-arm64.tar.gz"
MAC_ARM64_SHA256 = "cafd1a6f5144847ca7189efe24558b932ac1e88e84f6e38be1b4b53d7500e5d8"
COREGRAPHICS = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
STEM = "receipt-vlm-2b"
QUANTS = ("F16", "Q8_0", "Q4_K_M")  # largest first
MMPROJ = f"mmproj-{STEM}-F16.gguf"


BINARIES = ("llama-server", "llama-quantize")


def gguf_name(quant: str) -> str:
    return f"{STEM}-{quant}.gguf"


def find_binaries(tools_dir: Path) -> dict[str, str | None]:
    """llama-server and llama-quantize at the pinned commit, as scripts/setup_gguf_env.sh
    left them: the official Mac build (data/tools/llama-bin/llama-<tag>), else the local
    build (data/tools/llama.cpp/build/bin, Linux), else PATH."""
    dirs = [tools_dir / "llama-bin" / f"llama-{RELEASE_TAG}",
            tools_dir / "llama.cpp" / "build" / "bin"]  # fmt: skip
    found = {}
    for b in BINARIES:
        hit = next((d / b for d in dirs if os.access(d / b, os.X_OK)), None)
        found[b] = str(hit) if hit else shutil.which(b)
    return found


def server_env(platform: str = sys.platform) -> dict[str, str]:
    """llama-server's environment. On macOS it loads CoreGraphics: macOS hands a Metal
    device to a command-line program only if CoreGraphics is in the process, and the
    official build does not link it (C24.3: without it, an unnamed 0 MiB device and CPU
    only). Popen runs llama-server directly, not through a shell, so the variable is not
    stripped by System Integrity Protection."""
    env = dict(os.environ)
    if platform == "darwin":
        env["DYLD_INSERT_LIBRARIES"] = COREGRAPHICS
    return env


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


# Context per request: the prompt at R4 is under 450 tokens (about 390 visual) and replies
# are capped at 1024 tokens, so 2048 holds one request; half the KV cache of 4096.
CTX = 2048
# KV cache bytes per token for Qwen3-VL-2B: K and V, 28 layers, 8 KV heads of 128, F16.
KV_BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2
# llama-server beyond weights and KV cache: compute buffers, the vision encoder's
# activations for one image, the process itself (measured run: see C24 summary).
SERVER_OVERHEAD_GB = 0.6
# What the rest of the machine needs to stay responsive while llama-server runs.
HEADROOM_GB = 0.8


def server_command(server_bin: str, model: Path, mmproj: Path, port: int, ctx: int = CTX,
                   gpu_layers: int = 99, threads: int | None = None) -> list[str]:  # fmt: skip
    """One slot (-np 1): requests run one at a time, so outputs do not depend on batching.
    ``--alias`` makes the served model name the GGUF file name, which clients send.
    ``gpu_layers=0`` keeps everything on the CPU, projector included."""
    cmd = [server_bin, "-m", str(model), "--mmproj", str(mmproj), "--port", str(port),
           "--host", "127.0.0.1", "-c", str(ctx), "-np", "1", "-ngl", str(gpu_layers),
           "--jinja", "--no-webui", "--alias", model.name]  # fmt: skip
    if gpu_layers == 0:
        cmd.append("--no-mmproj-offload")
    if threads:
        cmd += ["-t", str(threads)]
    return cmd


def memory_needed_gb(model: Path, mmproj: Path, ctx: int = CTX) -> float:
    """Free memory llama-server needs, headroom included. Weights count in full: on Metal
    (unified memory) they are kept resident, and on the CPU paging them would re-read GBs
    from disk for every token."""
    weights = (model.stat().st_size + mmproj.stat().st_size) / 1e9
    return round(weights + ctx * KV_BYTES_PER_TOKEN / 1e9 + SERVER_OVERHEAD_GB + HEADROOM_GB, 2)


def parse_vm_stat(text: str) -> float:
    """Available memory in GB from macOS ``vm_stat``: free, inactive, speculative and
    purgeable pages (what the system can hand out without swapping)."""
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    pages = 0
    for name in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m = re.search(rf"{name}:\s+(\d+)", text)
        pages += int(m.group(1)) if m else 0
    return round(pages * page / 1e9, 2)


def available_memory_gb(platform: str = sys.platform) -> float | None:
    """Memory available now, in GB (macOS: vm_stat; Linux: MemAvailable); None if unknown."""
    try:
        if platform == "darwin":
            return parse_vm_stat(subprocess.run(["vm_stat"], capture_output=True, text=True,
                                                timeout=10).stdout)  # fmt: skip
        if platform.startswith("linux"):
            m = re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())
            return round(int(m.group(1)) * 1024 / 1e9, 2) if m else None
    except (OSError, subprocess.SubprocessError, AttributeError):
        return None
    return None


def running_containers() -> int:
    """How many Docker containers are running (0 if Docker is absent or stopped). The C23
    stack keeps a Linux VM of several GB alive; on an 8 GB Mac that froze the machine."""
    if not shutil.which("docker"):
        return 0
    try:
        r = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return 0
    return len(r.stdout.split()) if r.returncode == 0 else 0


def memory_check(model: Path, mmproj: Path, available: float | None) -> tuple[bool, str]:
    """Whether llama-server may start with this model now. Unknown free memory (no vm_stat
    or /proc/meminfo) is not checked."""
    if available is None:
        return True, "free memory unknown, not checked"
    need = memory_needed_gb(model, mmproj)
    return available >= need, f"{available} GB free, {need} GB needed"


def start_server(cmd: list[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")  # noqa: SIM115 - kept open for the child's lifetime
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=server_env())


def choose_quant(f1: dict[str, float], max_loss_points: float, reference: str = "F16") -> dict:
    """Rule fixed before the run: the release ships the smallest quantization whose
    validation F1 at the serving resolution is within ``max_loss_points`` of F16 GGUF.
    Fallback fixed before any GGUF was scored (C24.5): if F16 cannot be served on the
    measuring machine (memory), the reference is Q8_0, which llama.cpp lists as near
    lossless (+0.0026 perplexity on Llama-3-8B); the summary records the substitution."""
    ref = f1[reference]
    order = QUANTS[QUANTS.index(reference) :]  # the reference and everything smaller
    loss = {q: round(100 * (ref - f1[q]), 2) for q in order if q in f1}
    ok = [q for q in reversed(order) if q in loss and loss[q] <= max_loss_points]
    return {"chosen": ok[0] if ok else reference, "reference": reference,
            "loss_points_vs_reference": loss, "max_loss_points": max_loss_points}  # fmt: skip
