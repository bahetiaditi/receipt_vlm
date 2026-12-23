"""Start and stop a vLLM OpenAI-compatible server from its own virtualenv.

The server process gets ``CUDA_VISIBLE_DEVICES`` set to its GPUs, so on Kaggle's two
T4s it can run on GPU 0 while the main process uses GPU 1 (for example the transformers
parity check in C6), or split a bigger model over both with tensor parallelism (C9).
Logs go to a file, so a failed start can be diagnosed afterwards.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def serve_command(vllm_bin: str, model: str, port: int, dtype: str, max_model_len: int,
                  gpu_memory_utilization: float, tensor_parallel: int = 1,
                  lora: dict[str, str] | None = None,
                  max_lora_rank: int = 16) -> list[str]:  # fmt: skip
    """``lora`` maps served adapter names to PEFT adapter folders (C11): requests that name
    the adapter as their model get base + LoRA; the base name still serves the base."""
    tp = ["--tensor-parallel-size", str(tensor_parallel)] if tensor_parallel > 1 else []
    if lora:
        tp += ["--enable-lora", "--max-lora-rank", str(max_lora_rank),
               "--max-loras", str(len(lora)), "--lora-modules",
               *(f"{name}={path}" for name, path in lora.items())]  # fmt: skip
    return [
        vllm_bin, "serve", model,
        "--port", str(port),
        "--dtype", dtype,
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--limit-mm-per-prompt", json.dumps({"image": 1}),
        "--max-num-seqs", "32",
    ] + tp  # fmt: skip


def start(env_dir: str, model: str, port: int, dtype: str, max_model_len: int,
          gpu_memory_utilization: float, gpu: int | str, log_path: Path,
          tensor_parallel: int = 1, lora: dict[str, str] | None = None,
          max_lora_rank: int = 16) -> subprocess.Popen:  # fmt: skip
    """``gpu`` is one index or a comma list ("0,1"); it must name ``tensor_parallel`` GPUs."""
    if len(str(gpu).split(",")) != tensor_parallel:
        raise ValueError(f"tensor_parallel={tensor_parallel} needs that many GPUs, got {gpu!r}")
    vllm_bin = str(Path(env_dir) / "bin" / "vllm")
    if not Path(vllm_bin).exists():
        raise FileNotFoundError(f"no vLLM virtualenv at {env_dir}; run scripts/setup_vllm_env.sh")
    cmd = serve_command(vllm_bin, model, port, dtype, max_model_len, gpu_memory_utilization,
                        tensor_parallel, lora, max_lora_rank)  # fmt: skip
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")  # noqa: SIM115 - kept open for the child's lifetime
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def stop(proc: subprocess.Popen, timeout_s: float = 30) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()


LOG_MARKERS = (
    "Model loading took",
    "Available KV cache memory",
    "GPU KV cache size",
    "Maximum concurrency",
    "CUDA out of memory",
    "OutOfMemoryError",
    "Error",
)


def log_facts(log_path: Path, limit: int = 12) -> list[str]:
    """The lines of a vLLM log worth printing: memory use, KV cache size, and errors."""
    if not log_path.exists():
        return []
    lines = [ln.rstrip() for ln in log_path.read_text(errors="replace").splitlines()]
    return [ln[-300:] for ln in lines if any(m in ln for m in LOG_MARKERS)][-limit:]
