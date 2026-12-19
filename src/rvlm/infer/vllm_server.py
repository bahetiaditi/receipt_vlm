"""Start and stop a vLLM OpenAI-compatible server from its own virtualenv.

The server process gets ``CUDA_VISIBLE_DEVICES`` set to one GPU, so on Kaggle's two
T4s it can run on GPU 0 while the main process uses GPU 1 (for example the transformers
parity check in C6). Logs go to a file, so a failed start can be diagnosed afterwards.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def serve_command(vllm_bin: str, model: str, port: int, dtype: str, max_model_len: int,
                  gpu_memory_utilization: float) -> list[str]:  # fmt: skip
    return [
        vllm_bin, "serve", model,
        "--port", str(port),
        "--dtype", dtype,
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--limit-mm-per-prompt", json.dumps({"image": 1}),
        "--max-num-seqs", "32",
    ]  # fmt: skip


def start(env_dir: str, model: str, port: int, dtype: str, max_model_len: int,
          gpu_memory_utilization: float, gpu: int, log_path: Path) -> subprocess.Popen:  # fmt: skip
    vllm_bin = str(Path(env_dir) / "bin" / "vllm")
    if not Path(vllm_bin).exists():
        raise FileNotFoundError(f"no vLLM virtualenv at {env_dir}; run scripts/setup_vllm_env.sh")
    cmd = serve_command(vllm_bin, model, port, dtype, max_model_len, gpu_memory_utilization)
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
