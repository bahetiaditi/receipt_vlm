"""What runs inside the Modal GPU container (C25): vLLM with both adapters, then the API.

    python -m rvlm.deploy.modal_launch

1. The JSON adapter (F-JSON seed 1, the release) comes from the Hub repo's ``adapter/``
   folder at the pinned release revision; the TOON adapter (F-TOON seed 0) from the
   ``rvlm-adapters`` volume, uploaded by scripts/smoke_c25.py. Each must hash to the
   value its training log recorded, so a wrong file can never be served.
2. vLLM serves the base model at a pinned revision with both adapters as LoRA modules,
   with the same flags as the Kaggle evaluation (rvlm.infer.vllm_server.serve_command:
   fp16, max_model_len 4096, gpu-memory-utilization 0.85), on port 8000 inside the
   container. This is how the C19 test numbers were produced, so the live endpoint is
   checked against them.
3. Once vLLM answers, the API (python -m rvlm.serving) starts on port 8080, the port
   Modal exposes. Modal counts the container as started only when 8080 opens, so no
   request reaches an API whose model is not loaded.
4. This process stays as a supervisor (C31): if either vLLM or the API exits, it stops
   the other and the container exits, instead of an API answering 502 for a dead model.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Qwen/Qwen3-VL-2B-Instruct revision used since C5 (tokenizer counts, C5 results).
BASE_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
# The release's Hub revision (C14), checked again in C24.
HUB_REVISION = "4a820b8e1a671dad2f52ea5308a24db6a926d817"
TOON_TAG, TOON_SHA = "f_toon_s0", "17cd73cecb793fcb"  # C12 training log
ADAPTERS_MOUNT = Path("/adapters")
VLLM_BIN = "/opt/vllm/bin/vllm"
VLLM_PORT, API_PORT = 8000, 8080
READY_TIMEOUT_S = 1500
POLL_S = 5.0


def served_models(cfg) -> dict[str, str]:
    """Served model name per output format: the LoRA module names vLLM is given."""
    return {"json": cfg.deploy.adapter_tag, "toon": TOON_TAG}


def adapter_dirs(cfg, hub_dir: Path, mount: Path = ADAPTERS_MOUNT) -> dict[str, Path]:
    """{served name: adapter folder}, each checked against its recorded hash."""
    from rvlm.deploy.merge import file_sha16

    dirs = {cfg.deploy.adapter_tag: hub_dir / "adapter", TOON_TAG: mount / TOON_TAG}
    want = {cfg.deploy.adapter_tag: cfg.deploy.adapter_sha, TOON_TAG: TOON_SHA}
    for name, d in dirs.items():
        weights = d / "adapter_model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(f"{name}: {weights} missing")
        got = file_sha16(weights)
        if got != want[name]:
            raise ValueError(f"{name}: adapter sha {got}, expected {want[name]}")
    return dirs


def vllm_command(cfg, lora: dict[str, Path]) -> list[str]:
    from rvlm.infer.vllm_server import serve_command

    inf = cfg.inference
    cmd = serve_command(VLLM_BIN, cfg.model.base_id, VLLM_PORT, inf.dtype, inf.max_model_len,
                        inf.gpu_memory_utilization,
                        lora={k: str(v) for k, v in lora.items()})  # fmt: skip
    return cmd + ["--revision", BASE_REVISION, "--tokenizer-revision", BASE_REVISION]


def api_env(cfg, environ: dict[str, str]) -> dict[str, str]:
    return environ | {"RVLM_BASE_URL": f"http://127.0.0.1:{VLLM_PORT}",
                      "RVLM_MODELS": json.dumps(served_models(cfg)),
                      "PYTHONUNBUFFERED": "1"}  # fmt: skip


def wait_ready(url: str, proc: subprocess.Popen, timeout_s: float = READY_TIMEOUT_S) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with {proc.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except OSError:
            pass
        time.sleep(3)
    raise TimeoutError(f"vLLM not ready after {timeout_s} s")


def main() -> None:
    from huggingface_hub import snapshot_download

    from rvlm.config import load_config

    cfg = load_config()
    t0 = time.monotonic()
    hub = Path(snapshot_download(cfg.deploy.hf_repo, revision=HUB_REVISION,
                                 allow_patterns=["adapter/*"]))  # fmt: skip
    lora = adapter_dirs(cfg, hub)
    print(f"[launch] adapters checked: {sorted(lora)}", flush=True)
    proc = subprocess.Popen(vllm_command(cfg, lora), stdout=sys.stdout, stderr=sys.stderr)
    ready_s = wait_ready(f"http://127.0.0.1:{VLLM_PORT}", proc)
    print(f"[launch] vLLM ready in {ready_s:.0f} s ({time.monotonic() - t0:.0f} s since start)",
          flush=True)  # fmt: skip
    argv = [sys.executable, "-m", "rvlm.serving", "--host", "0.0.0.0", "--port", str(API_PORT)]
    api = subprocess.Popen(argv, env=api_env(cfg, dict(os.environ)))
    sys.exit(supervise({"vLLM": proc, "API": api}))


def supervise(procs: dict[str, subprocess.Popen], poll_s: float = POLL_S) -> int:
    """Wait until any process exits, stop the others, return a non-zero exit code.

    Before C31 the launcher exec'd into the API, so nothing watched vLLM: if vLLM died,
    /healthz stayed 200 and every request failed with a 502. Now the container exits
    with the failure, and Modal starts a fresh one for the next request.
    """
    stopping = False

    def stop(signum, _frame):
        nonlocal stopping
        stopping = True

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        while not stopping:
            for name, p in procs.items():
                if p.poll() is not None:
                    print(f"[launch] {name} exited with {p.returncode}; stopping the rest",
                          flush=True)  # fmt: skip
                    _stop_all(procs)
                    return p.returncode or 1
            time.sleep(poll_s)
        _stop_all(procs)
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous)


def _stop_all(procs: dict[str, subprocess.Popen], grace_s: float = 20.0) -> None:
    for p in procs.values():
        if p.poll() is None:
            p.terminate()
    deadline = time.monotonic() + grace_s
    for p in procs.values():
        try:
            p.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


if __name__ == "__main__":
    main()
