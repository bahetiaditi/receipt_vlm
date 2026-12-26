"""Modal GPU deployment (C25): vLLM with the JSON and TOON adapters, the API in front.

    RVLM_API_KEY=... modal deploy deploy/modal_app.py      (scripts/smoke_c25.py does this)
    modal app stop receipt-vlm                            (C26, after the video)

One container: vLLM on port 8000 inside it, the FastAPI service (rvlm.serving) on port
8080, which Modal exposes over HTTPS (rvlm.deploy.modal_launch). The image mirrors
deploy/docker/api.Dockerfile for the API (both locks, PYTHONPATH=/app/src) and keeps
vLLM in its own virtualenv, as on Kaggle, because it pins its own torch and transformers.

Cost controls: one T4 at most (max_containers=1), no warm container (min_containers=0),
stops after 5 idle minutes (scaledown_window). Per-second billing, so an idle deployment
costs nothing. /v1/extract needs X-API-Key (the key is read from the deploying shell's
RVLM_API_KEY); /healthz, /readyz and /metrics are open.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "receipt-vlm"
GPU = "T4"  # the GPU the C19 numbers were measured on (Kaggle T4, fp16)
VLLM_VERSION = "0.35.0"
UV_VERSION = "0.14.0"
REPO = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .run_commands(
        f"pip install uv=={UV_VERSION}",
        'uv venv /opt/vllm --python "$(command -v python)"',
        f"uv pip install --python /opt/vllm/bin/python vllm=={VLLM_VERSION}",
    )
    .uv_pip_install(
        requirements=[str(REPO / "requirements.txt"), str(REPO / "requirements-serve.txt")]
    )  # fmt: skip
    .env({"PYTHONPATH": "/app/src", "HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO / "configs", "/app/configs")
    .add_local_file(
        REPO / "results" / "c17" / "rule_settings.json", "/app/results/c17/rule_settings.json"
    )  # fmt: skip
    .add_local_dir(REPO / "src", "/app/src", ignore=["**/__pycache__", "**/*.pyc"])
)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("rvlm-hf-cache", create_if_missing=True)
adapters = modal.Volume.from_name("rvlm-adapters", create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=600, scaledown_window=300, min_containers=0,
              max_containers=1, volumes={"/cache": hf_cache, "/adapters": adapters},
              secrets=[modal.Secret.from_local_environ(["RVLM_API_KEY"])])  # fmt: skip
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8080, startup_timeout=1500)
def serve():
    subprocess.Popen([sys.executable, "-m", "rvlm.deploy.modal_launch"], cwd="/app",
                     env=dict(os.environ))  # fmt: skip
