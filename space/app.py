"""Hugging Face Space entry point (C27): the receipt extractor on ZeroGPU.

Copied into the Space by scripts/smoke_c27.py together with src/rvlm, configs/ and the
C17 rule settings, so the Space runs the same extraction pipeline as the API (resize to
R4, validation layer, review routing). The model is the released merged model at a pinned
Hub revision, in fp16, through transformers (rvlm.serving.local).
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

try:  # present on ZeroGPU Spaces; locally a no-op stand-in
    import spaces
except ImportError:  # pragma: no cover - local runs only
    spaces = None

from rvlm.config import load_config  # noqa: E402
from rvlm.serving.app import build_service  # noqa: E402
from rvlm.serving.local import TransformersBackend  # noqa: E402
from rvlm.serving.settings import load_settings  # noqa: E402
from rvlm.serving.space import Stats, build_demo, make_handler  # noqa: E402

META = json.loads((HERE / "space.json").read_text())  # written by smoke_c27.py
GPU_SECONDS = 30  # what each call reserves from the visitor's ZeroGPU allowance

cfg = load_config()
settings = load_settings(env={
    "RVLM_MODELS": json.dumps({"json": META["model_repo"], "toon": None}),
    "RVLM_CONSTRAINED": "false", "RVLM_RETRY_CONSTRAINED": "false",
})  # fmt: skip
device = os.environ.get("RVLM_DEVICE", "cuda")
backend = TransformersBackend(META["model_repo"], META["revision"], "float16", device)
service = build_service(cfg, settings, local=backend)
stats = Stats()
gpu = spaces.GPU(duration=GPU_SECONDS) if spaces is not None else None
handle = make_handler(service, stats, gpu)

examples = sorted(str(p) for p in (HERE / "examples").iterdir() if p.suffix in (".jpg", ".png"))
video = HERE / "demo.mp4"
demo = build_demo(handle, stats, (HERE / "about.md").read_text(), examples,
                  str(video) if video.exists() else None)  # fmt: skip

if __name__ == "__main__":
    demo.launch()
