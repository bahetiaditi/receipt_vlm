"""In-process transformers backend for the ZeroGPU Space (C27).

Hugging Face stopped free Gradio and Docker Spaces on CPU hardware in July 2026 (they now
need a PRO plan); free accounts can still host Gradio Spaces on ZeroGPU, which lend a GPU
to a function for the duration of one call. vLLM and llama.cpp run as servers and do not
fit that model, so the Space runs the released merged model with transformers, in fp16
(the dtype vLLM served in C19/C25), one request at a time.
"""

from __future__ import annotations

from rvlm.infer.backends import HFBackend


class TransformersBackend(HFBackend):
    """The merged model at a pinned Hub revision, loaded on the CPU and then moved with
    ``.to(device)``: ZeroGPU's documentation asks for the model to be moved to cuda at
    import time, outside the GPU-decorated function."""

    def __init__(self, model_id: str, revision: str | None, dtype: str = "float16",
                 device: str = "cuda"):  # fmt: skip
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.model_id, self.revision, self.dtype = model_id, revision, dtype
        self.batch_size = 1
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=getattr(torch, dtype)
        ).eval()
        self.model.to(device)
        self.device = device

    def info(self) -> dict:
        return {"backend": "transformers", "model": self.model_id, "revision": self.revision,
                "dtype": self.dtype}  # fmt: skip
