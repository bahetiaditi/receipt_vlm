"""Generation backends behind one interface, so every experiment runs the same way.

- ``OpenAIServerBackend``: any OpenAI-compatible chat endpoint. On Kaggle this is a
  vLLM server running in its own virtualenv (vLLM pins its own torch and an older
  transformers, which would break the training environment if installed alongside).
  The same class later talks to the Modal deployment and to llama.cpp, so evaluation
  and serving share one client.
- ``HFBackend``: plain transformers batched generation in fp16, the fallback if vLLM
  cannot run on the T4, and a parity check for it.
- ``MockBackend``: canned outputs for tests and the API's offline mode.

Images are resized on the client to exactly the size the Qwen processor would choose
under ``max_pixels`` (``rvlm.vision.tokens.smart_resize``). The server then has nothing
left to resize, so the visual-token budget is identical on every backend and does not
depend on per-request processor options that differ between servers.
"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from PIL import Image

from rvlm.vision.tokens import VisionSpec, smart_resize


@dataclass
class GenRequest:
    key: str  # cache key, also used to match results to requests
    image: Image.Image | None = field(repr=False)  # None = text-only request (B2)
    prompt: str = ""
    max_new_tokens: int = 1024


@dataclass
class GenResult:
    key: str
    text: str | None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float | None = None
    error: str | None = None


def fit_image(image: Image.Image, spec: VisionSpec) -> Image.Image:
    """Resize to the exact (h, w) the processor would produce for this pixel budget."""
    image = image.convert("RGB")
    h, w = smart_resize(image.height, image.width, spec.factor, spec.min_pixels, spec.max_pixels)
    if (h, w) == (image.height, image.width):
        return image
    return image.resize((w, h), Image.Resampling.BICUBIC)


def to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")  # lossless: the model sees exactly the resized pixels
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class MockBackend:
    """Returns ``responses[key]`` (or a callable's result) for each request."""

    def __init__(self, responses: dict | None = None, fn=None, name: str = "mock"):
        self.responses, self.fn, self.name = responses or {}, fn, name
        self.calls = 0

    def info(self) -> dict:
        return {"backend": self.name}

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        out = []
        for r in requests:
            self.calls += 1
            try:
                text = self.fn(r) if self.fn else self.responses[r.key]
                out.append(GenResult(r.key, text, 0, len(text.split()), 0.0))
            except Exception as exc:  # a failing request must not stop the batch
                out.append(GenResult(r.key, None, error=f"{type(exc).__name__}: {exc}"))
        return out


class OpenAIServerBackend:
    def __init__(self, base_url: str, model: str, concurrency: int = 8, timeout_s: float = 300,
                 api_key: str | None = None, extra_body: dict | None = None):  # fmt: skip
        self.base_url = base_url.rstrip("/")
        self.model, self.concurrency, self.timeout_s = model, concurrency, timeout_s
        self.api_key, self.extra_body = api_key, extra_body or {}

    def info(self) -> dict:
        return {"backend": "openai-server", "base_url": self.base_url, "model": self.model}

    def payload(self, r: GenRequest) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": (
                [] if r.image is None else
                [{"type": "image_url", "image_url": {"url": to_data_url(r.image)}}]
            ) + [{"type": "text", "text": r.prompt}]}],
            "temperature": 0.0,
            "max_tokens": r.max_new_tokens,
            **self.extra_body,
        }  # fmt: skip

    def _one(self, r: GenRequest) -> GenResult:
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(self.payload(r)).encode("utf-8"),
            headers={"Content-Type": "application/json"}
            | ({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return GenResult(r.key, None, error=f"{type(exc).__name__}: {exc}")
        latency = time.perf_counter() - start
        try:
            text = body["choices"][0]["message"]["content"]
            usage = body.get("usage") or {}
            return GenResult(r.key, text, usage.get("prompt_tokens"),
                             usage.get("completion_tokens"), round(latency, 3))  # fmt: skip
        except (KeyError, IndexError, TypeError) as exc:
            return GenResult(r.key, None, error=f"bad response: {exc}: {str(body)[:300]}")

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        # The server batches concurrent requests itself (continuous batching).
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(self._one, requests))

    def wait_until_ready(self, timeout_s: float = 900, poll_s: float = 5) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=10) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(poll_s)
        return False


class HFBackend:
    """transformers batched greedy generation in fp16 (no quantization: faster than 4-bit)."""

    def __init__(self, model_id: str, batch_size: int = 4, dtype: str = "float16", device: int = 0):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.model_id, self.batch_size = model_id, batch_size
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"  # decoder-only batching
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=getattr(torch, dtype), device_map={"": device}
        ).eval()
        self.device = device

    def info(self) -> dict:
        return {"backend": "hf", "model": self.model_id, "batch_size": self.batch_size}

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        out = []
        for i in range(0, len(requests), self.batch_size):
            out.extend(self._batch(requests[i : i + self.batch_size]))
        return out

    def _batch(self, batch: list[GenRequest]) -> list[GenResult]:
        if any(r.image is None for r in batch):
            raise ValueError("HFBackend handles image requests only; run text-only on vLLM")
        torch = self.torch
        msgs = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r.prompt}]}]
            for r in batch
        ]
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in msgs]  # fmt: skip
        inputs = self.processor(text=texts, images=[r.image for r in batch], padding=True,
                                return_tensors="pt").to(self.model.device)  # fmt: skip
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda *_: None)
        sync(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            gen = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=max(r.max_new_tokens for r in batch)
            )
        sync(self.device)
        latency = (time.perf_counter() - start) / len(batch)
        n_in = inputs["input_ids"].shape[1]
        mask = inputs["attention_mask"]
        results = []
        pad_id = self.processor.tokenizer.pad_token_id
        for j, r in enumerate(batch):
            new = gen[j, n_in:]
            new = new[new != pad_id]
            text = self.processor.batch_decode(new.unsqueeze(0), skip_special_tokens=True)[0]
            results.append(GenResult(r.key, text, int(mask[j].sum()), int(new.shape[0]),
                                     round(latency, 3)))  # fmt: skip
        return results
