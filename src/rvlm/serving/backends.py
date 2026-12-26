"""Which backend answers a request: model per format, free or constrained decoding.

Both real backends (vLLM on Modal, llama.cpp on the Space) speak the OpenAI chat API, so
one client class serves them (rvlm.infer.backends.OpenAIServerBackend, the same class the
evaluation used). Constrained decoding is the same call with ``response_format`` set to
the receipt JSON Schema (C16); vLLM and llama-server both accept it.

``ReplayBackend`` answers from recorded model outputs, keyed by the SHA-256 of the
uploaded image bytes, so the whole service runs offline with real outputs.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from rvlm.formats.json_schema import response_format
from rvlm.infer.backends import GenRequest, GenResult, OpenAIServerBackend
from rvlm.serving.settings import ServingSettings


class ReplayBackend:
    def __init__(self, outputs: dict[str, str], default: str | None = None):
        self.outputs, self.default = outputs, default
        self.calls: list[str] = []

    @classmethod
    def from_file(cls, path: Path) -> ReplayBackend:
        """A JSON object {image sha256: model output text}."""
        return cls(json.loads(Path(path).read_text()))

    def info(self) -> dict:
        return {"backend": "replay", "outputs": len(self.outputs)}

    def generate(self, requests: list[GenRequest]) -> list[GenResult]:
        out = []
        for r in requests:
            self.calls.append(r.key)
            text = self.outputs.get(r.key.split(":", 1)[0], self.default)
            err = None if text is not None else "replay: unknown image"
            n = len(text.split()) if text else None
            out.append(GenResult(r.key, text, None, n, 0.0, err))
        return out

    def ready(self) -> bool:
        return True


class Backends:
    """``get(fmt, constrained)`` -> a backend; ``ready()`` -> is the server reachable.

    ``local`` is a backend running in this process (transformers on the ZeroGPU Space,
    C27). It answers every request itself and has no constrained decoding."""

    def __init__(self, s: ServingSettings, api_key: str | None = None, replay=None,
                 local=None):  # fmt: skip
        self.s, self.api_key, self.replay, self.local = s, api_key, replay, local
        self._cache: dict = {}

    @property
    def supports_constrained(self) -> bool:
        return self.local is None

    def get(self, fmt: str, constrained: bool):
        if self.local is not None:
            if constrained:
                raise ValueError("this backend has no constrained decoding")
            return self.local
        if self.replay is not None:
            return self.replay
        key = (fmt, constrained)
        if key not in self._cache:
            extra = {"response_format": response_format()} if constrained else None
            self._cache[key] = OpenAIServerBackend(self.s.base_url, self.s.models[fmt],
                                                   concurrency=1, timeout_s=self.s.timeout_s,
                                                   api_key=self.api_key,
                                                   extra_body=extra)  # fmt: skip
        return self._cache[key]

    def ready(self) -> bool:
        if self.replay is not None or self.local is not None:
            return True
        req = urllib.request.Request(f"{self.s.base_url.rstrip('/')}/v1/models", headers=(
            {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}))  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except OSError:
            return False

    def describe(self) -> str:
        if self.local is not None:
            return f"local:{self.local.info().get('backend', 'local')}"
        return "replay" if self.replay is not None else self.s.base_url
