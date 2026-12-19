"""Prediction cache: nothing is generated twice, and interrupted runs resume.

One SQLite file (stdlib, safe to copy between Kaggle sessions as a Dataset). The key
covers everything that can change a generation: model and its version, backend,
prompt text, image bytes after resizing, pixel budget and token limit. Changing any of
them is a cache miss, so stale outputs can never be scored by accident.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from rvlm.infer.backends import GenResult


def sha(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def cache_key(model: str, backend: str, prompt: str, image_sha: str, max_pixels: int,
              max_new_tokens: int) -> str:  # fmt: skip
    parts = {"model": model, "backend": backend, "prompt": sha(prompt), "image": image_sha,
             "max_pixels": max_pixels, "max_new_tokens": max_new_tokens}  # fmt: skip
    return sha(json.dumps(parts, sort_keys=True))[:32]


class PredictionCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS preds (key TEXT PRIMARY KEY, text TEXT, prompt_tokens INT,"
            " output_tokens INT, latency_s REAL, created REAL, meta TEXT)"
        )
        self.db.commit()

    def get(self, key: str) -> GenResult | None:
        row = self.db.execute(
            "SELECT text, prompt_tokens, output_tokens, latency_s FROM preds WHERE key = ?", (key,)
        ).fetchone()
        return GenResult(key, *row) if row else None

    def put_many(self, results: list[GenResult], meta: dict | None = None) -> int:
        """Store successful results only; failures are retried next run."""
        ok = [r for r in results if r.text is not None and r.error is None]
        self.db.executemany(
            "INSERT OR REPLACE INTO preds VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(r.key, r.text, r.prompt_tokens, r.output_tokens, r.latency_s, time.time(),
              json.dumps(meta or {})) for r in ok],
        )  # fmt: skip
        self.db.commit()
        return len(ok)

    def __len__(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM preds").fetchone()[0]

    def close(self) -> None:
        self.db.close()
