"""Locust scenarios for the extraction API (C26; REFERENCE 8.7).

Run by scripts/smoke_c26.py; by hand:

    RVLM_LOAD_IMAGES=data/c26/images RVLM_API_KEY=... RVLM_LOAD_FORMAT=json \
    python -m locust -f loadtest/locustfile.py --headless -u 4 -r 4 -t 120s \
        --host https://...modal.run

Closed loop: each simulated user sends one receipt, waits for the answer, then sends the
next (no think time), so N users means N receipts in flight and throughput is what the
server sustains at that concurrency. Images are photos already turned upright and resized
to the serving resolution (R4) on the Mac, so the test measures the server, not the
upload speed of a home connection. Every request is appended to RVLM_LOAD_LOG (JSON
lines: when it started and ended, HTTP code, status, retry, tokens, model time) and
smoke_c26.py computes the numbers from that file.

Environment:
    RVLM_LOAD_IMAGES  folder of .jpg files (required)
    RVLM_API_KEY      sent as X-API-Key
    RVLM_LOAD_FORMAT  json | toon | mix (mix: one request in four is TOON)
    RVLM_LOAD_LOG     JSON-lines log (default: no log)
    RVLM_LOAD_SEED    image order seed (default 0)

Standard library and Locust only: Locust patches sockets with gevent, so nothing from
rvlm is imported here.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import threading
import time
from pathlib import Path

from locust import HttpUser, events, task

TIMEOUT_S = 600
_lock = threading.Lock()
_ids = itertools.count()


def load_images(folder: str) -> list[tuple[str, bytes]]:
    paths = sorted(Path(folder).glob("*.jpg"))
    if not paths:
        raise SystemExit(f"no .jpg images in {folder!r} (RVLM_LOAD_IMAGES)")
    return [(p.stem, p.read_bytes()) for p in paths]


def pick_format(mode: str, n: int) -> str:
    if mode == "mix":
        return "toon" if n % 4 == 3 else "json"
    if mode not in ("json", "toon"):
        raise SystemExit(f"RVLM_LOAD_FORMAT must be json, toon or mix, not {mode!r}")
    return mode


def record(path: str | None, row: dict) -> None:
    if not path:
        return
    with _lock, open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


IMAGES: list[tuple[str, bytes]] = []


@events.init.add_listener
def _init(environment, **_):
    IMAGES.extend(load_images(os.environ.get("RVLM_LOAD_IMAGES", "")))


class ReceiptUser(HttpUser):
    """One client sending receipts back to back."""

    def on_start(self):
        self.n = next(_ids)
        seed = int(os.environ.get("RVLM_LOAD_SEED", "0"))
        self.order = list(range(len(IMAGES)))
        random.Random(seed * 1000 + self.n).shuffle(self.order)
        self.sent = 0
        self.mode = os.environ.get("RVLM_LOAD_FORMAT", "json")
        self.log = os.environ.get("RVLM_LOAD_LOG")
        key = os.environ.get("RVLM_API_KEY")
        self.headers = {"X-API-Key": key} if key else {}

    @task
    def extract(self):
        rid, data = IMAGES[self.order[self.sent % len(self.order)]]
        fmt = pick_format(self.mode, self.sent)
        self.sent += 1
        t0 = time.time()
        with self.client.post(
            "/v1/extract",
            files={"file": (f"{rid}.jpg", data, "image/jpeg")},
            data={"format": fmt},
            headers=self.headers,
            timeout=TIMEOUT_S,
            name=f"/v1/extract [{fmt}]",
            catch_response=True,
        ) as resp:
            try:
                body = resp.json()
            except ValueError:
                body = {}
            status = body.get("status")
            if resp.status_code != 200 or status not in ("accepted", "needs_review"):
                resp.failure(f"HTTP {resp.status_code} status {status}")
            usage = body.get("usage") or {}
            record(self.log, {"user": self.n, "id": rid, "format": fmt, "start": round(t0, 3),
                              "end": round(time.time(), 3), "http": resp.status_code,
                              "status": status, "retry": body.get("retry"),
                              "output_tokens": usage.get("output_tokens"),
                              "model_ms": usage.get("model_ms"),
                              "latency_ms": usage.get("latency_ms")})  # fmt: skip
