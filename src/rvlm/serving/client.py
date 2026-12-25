"""A minimal client for the API (standard library only, so any image can run it)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid


def post_image(base_url: str, data: bytes, fields: dict | None = None, timeout: float = 120,
               api_key: str | None = None) -> tuple[int, dict, float]:  # fmt: skip
    """POST one image to /v1/extract; returns (HTTP status, JSON body, seconds)."""
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in (fields or {}).items()]  # fmt: skip
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                 f'filename="receipt"\r\nContent-Type: application/octet-stream\r\n\r\n'
                 .encode() + data + b"\r\n")  # fmt: skip
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["X-API-Key"] = api_key
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/extract", data=body, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw), time.perf_counter() - t0
        except json.JSONDecodeError:
            return e.code, {"detail": raw[:200].decode(errors="replace")}, time.perf_counter() - t0
