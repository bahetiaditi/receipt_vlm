"""C22 (Mac, no GPU): the API over real HTTP, replaying the model's real test outputs.

    pip install -r requirements-serve.txt
    python scripts/smoke_c22.py

Starts ``python -m rvlm.serving --replay ...`` as a separate process, where the replay
answers each CORD test image with what the served model (seed 1, R4, free decoding)
actually wrote for it in C19. Posts all 100 test images as multipart uploads and checks:

1. every response's status equals what the offline pipeline gives for the same output
   (decode, checks, routing with results/c17/rule_settings.json): 100 of 100;
2. /metrics counts the same: requests by status, one constrained retry per parse failure;
3. /metrics exposes every metric of REFERENCE 8.5.

Also reports the API's own latency (no model in the loop) and writes results/c22/smoke.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

PORT = 8765


def post_image(url: str, data: bytes, timeout: float = 60) -> tuple[int, dict, float]:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"r.jpg\""
            f"\r\nContent-Type: application/octet-stream\r\n\r\n").encode() + data + (
        f"\r\n--{boundary}--\r\n").encode()  # fmt: skip
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}"})  # fmt: skip
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.perf_counter() - t0


def expected_status(text: str | None, settings) -> str:
    from rvlm.formats.codecs import JsonCodec
    from rvlm.validate.layer import route, run_checks

    receipt = JsonCodec().decode(text).receipt if text is not None else None
    if receipt is None:
        return "failed"
    decision, _ = route(run_checks(receipt, settings.tolerances), settings.active)
    return "accepted" if decision == "auto" else "needs_review"


def main() -> int:
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.infer.report import load_rows
    from rvlm.serving.metrics import NAMES
    from rvlm.serving.settings import load_settings
    from rvlm.validate.layer import Settings

    cfg = load_config()
    s = load_settings()
    res = cfg.resolve(cfg.paths.results_dir)
    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("test",))  # fmt: skip
    recs = list(cord.iter_split("test", paths["test"]))
    outputs = {r["id"]: r["text"] for r in load_rows(res / "c19" / "preds_f_json_s1_r4.jsonl")}
    replay = {hashlib.sha256(r.image_bytes).hexdigest(): outputs[r.receipt_id] for r in recs}
    rules = Settings.load(cfg.resolve(cfg.rules.settings_file))
    limit = s.max_upload_mb * 1024 * 1024

    with tempfile.TemporaryDirectory() as tmp:
        rp = Path(tmp) / "replay.json"
        rp.write_text(json.dumps(replay))
        env = os.environ | {"PYTHONUNBUFFERED": "1"}
        env.pop(s.api_key_env, None)
        server = subprocess.Popen([sys.executable, "-m", "rvlm.serving", "--replay", str(rp),
                                   "--host", "127.0.0.1", "--port", str(PORT)], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)  # fmt: skip
        base = f"http://127.0.0.1:{PORT}"
        try:
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"{base}/healthz", timeout=2):
                        break
                except OSError:
                    time.sleep(0.5)
            else:
                print(server.stdout.read1().decode() if server.stdout else "")
                print("C22 SMOKE FAILED (server did not start)")
                return 1
            ready = json.loads(urllib.request.urlopen(f"{base}/readyz").read())
            print(f"server up: {ready}")
            got, lat, mismatches, counts = {}, [], [], {}
            for r in recs:
                want = ("rejected" if len(r.image_bytes) > limit
                        else expected_status(outputs[r.receipt_id], rules))  # fmt: skip
                code, body, dt = post_image(f"{base}/v1/extract", r.image_bytes)
                got[r.receipt_id] = body.get("status")
                lat.append(1000 * dt)
                counts[body.get("status")] = counts.get(body.get("status"), 0) + 1
                if body.get("status") != want:
                    mismatches.append((r.receipt_id, want, body.get("status"), code))
            metrics = urllib.request.urlopen(f"{base}/metrics").read().decode()
        finally:
            server.terminate()
            server.wait(timeout=10)

    def metric(line_start: str) -> float:
        for line in metrics.splitlines():
            if line.startswith(line_start):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    by_metrics = {st: metric(f'rvlm_requests_total{{format="json",status="{st}"}}')
                  for st in ("accepted", "needs_review", "failed")}  # fmt: skip
    retries = metric('rvlm_retries_total{kind="constrained"}')
    parse_fail = sum(expected_status(outputs[r.receipt_id], rules) == "failed" for r in recs)
    missing = [n for n in NAMES if f"# HELP {n.removesuffix('_total')}" not in metrics]
    lat.sort()
    summary = {"receipts": len(recs), "statuses": counts, "mismatches": mismatches,
               "metrics_requests": by_metrics, "constrained_retries": retries,
               "parse_failures_expected": parse_fail, "missing_metrics": missing,
               "api_latency_ms": {"p50": round(statistics.median(lat), 1),
                                  "p95": round(lat[int(0.95 * len(lat)) - 1], 1),
                                  "max": round(lat[-1], 1)}}  # fmt: skip
    out = res / "c22"
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"statuses: {counts}  (offline pipeline agrees on "
          f"{len(recs) - len(mismatches)}/{len(recs)})")  # fmt: skip
    for m in mismatches[:5]:
        print("  mismatch:", m)
    print(f"/metrics requests: {by_metrics}; constrained retries {retries} for {parse_fail} "
          f"parse failures; metrics missing: {missing or 'none'}")  # fmt: skip
    print(f"API latency with replay (no model): p50 {summary['api_latency_ms']['p50']} ms, "
          f"p95 {summary['api_latency_ms']['p95']} ms")  # fmt: skip
    ok = (not mismatches and not missing and retries == parse_fail
          and all(by_metrics[k] == counts.get(k, 0) for k in by_metrics))  # fmt: skip
    print("C22 SMOKE PASSED" if ok else "C22 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
