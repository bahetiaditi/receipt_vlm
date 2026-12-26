"""C26: load-test scenarios, the numbers computed from Locust's request log, and costs.

REFERENCE 8.7: Locust against the GPU endpoint at 1, 4, 16 and 32 concurrent users, each
once with the JSON adapter and once with TOON. Per scenario: throughput (receipts per
second), p50 and p95 latency, error rate and cost per 1,000 receipts, the cost computed
from the measured throughput and Modal's per-second prices (REFERENCE 9: never estimated
by hand).

How a scenario is measured: all N users start at once and send receipts back to back for
``run_s`` seconds; the first ``warmup_s`` seconds are dropped (users starting, the batch
filling). Latency is over the requests that started inside the window [warmup_s, run_s]
(Locust lets requests in flight at the end finish, so none is cut off); throughput is
the requests that finished inside the window divided by its length.
"""

from __future__ import annotations

import io
import json
import math
import statistics
from pathlib import Path

from PIL import Image, ImageOps

USERS = (1, 4, 16, 32)
FORMATS = ("json", "toon")
RUN_S, WARMUP_S = 120, 20
OK = ("accepted", "needs_review")

# https://modal.com/pricing, read 2026-12-26 (per second, USD).
PRICES = {"source": "https://modal.com/pricing", "read": "2026-12-26",
          "gpu_t4_per_s": 0.000150, "gpu_l4_per_s": 0.000206,
          "cpu_core_per_s": 0.0000131, "memory_gib_per_s": 0.00000222}  # fmt: skip
# The container asks Modal for no CPU or memory of its own, so Modal bills what it uses;
# the client cannot see that. Assumed for the "with host" figure; the bill is the check.
HOST_ASSUMED = {"cpu_cores": 2.0, "memory_gib": 12.0}


def scenarios(users=USERS, formats=FORMATS) -> list[dict]:
    """JSON and TOON alternate at each concurrency, so slow drift hits both alike."""
    return [{"name": f"{f}_u{u}", "users": u, "format": f} for u in users for f in formats]


def prepare_image(data: bytes, spec, quality: int = 95) -> bytes:
    """Upright (EXIF), resized exactly as the API would (R4), JPEG: what the model sees.

    The API's own resize is then a no-op (same target size), so the only difference from
    sending the original photo is JPEG re-encoding at quality 95.
    """
    from rvlm.infer.backends import fit_image

    with Image.open(io.BytesIO(data)) as im:
        img = fit_image(ImageOps.exif_transpose(im).convert("RGB"), spec)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def prepare_images(records, spec, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for r in records:
        p = out / f"{r.receipt_id}.jpg"
        if not p.exists():
            p.write_bytes(prepare_image(r.image_bytes, spec))
        paths.append(p)
    return paths


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pct(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); None for no data."""
    if not xs:
        return None
    s = sorted(xs)
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))
    return s[k]


def summarise(rows: list[dict], run_s: float = RUN_S, warmup_s: float = WARMUP_S) -> dict:
    """The scenario's numbers from the request log (see the module docstring)."""
    if not rows:
        return {
            "requests": 0,
            "window_requests": 0,
            "window_completed": 0,
            "window_ok": 0,
            "throughput_rps": 0.0,
            "error_rate": None,
            "outcomes": {},
        }
    t0 = min(r["start"] for r in rows)
    lo, hi = t0 + warmup_s, t0 + run_s
    started = [r for r in rows if lo <= r["start"] < hi]
    done = [r for r in rows if lo <= r["end"] < hi]
    ok = [r for r in started if r["http"] == 200 and r["status"] in OK]
    lat = [r["end"] - r["start"] for r in ok]
    model = [r["model_ms"] / 1000 for r in ok if r.get("model_ms")]
    toks = [r["output_tokens"] for r in ok if r.get("output_tokens")]
    errors = len(started) - len(ok)
    codes: dict[str, int] = {}
    for r in started:
        k = str(r["http"]) if r["http"] != 200 else str(r["status"])
        codes[k] = codes.get(k, 0) + 1
    r3 = lambda x: None if x is None else round(x, 3)  # noqa: E731
    return {
        "requests": len(rows), "window_s": run_s - warmup_s,
        "window_requests": len(started), "window_completed": len(done), "window_ok": len(ok),
        "throughput_rps": round(sum(r["http"] == 200 for r in done) / (run_s - warmup_s), 4),
        "p50_s": r3(pct(lat, 50)), "p95_s": r3(pct(lat, 95)), "p99_s": r3(pct(lat, 99)),
        "mean_s": r3(statistics.fmean(lat)) if lat else None,
        "model_p50_s": r3(pct(model, 50)),
        "error_rate": round(errors / len(started), 4) if started else None,
        "outcomes": dict(sorted(codes.items())),
        "retries": sum(bool(r.get("retry")) for r in started),
        "output_tokens_mean": round(statistics.fmean(toks), 1) if toks else None,
    }  # fmt: skip


def price_per_s(gpu: str = "t4", host: dict | None = None) -> float:
    p = PRICES[f"gpu_{gpu}_per_s"]
    if host:
        p += host["cpu_cores"] * PRICES["cpu_core_per_s"]
        p += host["memory_gib"] * PRICES["memory_gib_per_s"]
    return p


def cost_per_1000(rps: float, gpu: str = "t4") -> dict:
    """USD per 1,000 receipts at the measured throughput, one container fully busy."""
    if rps <= 0:
        return {"gpu_only": None, "with_host_assumed": None}
    secs = 1000 / rps
    return {"gpu_only": round(secs * price_per_s(gpu), 4),
            "with_host_assumed": round(secs * price_per_s(gpu, HOST_ASSUMED), 4)}  # fmt: skip


def compare_formats(per: dict[str, dict]) -> list[dict]:
    """TOON against JSON at each concurrency (claim 2's practical side; reported only)."""
    out = []
    for u in sorted({int(k.split("_u")[1]) for k in per}):
        j, t = per.get(f"json_u{u}"), per.get(f"toon_u{u}")
        if not (j and t):
            continue
        ratio = lambda a, b: round(a / b, 3) if a and b else None  # noqa: E731
        out.append({"users": u,
                    "p50_toon_over_json": ratio(t["p50_s"], j["p50_s"]),
                    "throughput_toon_over_json": ratio(t["throughput_rps"], j["throughput_rps"]),
                    "tokens_toon_over_json": ratio(t["output_tokens_mean"],
                                                   j["output_tokens_mean"])})  # fmt: skip
    return out


def prometheus_config(host: str, interval_s: int = 5) -> str:
    """Scrape the live endpoint's /metrics over HTTPS (the Modal URL's host)."""
    return (
        "# Written by scripts/smoke_c26.py monitor up: scrape the live Modal endpoint.\n"
        f"global:\n  scrape_interval: {interval_s}s\n  evaluation_interval: {interval_s}s\n"
        "scrape_configs:\n  - job_name: rvlm-modal\n    scheme: https\n"
        f"    metrics_path: /metrics\n    scrape_timeout: {interval_s}s\n"
        f'    static_configs:\n      - targets: ["{host}"]\n'
    )


def app_state(listing_json: str, app_name: str) -> str | None:
    """The state of the newest app called ``app_name`` in ``modal app list --json``.

    Modal 1.7 writes one object per app with snake_case keys (app_id, description, state,
    tasks, created_at, stopped_at); the table headers ("Description", ...) also work.
    """
    try:
        rows = json.loads(listing_json)
    except json.JSONDecodeError:
        return None
    if isinstance(rows, dict):
        rows = rows.get("apps") or rows.get("rows") or []
    pick = lambda r, k: r.get(k, r.get(k.replace("_", " ").capitalize()))  # noqa: E731
    mine = [r for r in rows if isinstance(r, dict) and pick(r, "description") == app_name]
    if not mine:
        return None
    mine.sort(key=lambda r: str(pick(r, "created_at") or ""), reverse=True)
    return str(pick(mine[0], "state") or "").strip().lower() or None
