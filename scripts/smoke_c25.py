"""C25 smoke (Mac): deploy to Modal and check the live endpoint against C19.

    pip install -r requirements-modal.txt && modal setup      (once)
    python scripts/smoke_c25.py [--toon-adapter PATH] [--skip-deploy]

1. Finds the F-TOON seed 0 adapter on this Mac (a folder or adapter_f_toon_s0.zip under
   ~/Downloads, ../adapters or data/adapters, or --toon-adapter), checks its hash against
   the C12 training log and uploads it to the Modal volume rvlm-adapters.
2. Makes an API key (data/modal_api_key.txt, git-ignored) and runs `modal deploy
   deploy/modal_app.py` with it. The first deploy builds the image on Modal (~10 min).
3. Waits for /readyz: the first request starts a T4 container, downloads the base model
   into the rvlm-hf-cache volume and loads vLLM (cold start, recorded).
4. Checks that /v1/extract refuses a request without the key.
5. Golden set: the 100 CORD test receipts through the live API (JSON, free decoding, R4,
   8 at a time): the serving condition of C19's f_json_s1_r4 (F1 0.8023), served the same
   way (base model + LoRA on vLLM 0.35, fp16, T4).
   Rule fixed before running: on the receipts whose photos carry no EXIF rotation (the
   API turns those upright; C19 used the stored pixels), live F1 is within 1.0 point of
   C19's F1 on the same receipts. Also reported: all 100, identical receipts, retries,
   a paired bootstrap, latency.
6. TOON: 20 test receipts with format=toon through the TOON adapter (reported, plus a
   functional check: every one answered with a receipt); one constrained JSON request.

Writes results/c25/. The deployment stays up but costs nothing idle: it scales to zero
after 5 minutes. C26 runs the load test against it and then stops it
(modal app stop receipt-vlm). Modal cost of this run: a T4 for roughly 15 minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

APP_NAME, FUNCTION = "receipt-vlm", "serve"  # deploy/modal_app.py
TOON_TAG, TOON_SHA = "f_toon_s0", "17cd73cecb793fcb"  # rvlm.deploy.modal_launch
MAX_DIFF_POINTS = 1.0
WORKERS = 8
READY_TIMEOUT_S = 1800
N_TOON = 20


def exif_rotated(data: bytes) -> bool:
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return im.getexif().get(0x0112, 1) not in (1, None)


def get_json(url: str, timeout: float = 120) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except json.JSONDecodeError:
            return e.code, {}


def wait_ready(base: str, timeout_s: float = READY_TIMEOUT_S) -> float:
    """The first request starts the container; Modal holds requests while it boots."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            code, body = get_json(f"{base}/readyz", timeout=180)
            if code == 200 and body.get("ready"):
                return time.monotonic() - t0
            print(f"  not ready yet ({code}) after {time.monotonic() - t0:.0f} s", flush=True)
        except OSError as exc:
            print(f"  waiting ({type(exc).__name__}) after {time.monotonic() - t0:.0f} s",
                  flush=True)  # fmt: skip
        time.sleep(10)
    raise TimeoutError(f"{base} not ready after {timeout_s} s")


def f1_of(rows: list[dict]) -> float:
    from rvlm.eval.stats import micro_f1

    return round(micro_f1(rows), 4)


def main(argv: list[str] | None = None) -> int:
    import modal

    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.deploy.merge import find_adapter
    from rvlm.eval.score import score_receipt
    from rvlm.eval.stats import paired_bootstrap
    from rvlm.formats.codecs import JsonCodec
    from rvlm.infer.report import load_rows
    from rvlm.serving.client import post_image

    ap = argparse.ArgumentParser()
    ap.add_argument("--toon-adapter", type=Path, help="folder or zip of the F-TOON s0 adapter")
    ap.add_argument("--skip-deploy", action="store_true", help="use the running deployment")
    args = ap.parse_args(argv)

    cfg = load_config()
    root = cfg.resolve(".")
    data, res = cfg.resolve(cfg.paths.data_dir), cfg.resolve(cfg.paths.results_dir)
    out = res / "c25"
    out.mkdir(parents=True, exist_ok=True)
    print(f"modal {modal.__version__}")
    t_start = time.monotonic()

    key_file = data / "modal_api_key.txt"
    if not key_file.exists():
        key_file.parent.mkdir(parents=True, exist_ok=True)
        key_file.write_text(secrets.token_urlsafe(32))
    key = key_file.read_text().strip()

    if not args.skip_deploy:
        roots = [Path.home() / "Downloads", root.parent / "adapters", data / "adapters"]
        if args.toon_adapter:
            roots = [args.toon_adapter]
        toon_dir = find_adapter(roots, TOON_TAG, TOON_SHA, unzip_to=data / "adapters")
        print(f"TOON adapter {TOON_SHA}: {toon_dir}")
        vol = modal.Volume.from_name("rvlm-adapters", create_if_missing=True)
        with vol.batch_upload(force=True) as batch:
            batch.put_directory(str(toon_dir), f"/{TOON_TAG}")
        print("uploaded to volume rvlm-adapters", flush=True)
        subprocess.run([sys.executable, "-m", "modal", "deploy",
                        str(root / "deploy" / "modal_app.py")],
                       env=os.environ | {"RVLM_API_KEY": key}, check=True)  # fmt: skip

    base = modal.Function.from_name(APP_NAME, FUNCTION).get_web_url().rstrip("/")
    print(f"endpoint {base}", flush=True)
    cold_s = wait_ready(base)
    print(f"ready after {cold_s:.0f} s", flush=True)

    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, data / "hf_cache", splits=("test",))
    recs = list(cord.iter_split("test", paths["test"]))
    golds = {r.receipt_id: r.label for r in recs}
    rotated = sorted(r.receipt_id for r in recs if exif_rotated(r.image_bytes))
    min_sim = cfg.eval.item_match_min_name_sim

    code, body, _ = post_image(base, recs[0].image_bytes, {"format": "json"}, timeout=300)
    no_key = code
    print(f"without the key: HTTP {no_key}")

    def ask(rec, fields):
        code, body, dt = post_image(base, rec.image_bytes, fields, timeout=600, api_key=key)
        return rec.receipt_id, code, body, dt

    def run(records, fields) -> list[dict]:
        rows = []
        with ThreadPoolExecutor(WORKERS) as pool:
            for rid, code, body, dt in pool.map(lambda r: ask(r, fields), records):
                s = score_receipt(body.get("receipt"), golds[rid], min_sim)
                rows.append({"id": rid, "http": code, "status": body.get("status"),
                             "retry": body.get("retry"), "receipt": body.get("receipt"),
                             "usage": body.get("usage"), "seconds": round(dt, 3),
                             "tp": s.counts.tp, "fp": s.counts.fp, "fn": s.counts.fn,
                             "exact": s.exact, "parsed": s.parsed})  # fmt: skip
        return rows

    t0 = time.monotonic()
    live = run(recs, {"format": "json"})
    wall = time.monotonic() - t0
    c19 = {r["id"]: r for r in load_rows(res / "c19" / "preds_f_json_s1_r4.jsonl")}
    c19_f1 = json.loads((res / "c19" / "f_json_s1_r4.json").read_text())["f1"]
    upright = [r for r in live if r["id"] not in rotated]
    live_up, c19_up = f1_of(upright), f1_of([c19[r["id"]] for r in upright])
    diff = round(100 * (live_up - c19_up), 2)
    boot = paired_bootstrap([c19[r["id"]] for r in upright], upright)
    same = sum(r["receipt"] == JsonCodec().decode(c19[r["id"]]["text"]).receipt for r in upright)
    secs = sorted(r["seconds"] for r in live)
    lat = {"p50_s": round(statistics.median(secs), 2),
           "p95_s": round(secs[int(0.95 * (len(secs) - 1))], 2),
           "model_ms_p50": statistics.median(r["usage"]["model_ms"] for r in live if r["usage"]),
           "wall_s_100": round(wall, 1), "workers": WORKERS}  # fmt: skip

    toon = run(recs[:N_TOON], {"format": "toon"})
    c19_toon = {r["id"]: r for r in load_rows(res / "c19" / "preds_f_toon_s0.jsonl")}
    code_cd, body_cd, _ = post_image(base, recs[0].image_bytes,
                                     {"format": "json", "constrained": "true"},
                                     timeout=600, api_key=key)  # fmt: skip
    metrics_text = urllib.request.urlopen(f"{base}/metrics", timeout=60).read().decode()
    served = sum(float(line.split()[-1]) for line in metrics_text.splitlines()
                 if line.startswith("rvlm_requests_total{"))  # fmt: skip

    for name, rows in (("json", live), ("toon", toon)):
        with (out / f"preds_live_{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    checks = {
        "refuses_without_key": no_key == 401,
        "json_all_http_200": all(r["http"] == 200 for r in live),
        "json_within_rule": abs(diff) <= MAX_DIFF_POINTS,
        "toon_all_answered": all(r["http"] == 200 and r["receipt"] for r in toon),
        "constrained_ok": code_cd == 200 and body_cd.get("receipt") is not None,
    }
    summary = {
        "endpoint": base, "gpu": "T4", "modal": modal.__version__, "cold_start_s": round(cold_s),
        "golden_set": "CORD test (100), JSON, free decoding, R4",
        "c19_f1_all": c19_f1, "live_f1_all": f1_of(live),
        "exif_rotated": rotated, "upright": len(upright),
        "c19_f1_upright": c19_up, "live_f1_upright": live_up, "diff_points": diff,
        "max_diff_points": MAX_DIFF_POINTS, "bootstrap_live_minus_c19": boot,
        "identical_receipts": same,
        "exact_live": round(sum(r["exact"] for r in live) / len(live), 4),
        "statuses": {s: sum(r["status"] == s for r in live) for s in {r["status"] for r in live}},
        "retries": sum(bool(r["retry"]) for r in live), "latency": lat,
        "toon": {"n": len(toon), "f1_live": f1_of(toon),
                 "f1_c19_r2_same_receipts": f1_of([c19_toon[r["id"]] for r in toon]),
                 "json_fallbacks": sum(r["retry"] == "json_fallback" for r in toon)},
        "constrained": {"http": code_cd, "status": body_cd.get("status")},
        "requests_counted_by_metrics": served, "checks": checks,
        "minutes": round((time.monotonic() - t_start) / 60, 1),
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n==== C25: live Modal endpoint ({summary['gpu']}) vs C19 on CORD test ====")
    print(
        f"  cold start {summary['cold_start_s']} s; EXIF-rotated photos: {len(rotated)} {rotated}"
    )
    print(f"  upright {len(upright)}: live F1 {live_up}  C19 {c19_up}  diff {diff:+.2f} points "
          f"(rule: within {MAX_DIFF_POINTS}); bootstrap {boot}")  # fmt: skip
    print(
        f"  all 100: live F1 {summary['live_f1_all']}  C19 {c19_f1}; identical receipts "
        f"{same}/{len(upright)}; retries {summary['retries']}; statuses {summary['statuses']}"
    )
    print(
        f"  latency p50 {lat['p50_s']} s  p95 {lat['p95_s']} s  (8 at a time); "
        f"model p50 {lat['model_ms_p50']} ms; 100 receipts in {lat['wall_s_100']} s"
    )
    print(
        f"  TOON {N_TOON}: F1 {summary['toon']['f1_live']} (C19 at R2, same receipts "
        f"{summary['toon']['f1_c19_r2_same_receipts']}); JSON fallbacks "
        f"{summary['toon']['json_fallbacks']}"
    )
    print(
        f"  constrained: {summary['constrained']}; without key: HTTP {no_key}; "
        f"/metrics counted {served:.0f} requests"
    )
    print(f"  checks: {checks}")
    print(
        "The deployment scales to zero after 5 idle minutes; C26 stops it "
        "(modal app stop receipt-vlm)."
    )
    ok = all(checks.values())
    print("C25 SMOKE PASSED" if ok else "C25 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
