"""C26 (Mac): load tests against the live Modal endpoint, the monitoring stack, the demo
for the video, and stopping the GPU app.

    pip install -r requirements-load.txt                 (once; Locust)
    python scripts/smoke_c26.py monitor up               Prometheus + Grafana (Docker)
    python scripts/smoke_c26.py measure                  the 8 Locust scenarios (~25 min)
    python scripts/smoke_c26.py demo [--pick review]     one receipt, printed for the video
    python scripts/smoke_c26.py video [--minutes 5]      steady traffic + Locust's web UI
    python scripts/smoke_c26.py monitor down             saves the Prometheus series, stops
    python scripts/smoke_c26.py stop                     modal app stop receipt-vlm, verified

measure (REFERENCE 8.7): 1, 4, 16 and 32 users, each once as JSON and once as TOON, 120 s
each with the first 20 s dropped (rvlm.deploy.loadtest). The 100 CORD test photos are
turned upright and resized to R4 on the Mac first, so the numbers are the server's, not
the home upload's. Reported per scenario: throughput, p50/p95/p99 latency, model time,
error rate, output tokens, cost per 1,000 receipts (measured throughput x Modal's
per-second T4 price; also with an assumed 2 cores and 12 GiB, which the Modal bill
checks). No pass/fail threshold on the numbers: they are measurements. Expectation
written down before the run: TOON is not faster, because the trained model writes TOON
3.8% longer than JSON (C12). Checks: every scenario completed requests in its window,
and no request was refused for the key.

The endpoint costs money only while a container runs; monitor up keeps it running
(every scrape is a request), so monitor down as soon as the recording is done, then stop.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

APP_NAME, FUNCTION = "receipt-vlm", "serve"  # deploy/modal_app.py
COMPOSE = "deploy/compose/docker-compose.modal.yml"
GRAFANA, PROMETHEUS, LOCUST_UI = "http://localhost:3000", "http://localhost:9090", 8089
READY_TIMEOUT_S = 1800
B, DIM, GRN, YEL, RED, END = "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[31m", "\033[0m"


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def get(url: str, timeout: float = 60) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def wait_ready(base: str, timeout_s: float = READY_TIMEOUT_S) -> float:
    """The first request wakes the container; Modal holds it while vLLM loads (~4 min)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            code, body = get(f"{base}/readyz", timeout=180)
            if code == 200 and json.loads(body or b"{}").get("ready"):
                return time.monotonic() - t0
            print(f"  not ready yet (HTTP {code}) after {time.monotonic() - t0:.0f} s", flush=True)
        except OSError as exc:
            print(f"  waiting ({type(exc).__name__}) after {time.monotonic() - t0:.0f} s",
                  flush=True)  # fmt: skip
        time.sleep(10)
    raise TimeoutError(f"{base} not ready after {timeout_s} s")


def endpoint(args) -> str:
    if args.url:
        return args.url.rstrip("/")
    import modal

    return modal.Function.from_name(APP_NAME, FUNCTION).get_web_url().rstrip("/")


def api_key(data: Path) -> str:
    f = data / "modal_api_key.txt"
    if not f.exists():
        raise SystemExit(f"{f} missing: it is written by scripts/smoke_c25.py at deploy time")
    return f.read_text().strip()


def cord_test(cfg):
    from rvlm.data import cord

    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("test",))  # fmt: skip
    return list(cord.iter_split("test", paths["test"]))


def run_locust(
    root: Path,
    base: str,
    key: str,
    images: Path,
    users: int,
    fmt: str,
    log: Path,
    run_s: float,
    csv: Path | None = None,
    web: bool = False,
) -> int:
    env = os.environ | {"RVLM_LOAD_IMAGES": str(images), "RVLM_API_KEY": key,
                        "RVLM_LOAD_FORMAT": fmt, "RVLM_LOAD_LOG": str(log)}  # fmt: skip
    cmd = [sys.executable, "-m", "locust", "-f", str(root / "loadtest" / "locustfile.py"),
           "--host", base, "-u", str(users), "-r", str(users), "-t", f"{int(run_s)}s",
           "--stop-timeout", "300", "--loglevel", "WARNING"]  # fmt: skip
    if web:
        quit_s = os.environ.get("RVLM_LOCUST_AUTOQUIT", "120")
        cmd += ["--autostart", "--autoquit", quit_s, "--web-host", "127.0.0.1",
                "--web-port", str(LOCUST_UI)]  # fmt: skip
    else:
        cmd += ["--headless", "--only-summary"]
    if not csv:
        return subprocess.run(cmd, env=env, cwd=root).returncode
    csv.parent.mkdir(parents=True, exist_ok=True)
    cmd += ["--csv", str(csv)]
    with open(f"{csv}.out", "w") as f:  # Locust's own tables: kept on the Mac, not printed
        return subprocess.run(cmd, env=env, cwd=root, stdout=f, stderr=subprocess.STDOUT).returncode


# ---- measure ---------------------------------------------------------------------------
def cmd_measure(args, cfg, root: Path, data: Path, res: Path) -> int:
    from rvlm.deploy import loadtest as lt

    out = res / "c26"
    (out / "requests").mkdir(parents=True, exist_ok=True)
    base, key = endpoint(args), api_key(data) if not args.key else args.key
    if args.images:
        images = args.images
    else:
        images = data / "c26" / "images"
        spec = cfg.vision.spec(cfg.vision.serving_max_pixels)
        lt.prepare_images(cord_test(cfg), spec, images)
    n_img = len(list(images.glob("*.jpg")))
    plan = lt.scenarios()
    if args.only:
        plan = [s for s in plan if s["name"] in args.only.split(",")]
    est = len(plan) * (args.run_s + 30) / 60
    print(f"endpoint {base}\n{n_img} images (upright, R4, JPEG q95) in {images}")
    print(f"{len(plan)} scenarios x {args.run_s} s (first {args.warmup_s} s dropped); "
          f"about {est:.0f} min after the endpoint is awake", flush=True)  # fmt: skip
    t_start, started_at = time.monotonic(), now_utc()
    cold = wait_ready(base)
    print(f"ready after {cold:.0f} s", flush=True)

    per: dict[str, dict] = {}
    for s in plan:
        log = out / "requests" / f"{s['name']}.jsonl"
        log.unlink(missing_ok=True)
        print(f"-- {s['name']}: {s['users']} users, {s['format']} ...", flush=True)
        t0 = now_utc()
        rc = run_locust(root, base, key, images, s["users"], s["format"], log, args.run_s,
                        csv=data / "c26" / "locust" / s["name"])  # fmt: skip
        m = lt.summarise(lt.read_log(log), args.run_s, args.warmup_s)
        m |= {
            "users": s["users"],
            "format": s["format"],
            "started_utc": t0,
            "locust_exit": rc,
            "cost_per_1000_usd": lt.cost_per_1000(m["throughput_rps"]),
        }
        per[s["name"]] = m
        print(f"   {m['throughput_rps']:.3f} receipts/s  p50 {m['p50_s']} s  p95 {m['p95_s']} s"
              f"  errors {m['error_rate']}  retries {m['retries']}"
              f"  tokens {m['output_tokens_mean']}"
              f"  ${m['cost_per_1000_usd']['gpu_only']}/1k (GPU)", flush=True)  # fmt: skip
        time.sleep(args.pause_s)

    minutes = (time.monotonic() - t_start) / 60
    gpu_s = minutes * 60 + 300  # plus the 5 idle minutes before it scales to zero
    checks = {
        "every_scenario_answered_requests": all(m["window_ok"] >= 5 for m in per.values()),
        "no_key_refusals": all(not {"401", "403"} & set(m["outcomes"]) for m in per.values()),
    }
    summary = {
        "endpoint": base, "gpu": "T4", "containers": "1 (max_containers=1, 32 inputs at once)",
        "started_utc": started_at, "finished_utc": now_utc(), "cold_start_s": round(cold),
        "images": f"{n_img} CORD test photos, upright, resized to R4 on the client, JPEG q95",
        "run_s": args.run_s, "warmup_s": args.warmup_s, "scenarios": per,
        "toon_vs_json": lt.compare_formats(per),
        "prices": lt.PRICES, "host_assumed": lt.HOST_ASSUMED,
        "estimated_run_cost_usd": round(gpu_s * lt.price_per_s("t4", lt.HOST_ASSUMED), 2),
        "minutes": round(minutes, 1), "checks": checks,
        "expectation_before_run": "TOON not faster than JSON: it writes 3.8% more tokens (C12)",
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n==== C26: load test, live Modal endpoint ({summary['gpu']}) ====")
    print(f"  cold start {summary['cold_start_s']} s; window {args.run_s - args.warmup_s} s")
    print(f"  {'scenario':<10}{'rps':>8}{'p50 s':>8}{'p95 s':>8}{'model':>8}{'err':>7}"
          f"{'tok':>7}{'$/1k GPU':>10}{'$/1k +host':>11}")  # fmt: skip
    for name, m in per.items():
        c = m["cost_per_1000_usd"]
        print(f"  {name:<10}{m['throughput_rps']:>8.3f}{m['p50_s'] or 0:>8.2f}"
              f"{m['p95_s'] or 0:>8.2f}{m['model_p50_s'] or 0:>8.2f}"
              f"{m['error_rate'] if m['error_rate'] is not None else '-':>7}"
              f"{m['output_tokens_mean'] or 0:>7.1f}{c['gpu_only'] or 0:>10.4f}"
              f"{c['with_host_assumed'] or 0:>11.4f}")  # fmt: skip
    print(f"  TOON / JSON: {summary['toon_vs_json']}")
    print(f"  {summary['minutes']} min; estimated Modal cost of this run "
          f"${summary['estimated_run_cost_usd']} (check the Modal usage page)")  # fmt: skip
    print(f"  checks: {checks}")
    ok = all(checks.values())
    print("C26 MEASURE PASSED" if ok else "C26 MEASURE FAILED")
    return 0 if ok else 1


# ---- monitor ---------------------------------------------------------------------------
def compose(root: Path, *args: str) -> int:
    return subprocess.run(["docker", "compose", "-f", str(root / COMPOSE), *args],
                          cwd=root).returncode  # fmt: skip


def snapshot(res: Path, minutes: int) -> Path | None:
    """Every dashboard query over the last ``minutes``, from Prometheus, for the figures."""
    from rvlm.serving import dashboard

    end = time.time()
    series = {}
    for expr in dashboard.queries(dashboard.dashboard()):
        q = urllib.parse.urlencode({"query": expr, "start": end - 60 * minutes, "end": end,
                                    "step": "15s"})  # fmt: skip
        try:
            code, body = get(f"{PROMETHEUS}/api/v1/query_range?{q}", timeout=30)
        except OSError as exc:
            print(f"  Prometheus not reachable ({type(exc).__name__}); no snapshot")
            return None
        series[expr] = json.loads(body).get("data", {}).get("result", []) if code == 200 else []
    out = res / "c26" / "prometheus_snapshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"taken_utc": now_utc(), "minutes": minutes, "step_s": 15,
                               "series": series}) + "\n")  # fmt: skip
    print(f"  saved {sum(len(v) for v in series.values())} series to {out}")
    return out


def cmd_monitor(args, cfg, root: Path, data: Path, res: Path) -> int:
    from rvlm.deploy import loadtest as lt

    if args.action == "up":
        host = urllib.parse.urlparse(endpoint(args)).netloc
        conf = data / "c26" / "prometheus.yml"
        conf.parent.mkdir(parents=True, exist_ok=True)
        conf.write_text(lt.prometheus_config(host))
        print(f"Prometheus will scrape https://{host}/metrics every 5 s")
        if compose(root, "up", "-d") != 0:
            print("docker compose failed: is Docker Desktop running?")
            return 1
        for _ in range(60):
            try:
                if get(f"{GRAFANA}/api/health", timeout=3)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(2)
        print(f"{B}Grafana: {GRAFANA}{END}   (dashboard 'receipt_vlm: extraction service')")
        print(f"Prometheus targets: {PROMETHEUS}/targets   (should say UP once awake)")
        print(f"{YEL}The scrapes keep the GPU container awake (billed). Run "
              f"'monitor down' as soon as the recording is done.{END}")  # fmt: skip
        return 0
    if args.action in ("down", "snapshot"):
        snapshot(res, args.minutes)
    if args.action == "down":
        return compose(root, "down")
    return 0


# ---- demo ------------------------------------------------------------------------------
def pick_receipt(res: Path, how: str) -> str:
    """accepted: an exact, auto-accepted receipt with the most items (3 to 6), from C25;
    review: the first receipt C25 routed to review."""
    rows = [json.loads(x) for x in (res / "c25" / "preds_live_json.jsonl").read_text().split("\n")
            if x.strip()]  # fmt: skip
    if how == "review":
        return next(r["id"] for r in rows if r["status"] == "needs_review")
    ok = [r for r in rows if r["status"] == "accepted" and r["exact"]
          and 3 <= len((r["receipt"] or {}).get("menu", [])) <= 6]  # fmt: skip
    return max(ok, key=lambda r: (len(r["receipt"]["menu"]), r["id"]))["id"]


def print_result(code: int, body: dict, secs: float, score=None) -> None:
    st = body.get("status")
    col = GRN if st == "accepted" else YEL if st == "needs_review" else RED
    print(f"\n{B}HTTP {code}   status: {col}{st}{END}{B}   in {secs:.1f} s{END}")
    if code != 200:
        print(json.dumps(body, indent=2))
        return
    r = body.get("receipt") or {}
    print(f"{DIM}model {body.get('model_version')}   format {body.get('format')}   "
          f"constrained {body.get('constrained')}   retry {body.get('retry')}{END}")  # fmt: skip
    print(f"\n{B}{'item':<30}{'qty':>5}{'unit':>12}{'price':>12}{END}")
    for it in r.get("menu", []):
        print(f"{str(it.get('nm', ''))[:29]:<30}{str(it.get('cnt', '')):>5}"
              f"{str(it.get('unitprice', '')):>12}{str(it.get('price', '')):>12}")  # fmt: skip
    for part in ("sub_total", "total"):
        for k, v in (r.get(part) or {}).items():
            print(f"{DIM}{part}.{END}{k:<28}{v:>20}")
    print(f"\n{B}checks{END}")
    for c in body.get("checks", []):
        o = c["outcome"]
        col = GRN if o == "pass" else RED if o == "fail" else DIM
        tag = " (routes to review)" if c.get("routes") and o == "fail" else ""
        o = "n/a" if o == "not_applicable" else o
        print(f"  {col}{o:<5}{END} {c['check']}{tag}  {DIM}{c.get('detail') or ''}{END}")
    if body.get("review_reasons"):
        print(f"{YEL}review because: {', '.join(body['review_reasons'])}{END}")
    u = body.get("usage") or {}
    print(f"\n{DIM}visual tokens {u.get('visual_tokens')}   output tokens "
          f"{u.get('output_tokens')}   model {u.get('model_ms')} ms   total "
          f"{u.get('latency_ms')} ms{END}")  # fmt: skip
    if score is not None:
        c = score.counts
        print(f"{B}against the hand label:{END} {c.tp} fields right, {c.fp} wrong or extra, "
              f"{c.fn} missed{'  (exact match)' if score.exact else ''}")  # fmt: skip


def cmd_demo(args, cfg, root: Path, data: Path, res: Path) -> int:
    from rvlm.eval.score import score_receipt
    from rvlm.serving.client import post_image

    base, key = endpoint(args), api_key(data) if not args.key else args.key
    rid = args.id or pick_receipt(res, args.pick)
    rec = next(r for r in cord_test(cfg) if r.receipt_id == rid)
    photo = data / "c26" / "demo" / f"{rid}.jpg"
    photo.parent.mkdir(parents=True, exist_ok=True)
    photo.write_bytes(rec.image_bytes)
    if args.open and platform.system() == "Darwin":
        subprocess.run(["open", str(photo)])
    print(f"{B}receipt {rid}{END}  ({len(rec.image_bytes) // 1024} KB photo: {photo})")
    print(f"{DIM}$ curl -s -X POST {base}/v1/extract \\\n    -H \"X-API-Key: $RVLM_API_KEY\" "
          f"-F format={args.format} -F file=@{photo.name}{END}", flush=True)  # fmt: skip
    code, body, secs = post_image(base, rec.image_bytes, {"format": args.format}, timeout=600,
                                  api_key=key)  # fmt: skip
    score = None
    if body.get("receipt") is not None:
        score = score_receipt(body["receipt"], rec.label, cfg.eval.item_match_min_name_sim)
    print_result(code, body, secs, score)
    if args.raw:
        print(json.dumps(body, indent=2))
    return 0 if code == 200 else 1


# ---- video -----------------------------------------------------------------------------
def cmd_video(args, cfg, root: Path, data: Path, res: Path) -> int:
    base, key = endpoint(args), api_key(data) if not args.key else args.key
    images = data / "c26" / "images"
    if not list(images.glob("*.jpg")):
        raise SystemExit(f"no images in {images}: run 'measure' first")
    log = data / "c26" / "video_requests.jsonl"
    print(f"{args.users} users, one request in four as TOON, for {args.minutes} min")
    print(f"{B}Locust UI: http://localhost:{LOCUST_UI}{END}  (Charts tab); Grafana {GRAFANA}")
    print("Ctrl+C stops it early.", flush=True)
    return run_locust(root, base, key, images, args.users, "mix", log, args.minutes * 60,
                      web=True)  # fmt: skip


# ---- stop ------------------------------------------------------------------------------
def cmd_stop(args, cfg, root: Path, data: Path, res: Path) -> int:
    base = None
    try:
        base = endpoint(args)
    except Exception as exc:  # already stopped: the lookup fails
        print(f"endpoint lookup: {type(exc).__name__}: {exc}")
    rc = subprocess.run([sys.executable, "-m", "modal", "app", "stop", APP_NAME, "-y"]).returncode
    print(f"modal app stop: exit {rc}")
    from rvlm.deploy.loadtest import app_state

    state = None
    for _ in range(12):  # "stopping..." first, then "stopped"
        listing = subprocess.run([sys.executable, "-m", "modal", "app", "list", "--json"],
                                 capture_output=True, text=True).stdout  # fmt: skip
        state = app_state(listing, APP_NAME)
        if state == "stopped":
            break
        print(f"  app state: {state}; checking again in 10 s", flush=True)
        time.sleep(10)
    http = None
    if base:
        time.sleep(5)
        try:
            http = get(f"{base}/healthz", timeout=60)[0]
        except OSError as exc:
            http = type(exc).__name__
    out = {"stopped_utc": now_utc(), "app": APP_NAME, "state": state,
           "healthz_after_stop": http, "endpoint": base}  # fmt: skip
    (res / "c26").mkdir(parents=True, exist_ok=True)
    (res / "c26" / "stopped.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    ok = state == "stopped" and http != 200
    print("C26 STOP VERIFIED" if ok else "C26 STOP NOT VERIFIED: check modal.com/apps")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config
    from rvlm.deploy.loadtest import RUN_S, WARMUP_S

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", help="endpoint (default: looked up on Modal)")
    ap.add_argument("--key", help="API key (default: data/modal_api_key.txt)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--run-s", type=float, default=RUN_S)
    m.add_argument("--warmup-s", type=float, default=WARMUP_S)
    m.add_argument("--pause-s", type=float, default=5)
    m.add_argument("--only", help="comma-separated scenario names, e.g. json_u1,toon_u1")
    m.add_argument("--images", type=Path, help="use these .jpg files instead of CORD test")
    mo = sub.add_parser("monitor")
    mo.add_argument("action", choices=("up", "down", "snapshot"))
    mo.add_argument("--minutes", type=int, default=90, help="history to save (down/snapshot)")
    d = sub.add_parser("demo")
    d.add_argument("--pick", choices=("accepted", "review"), default="accepted")
    d.add_argument("--id", help="a CORD test receipt id, e.g. cord_test_0075")
    d.add_argument("--format", choices=("json", "toon"), default="json")
    d.add_argument("--no-open", dest="open", action="store_false", help="don't open the photo")
    d.add_argument("--raw", action="store_true", help="also print the whole JSON response")
    v = sub.add_parser("video")
    v.add_argument("--minutes", type=float, default=5)
    v.add_argument("--users", type=int, default=8)
    sub.add_parser("stop")
    args = ap.parse_args(argv)

    cfg = load_config()
    root = cfg.resolve(".")
    data, res = cfg.resolve(cfg.paths.data_dir), cfg.resolve(cfg.paths.results_dir)
    fn = {"measure": cmd_measure, "monitor": cmd_monitor, "demo": cmd_demo,
          "video": cmd_video, "stop": cmd_stop}[args.cmd]  # fmt: skip
    return fn(args, cfg, root, data, res)


if __name__ == "__main__":
    sys.exit(main())
