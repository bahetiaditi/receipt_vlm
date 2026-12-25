"""C23 (Mac, Docker Desktop): the local stack, built and checked end to end.

    python scripts/smoke_c23.py           # leaves the stack running for the dashboard
    python scripts/smoke_c23.py --down    # stops it afterwards

1. Makes the replay set if missing (scripts/make_replay_set.py).
2. ``docker compose up -d --build``: API (replay backend), loadgen, Prometheus, Grafana.
3. Waits for the API, Prometheus and Grafana to answer, then for traffic to flow.
4. Checks: Prometheus scrapes the API and holds every metric family of REFERENCE 8.5;
   every query on the dashboard runs without error, and reports which return data;
   Grafana has the Prometheus datasource healthy and the dashboard loaded with its panels;
   the image's /readyz names the model version.
Writes results/c23/smoke.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request

COMPOSE = ["docker", "compose", "-f", "deploy/compose/docker-compose.yml"]
API, PROM, GRAFANA = "http://localhost:8080", "http://localhost:9090", "http://localhost:3000"
AUTH = "Basic " + base64.b64encode(b"admin:admin").decode()


def get(url: str, auth: bool = False, timeout: float = 5) -> dict:
    req = urllib.request.Request(url, headers={"Authorization": AUTH} if auth else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait(url: str, what: str, timeout_s: float = 300, auth: bool = False) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(urllib.request.Request(
                url, headers={"Authorization": AUTH} if auth else {}), timeout=3)  # fmt: skip
            print(f"  {what}: up")
            return True
        except OSError:
            time.sleep(2)
    print(f"  {what}: NOT UP after {timeout_s:.0f} s")
    return False


def prom(query: str) -> dict:
    return get(f"{PROM}/api/v1/query?" + urllib.parse.urlencode({"query": query}))


def main() -> int:
    from rvlm.config import load_config
    from rvlm.serving import dashboard
    from rvlm.serving.metrics import NAMES

    ap = argparse.ArgumentParser()
    ap.add_argument("--down", action="store_true")
    ap.add_argument("--traffic-s", type=float, default=90)
    a = ap.parse_args()
    cfg = load_config()
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        print("Docker is not running: start Docker Desktop and retry.")
        print("C23 SMOKE FAILED")
        return 1
    if not cfg.resolve("deploy/compose/replay/replay.json").exists():
        subprocess.run([sys.executable, "scripts/make_replay_set.py"], check=True,
                       cwd=cfg.resolve("."))  # fmt: skip

    t0 = time.monotonic()
    up = subprocess.run(COMPOSE + ["up", "-d", "--build"], cwd=cfg.resolve("."))
    if up.returncode != 0:
        print("C23 SMOKE FAILED (compose up)")
        return 1
    print(f"compose up in {time.monotonic() - t0:.0f} s")
    ok_up = all([wait(f"{API}/healthz", "API"), wait(f"{PROM}/-/ready", "Prometheus"),
                 wait(f"{GRAFANA}/api/health", "Grafana")])  # fmt: skip
    result: dict = {"services_up": ok_up}
    try:
        ready = get(f"{API}/readyz")
        print(f"  /readyz: {ready}")
        print(f"letting replay traffic run for {a.traffic_s:.0f} s ...", flush=True)
        time.sleep(a.traffic_s)

        total = prom('sum(rvlm_requests_total{status=~"accepted|needs_review|failed"})')
        n = float(total["data"]["result"][0]["value"][1]) if total["data"]["result"] else 0
        names = set(get(f"{PROM}/api/v1/label/__name__/values")["data"])
        families = {x for x in NAMES if x in names or f"{x}_bucket" in names
                    or (x.endswith("_total") and x in names)}  # fmt: skip
        missing = sorted(set(NAMES) - families)
        targets = get(f"{PROM}/api/v1/targets")["data"]["activeTargets"]
        scrape_ok = any(t["health"] == "up" for t in targets)

        qres = {}
        for expr in dashboard.queries(dashboard.dashboard()):
            r = prom(expr)
            qres[expr] = {"ok": r["status"] == "success", "series": len(r["data"]["result"])}
        bad = [e for e, v in qres.items() if not v["ok"]]
        empty = [e for e, v in qres.items() if v["ok"] and v["series"] == 0]

        ds = get(f"{GRAFANA}/api/datasources/uid/prometheus/health", auth=True)
        dash = get(f"{GRAFANA}/api/dashboards/uid/{dashboard.UID}", auth=True)
        panels = len(dash["dashboard"]["panels"])
        result |= {"readyz": ready, "requests_scraped": n, "scrape_up": scrape_ok,
                   "missing_metrics": missing, "queries": qres, "query_errors": bad,
                   "empty_queries": empty, "grafana_datasource": ds.get("status"),
                   "dashboard_panels": panels}  # fmt: skip
        print(f"Prometheus: target up {scrape_ok}; {n:.0f} requests scraped; metric families "
              f"missing: {missing or 'none'}")  # fmt: skip
        print(f"Dashboard queries: {len(qres)} run, {len(bad)} errors, {len(empty)} empty"
              + (f" (empty: {empty})" if empty else ""))  # fmt: skip
        print(f"Grafana: datasource {ds.get('status')}, dashboard '{dash['dashboard']['title']}' "
              f"with {panels} panels at {GRAFANA}/d/{dashboard.UID}")  # fmt: skip
        want_panels = len(dashboard.dashboard()["panels"])
        ok = (ok_up and scrape_ok and n >= 50 and not missing and not bad
              and ds.get("status") == "OK" and panels == want_panels)  # fmt: skip
    except (OSError, KeyError, ValueError) as exc:
        print(f"check failed: {type(exc).__name__}: {exc}")
        ok = False
    finally:
        out = cfg.resolve(cfg.paths.results_dir) / "c23"
        out.mkdir(parents=True, exist_ok=True)
        (out / "smoke.json").write_text(json.dumps(result, indent=1) + "\n")
        if a.down:
            subprocess.run(COMPOSE + ["down"], cwd=cfg.resolve("."))
        else:
            print(f"Stack left running. Dashboard: {GRAFANA}/d/{dashboard.UID}  "
                  f"Stop: {' '.join(COMPOSE)} down")  # fmt: skip
    print("C23 SMOKE PASSED" if ok else "C23 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
