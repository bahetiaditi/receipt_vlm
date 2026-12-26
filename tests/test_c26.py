"""C26: load-test scenarios and numbers, costs, the monitoring stack for Modal, the demo."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import socket
import subprocess
import sys
import time
import types
import urllib.request

import pytest
import yaml
from PIL import Image

from rvlm.config import REPO_ROOT, load_config
from rvlm.deploy import loadtest as lt
from rvlm.infer.backends import fit_image

CFG = load_config()
DEPLOY = REPO_ROOT / "deploy"


def _script():
    path = REPO_ROOT / "scripts" / "smoke_c26.py"
    spec = importlib.util.spec_from_file_location("smoke_c26", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _need_locust() -> None:
    """Skip without Locust, WITHOUT importing it: importing Locust gevent-patches the
    whole pytest process (sockets, threads, fork), which leaked file descriptors on macOS
    until the run hit the 256-file limit."""
    if importlib.util.find_spec("locust") is None:
        pytest.skip("locust not installed")


def _locustfile_source() -> str:
    return (REPO_ROOT / "loadtest" / "locustfile.py").read_text()


def test_scenarios_are_the_planned_ones():
    """REFERENCE 8.7: 1, 4, 16 and 32 users, each once as JSON and once as TOON."""
    s = lt.scenarios()
    assert [(x["users"], x["format"]) for x in s] == [
        (u, f) for u in (1, 4, 16, 32) for f in ("json", "toon")
    ]
    assert len({x["name"] for x in s}) == 8 and lt.WARMUP_S < lt.RUN_S


def test_percentile_is_nearest_rank():
    xs = list(range(1, 101))
    assert (lt.pct(xs, 50), lt.pct(xs, 95), lt.pct(xs, 100), lt.pct(xs, 0)) == (50, 95, 100, 1)
    assert lt.pct([], 50) is None and lt.pct([7.0], 95) == 7.0


def _row(start, end, http=200, status="accepted", **kw):
    return {"start": start, "end": end, "http": http, "status": status, "retry": None,
            "output_tokens": 100, "model_ms": 1000, **kw}  # fmt: skip


def test_summary_uses_the_window_only():
    t = 1000.0
    rows = [
        _row(t, t + 30),  # starts in the warm-up: not in latency; ends in window: counted done
        _row(t + 20, t + 22),
        _row(t + 30, t + 34, status="needs_review"),
        _row(t + 40, t + 46, http=502, status="failed"),  # an error, not a completion
        _row(t + 115, t + 125),  # starts in the window, ends after it (allowed to finish)
        _row(t + 121, t + 123),  # starts after the window: ignored
    ]
    m = lt.summarise(rows, run_s=120, warmup_s=20)
    assert m["window_requests"] == 4 and m["window_completed"] == 4
    assert m["throughput_rps"] == round(3 / 100, 4)  # 3 HTTP-200 completions in 100 s
    assert m["error_rate"] == 0.25 and m["outcomes"] == {"502": 1, "accepted": 2,
                                                          "needs_review": 1}  # fmt: skip
    assert (m["p50_s"], m["p95_s"]) == (4.0, 10.0)  # latencies 2, 4, 10 (the 502 excluded)
    assert lt.summarise([])["requests"] == 0


def test_cost_per_1000_receipts_comes_from_throughput_and_the_price():
    c = lt.cost_per_1000(1.0)  # 1 receipt/s: 1,000 s of a T4
    assert c["gpu_only"] == round(1000 * lt.PRICES["gpu_t4_per_s"], 4) == 0.15
    host = 2 * lt.PRICES["cpu_core_per_s"] + 12 * lt.PRICES["memory_gib_per_s"]
    assert c["with_host_assumed"] == round(1000 * (0.000150 + host), 4)
    assert lt.cost_per_1000(0)["gpu_only"] is None
    assert lt.PRICES["source"] == "https://modal.com/pricing"


def test_formats_compared_at_each_concurrency():
    per = {
        "json_u4": {"p50_s": 10.0, "throughput_rps": 0.4, "output_tokens_mean": 100.0},
        "toon_u4": {"p50_s": 11.0, "throughput_rps": 0.36, "output_tokens_mean": 104.0},
        "json_u1": {"p50_s": 5.0, "throughput_rps": 0.2, "output_tokens_mean": 100.0},
    }
    assert lt.compare_formats(per) == [{"users": 4, "p50_toon_over_json": 1.1,
                                        "throughput_toon_over_json": 0.9,
                                        "tokens_toon_over_json": 1.04}]  # fmt: skip


def test_prepared_images_are_upright_and_what_the_api_would_send_the_model():
    spec = CFG.vision.spec(CFG.vision.serving_max_pixels)
    im = Image.new("RGB", (2000, 1200), (200, 10, 10))
    exif = im.getexif()
    exif[0x0112] = 6  # stored sideways: upright is 1200 wide, 2000 tall
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    out = Image.open(io.BytesIO(lt.prepare_image(buf.getvalue(), spec)))
    assert out.format == "JPEG" and out.height > out.width
    assert out.width * out.height <= CFG.vision.serving_max_pixels
    again = fit_image(out, spec)  # the API's own resize is a no-op on it
    assert again.size == out.size


def test_prometheus_scrapes_the_endpoint_over_https():
    c = yaml.safe_load(lt.prometheus_config("ws--receipt-vlm-serve.us-east.modal.run"))
    job = c["scrape_configs"][0]
    assert job["scheme"] == "https" and job["metrics_path"] == "/metrics"
    assert job["static_configs"][0]["targets"] == ["ws--receipt-vlm-serve.us-east.modal.run"]
    assert c["global"]["scrape_interval"] == "5s"


def test_modal_monitoring_stack_matches_the_local_one():
    m = yaml.safe_load((DEPLOY / "compose" / "docker-compose.modal.yml").read_text())["services"]
    local = yaml.safe_load((DEPLOY / "compose" / "docker-compose.yml").read_text())["services"]
    assert set(m) == {"prometheus", "grafana"}  # no API, no loadgen: Modal serves
    for name in m:
        assert m[name]["image"] == local[name]["image"] and "mem_limit" in m[name]
        for v in m[name]["volumes"]:
            src = v.split(":")[0]
            if src == "../../data/c26/prometheus.yml":  # written by smoke_c26 monitor up
                continue
            if src.startswith("."):
                assert (DEPLOY / "compose" / src).resolve().exists(), src
    assert m["grafana"]["environment"] == local["grafana"]["environment"]


def test_app_state_from_modal_app_list_json():
    listing = json.dumps([
        {"app_id": "ap-1", "description": "receipt-vlm", "state": "deployed", "tasks": "1",
         "created_at": "2026-12-26 10:00", "stopped_at": None},
        {"app_id": "ap-0", "description": "receipt-vlm", "state": "stopped", "tasks": "0",
         "created_at": "2026-12-20 10:00", "stopped_at": "2026-12-20 11:00"},
        {"app_id": "ap-2", "description": "other", "state": "stopped", "created_at": "2026-12-27"},
    ])  # fmt: skip
    assert lt.app_state(listing, "receipt-vlm") == "deployed"  # the newest one
    headers = json.dumps([{"Description": "receipt-vlm", "State": "stopped", "Created at": "x"}])
    assert lt.app_state(headers, "receipt-vlm") == "stopped"
    assert lt.app_state("not json", "receipt-vlm") is None
    assert lt.app_state("[]", "receipt-vlm") is None


def test_locustfile_is_standalone_and_mixes_one_in_four():
    src = _locustfile_source()
    assert "rvlm" not in src.split('"""', 2)[2]  # nothing from rvlm under gevent
    _need_locust()
    # in a subprocess: importing Locust monkey-patches the whole process with gevent
    code = (
        "import json, sys; sys.path.insert(0, 'loadtest'); import locustfile as m\n"
        "out = {'mix': [m.pick_format('mix', i) for i in range(8)],"
        " 'toon': m.pick_format('toon', 5)}\n"
        "for bad in (lambda: m.pick_format('xml', 0), lambda: m.load_images('results')):\n"
        "    try:\n        bad(); out.setdefault('raised', []).append(False)\n"
        "    except SystemExit:\n        out.setdefault('raised', []).append(True)\n"
        "print(json.dumps(out))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True,
                       text=True, check=True)  # fmt: skip
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["mix"].count("toon") == 2 and out["toon"] == "toon"
    assert out["raised"] == [True, True]


def test_load_requirements_pin_locust():
    lines = (REPO_ROOT / "requirements-load.txt").read_text().splitlines()
    assert [x for x in lines if x and not x.startswith("#")] == ["locust==2.48.0"]


def test_demo_picks_receipts_from_c25():
    s = _script()
    res = REPO_ROOT / "results"
    rows = {json.loads(x)["id"]: json.loads(x)
            for x in (res / "c25" / "preds_live_json.jsonl").read_text().splitlines()}  # fmt: skip
    a = rows[s.pick_receipt(res, "accepted")]
    assert a["status"] == "accepted" and a["exact"] and 3 <= len(a["receipt"]["menu"]) <= 6
    assert rows[s.pick_receipt(res, "review")]["status"] == "needs_review"


def test_demo_prints_items_checks_and_score(capsys):
    from rvlm.eval.score import score_receipt

    s = _script()
    receipt = {"menu": [{"nm": "Es Teh", "cnt": "2", "unitprice": "5.000", "price": "10.000"}],
               "total": {"total_price": "10.000"}}  # fmt: skip
    body = {"status": "needs_review", "receipt": receipt, "format": "json", "retry": None,
            "checks": [{"check": "line_price", "outcome": "pass", "detail": None, "routes": True},
                       {"check": "total_vs_items", "outcome": "fail", "detail": "10 != 12",
                        "routes": True},
                       {"check": "tax", "outcome": "not_applicable", "detail": None,
                        "routes": False}],
            "review_reasons": ["total_vs_items"], "model_version": "m",
            "usage": {"visual_tokens": 563, "output_tokens": 40, "model_ms": 900.0,
                      "latency_ms": 950.0}}  # fmt: skip
    s.print_result(200, body, 1.2, score_receipt(receipt, receipt, 0.5))
    out = capsys.readouterr().out
    for part in (
        "needs_review",
        "Es Teh",
        "total_vs_items (routes to review)",
        "n/a",
        "review because: total_vs_items",
        "exact match",
        "visual tokens 563",
    ):
        assert part in out, part


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_measure_end_to_end_against_the_replay_api(tmp_path, monkeypatch):
    """The whole measure path: real API (replay backend), real Locust, the request log."""
    _need_locust()
    rows = [json.loads(x) for x in (REPO_ROOT / "results" / "c25" / "preds_live_json.jsonl")
            .read_text().splitlines()][:4]  # fmt: skip
    import hashlib

    img, replay = tmp_path / "img", {}
    img.mkdir()
    for i, r in enumerate(rows):
        p = img / f"r{i}.jpg"
        Image.new("RGB", (300 + i, 500), (i * 40, 0, 0)).save(p, quality=90)
        replay[hashlib.sha256(p.read_bytes()).hexdigest()] = json.dumps(r["receipt"])
    (tmp_path / "replay.json").write_text(json.dumps(replay))
    port = _free_port()
    env = os.environ | {"RVLM_API_KEY": "k", "RVLM_BACKEND": "mock",
                        "RVLM_MODELS": json.dumps({"json": "j", "toon": "t"})}  # fmt: skip
    api = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rvlm.serving",
            "--replay",
            str(tmp_path / "replay.json"),
            "--port",
            str(port),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        s = _script()
        cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(
            update={"results_dir": str(tmp_path / "results"),
                    "data_dir": str(tmp_path / "data")})})  # fmt: skip
        monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
        rc = s.main(["--url", f"http://127.0.0.1:{port}", "--key", "k", "measure",
                     "--images", str(img), "--run-s", "4", "--warmup-s", "1",
                     "--pause-s", "0", "--only", "json_u1,toon_u4"])  # fmt: skip
        summary = json.loads((tmp_path / "results" / "c26" / "summary.json").read_text())
        assert rc == 0 and set(summary["scenarios"]) == {"json_u1", "toon_u4"}
        j = summary["scenarios"]["json_u1"]
        assert j["throughput_rps"] > 0 and j["error_rate"] == 0 and j["outcomes"]
        log = lt.read_log(tmp_path / "results" / "c26" / "requests" / "toon_u4.jsonl")
        assert {r["format"] for r in log} == {"toon"} and len({r["user"] for r in log}) == 4
        # a wrong key is refused, and the check says so
        rc = s.main(["--url", f"http://127.0.0.1:{port}", "--key", "wrong", "measure",
                     "--images", str(img), "--run-s", "3", "--warmup-s", "0.5",
                     "--pause-s", "0", "--only", "json_u1"])  # fmt: skip
        summary = json.loads((tmp_path / "results" / "c26" / "summary.json").read_text())
        assert rc == 1 and summary["checks"]["no_key_refusals"] is False
    finally:
        api.terminate()
        api.wait(timeout=10)


def test_stop_waits_for_modal_to_report_the_app_stopped(tmp_path, monkeypatch):
    s = _script()
    states = iter(["stopping...", "stopped"])
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd[3:])
        out = ""
        if cmd[3:5] == ["app", "list"]:
            out = json.dumps([{"description": "receipt-vlm", "state": next(states),
                               "created_at": "2026-12-26"}])  # fmt: skip
        return subprocess.CompletedProcess(cmd, 0, stdout=out)

    monkeypatch.setattr(s.subprocess, "run", fake_run)
    monkeypatch.setattr(s.time, "sleep", lambda _: None)
    monkeypatch.setattr(s, "get", lambda url, timeout=60: (404, b"app stopped"))
    args = types.SimpleNamespace(url="https://x.modal.run")
    assert s.cmd_stop(args, CFG, REPO_ROOT, tmp_path, tmp_path) == 0
    out = json.loads((tmp_path / "c26" / "stopped.json").read_text())
    assert out["state"] == "stopped" and out["healthz_after_stop"] == 404
    assert calls[0] == ["app", "stop", "receipt-vlm", "-y"]
    states = iter(["deployed"] * 20)  # never stops: not verified
    assert s.cmd_stop(args, CFG, REPO_ROOT, tmp_path, tmp_path) == 1
