"""C23: Docker image, compose stack, Prometheus, Grafana dashboard, loadgen, replay set."""

from __future__ import annotations

import fnmatch
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

pytest.importorskip("prometheus_client")  # the serving lock (requirements-serve.txt)

from rvlm.config import REPO_ROOT, load_config  # noqa: E402
from rvlm.serving import dashboard, loadgen  # noqa: E402
from rvlm.serving.client import post_image  # noqa: E402
from rvlm.serving.metrics import NAMES  # noqa: E402
from rvlm.serving.settings import load_settings  # noqa: E402

DEPLOY = REPO_ROOT / "deploy"


def test_committed_dashboard_is_the_generated_one():
    assert json.loads(dashboard.PATH.read_text()) == dashboard.dashboard()


def test_dashboard_reads_only_exported_metrics_and_covers_all_of_them():
    d = dashboard.dashboard()
    used = set().union(*(dashboard.metric_names(q) for q in dashboard.queries(d)))
    assert used == set(NAMES)
    assert all(t["datasource"]["uid"] == "prometheus" for p in d["panels"] for t in p["targets"])
    cells = set()
    for p in d["panels"]:
        g = p["gridPos"]
        assert g["x"] + g["w"] <= 24
        mine = {
            (x, y) for x in range(g["x"], g["x"] + g["w"]) for y in range(g["y"], g["y"] + g["h"])
        }
        assert not cells & mine, p["title"]
        cells |= mine
    assert len({p["id"] for p in d["panels"]}) == len(d["panels"])


def test_compose_stack_is_pinned_and_wired():
    c = yaml.safe_load((DEPLOY / "compose" / "docker-compose.yml").read_text())
    s = c["services"]
    assert set(s) == {"api", "loadgen", "prometheus", "grafana"}
    for name in ("prometheus", "grafana"):
        image = s[name]["image"]
        assert ":" in image and not image.endswith(":latest")
    assert s["loadgen"]["image"] == s["api"]["image"]
    assert s["loadgen"]["depends_on"]["api"]["condition"] == "service_healthy"
    for svc in s.values():
        for v in svc.get("volumes", []):
            src = v.split(":")[0]
            if src != "./replay":  # made by scripts/make_replay_set.py, git-ignored
                assert (DEPLOY / "compose" / src).resolve().exists(), src
    prom = yaml.safe_load((DEPLOY / "prometheus" / "prometheus.yml").read_text())
    assert prom["scrape_configs"][0]["static_configs"][0]["targets"] == ["api:8080"]
    ds = yaml.safe_load((DEPLOY / "grafana" / "provisioning" / "datasources"
                         / "prometheus.yml").read_text())["datasources"][0]  # fmt: skip
    assert ds["uid"] == dashboard.DS["uid"] and ds["url"] == "http://prometheus:9090"
    assert s["grafana"]["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"].endswith(
        dashboard.PATH.name
    )


def test_dockerfile_copies_what_the_api_needs_and_runs_as_a_user():
    text = (DEPLOY / "docker" / "api.Dockerfile").read_text()
    copies = [ln.split()[1:-1] for ln in text.splitlines() if ln.startswith("COPY ")]
    for srcs in copies:
        for src in srcs:
            assert (REPO_ROOT / src).exists(), src
    assert "PYTHONPATH=/app/src" in text and "USER app" in text and "HEALTHCHECK" in text
    assert 'CMD ["python", "-m", "rvlm.serving"]' in text
    ignored = [ln.strip() for ln in (REPO_ROOT / ".dockerignore").read_text().splitlines()
               if ln.strip() and not ln.startswith("#")]  # fmt: skip
    for srcs in copies:
        for src in srcs:
            assert not any(fnmatch.fnmatch(src, pat) for pat in ignored), src


def test_upload_limit_fits_cord_photos():
    assert load_settings(env={}).max_upload_mb >= 20


class _Recorder(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Recorder.seen.append((self.path, self.headers.get("X-API-Key"),
                               self.headers["Content-Type"], body))  # fmt: skip
        code = 413 if b"BIG" in body else 200
        out = json.dumps({"status": "accepted" if code == 200 else "rejected"}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def _server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_client_sends_multipart_and_reads_errors():
    srv, url = _server()
    try:
        code, body, dt = post_image(url, b"\xff\xd8IMG", fields={"format": "json"}, api_key="k")
        assert code == 200 and body == {"status": "accepted"} and dt >= 0
        path, key, ctype, raw = _Recorder.seen[-1]
        boundary = ctype.split("boundary=")[1]
        assert path == "/v1/extract" and key == "k"
        assert b'name="format"\r\n\r\njson' in raw and b'name="file"' in raw
        assert b"\xff\xd8IMG" in raw and raw.endswith(f"--{boundary}--\r\n".encode())
        code, body, _ = post_image(url, b"BIG")
        assert code == 413 and body["status"] == "rejected"
    finally:
        srv.shutdown()


def test_loadgen_posts_in_a_fixed_order_at_the_given_count(tmp_path):
    srv, url = _server()
    try:
        for i in range(3):
            (tmp_path / f"r{i}.jpg").write_bytes(b"IMG%d" % i)
        (tmp_path / "r9.jpg").write_bytes(b"BIG")
        _Recorder.seen.clear()
        tally = loadgen.run(url, sorted(tmp_path.iterdir()), rate=200, count=6,
                            log=lambda *a, **k: None)  # fmt: skip
        assert sum(tally.values()) == 6 and tally["rejected"] >= 1

        def payload(raw):
            return raw.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 1)[0]

        first = [payload(s[3]) for s in _Recorder.seen[:4]]
        _Recorder.seen.clear()
        loadgen.run(url, sorted(tmp_path.iterdir()), rate=200, count=4, log=lambda *a, **k: None)
        assert [payload(s[3]) for s in _Recorder.seen] == first  # same seed, same order
        assert loadgen.wait_healthy("http://127.0.0.1:9", timeout_s=0.5) is False
    finally:
        srv.shutdown()


def test_make_replay_set(tmp_path, monkeypatch):
    import hashlib
    import io
    import runpy
    import shutil

    from PIL import Image

    from rvlm.data import cord

    cfg = load_config()
    res = tmp_path / "results"
    (res / "c19").mkdir(parents=True)
    shutil.copy(cfg.resolve("results/c19/preds_f_json_s1_r4.jsonl"), res / "c19")

    class Rec:
        def __init__(self, rid, fmt):
            buf = io.BytesIO()
            Image.new("RGB", (8, 8)).save(buf, format=fmt)
            self.receipt_id, self.image_bytes = rid, buf.getvalue()

    ids = [json.loads(ln)["id"] for ln in (res / "c19" / "preds_f_json_s1_r4.jsonl").open()][:3]
    recs = [Rec(ids[0], "JPEG"), Rec(ids[1], "PNG"), Rec(ids[2], "JPEG")]
    monkeypatch.setattr(cord, "download", lambda *a, **k: {"test": None})
    monkeypatch.setattr(cord, "iter_split", lambda *a: recs)
    out_root = tmp_path / "repo"
    c2 = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"results_dir": str(res)})})
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: c2)
    monkeypatch.setattr(type(c2), "resolve", lambda self, rel: (
        out_root / rel if rel.startswith("deploy") else Path(rel) if Path(rel).is_absolute()
        else REPO_ROOT / rel))  # fmt: skip
    monkeypatch.setattr("sys.argv", ["make_replay_set.py"])
    try:
        runpy.run_path(str(REPO_ROOT / "scripts" / "make_replay_set.py"), run_name="__main__")
    except SystemExit as e:
        assert e.code == 0
    rp = out_root / "deploy" / "compose" / "replay"
    replay = json.loads((rp / "replay.json").read_text())
    assert sorted(p.name for p in (rp / "images").iterdir()) == sorted(
        [f"{ids[0]}.jpg", f"{ids[1]}.png", f"{ids[2]}.jpg"]
    )
    assert set(replay) == {hashlib.sha256(r.image_bytes).hexdigest() for r in recs}
