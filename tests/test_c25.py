"""C25: the Modal launcher (adapters, vLLM command, API wiring) and the smoke's checks."""

from __future__ import annotations

import http.server
import io
import json
import re
import sys
import threading
import types
from pathlib import Path

import pytest

from rvlm.config import REPO_ROOT, load_config
from rvlm.deploy import modal_launch as ml
from rvlm.deploy.merge import file_sha16

CFG = load_config()


def _adapter(d: Path, content: bytes) -> str:
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text("{}")
    (d / "adapter_model.safetensors").write_bytes(content)
    return file_sha16(d / "adapter_model.safetensors")


def test_adapters_are_checked_against_their_training_logs(tmp_path, monkeypatch):
    hub, mount = tmp_path / "hub", tmp_path / "vol"
    sha_json = _adapter(hub / "adapter", b"json weights")
    sha_toon = _adapter(mount / ml.TOON_TAG, b"toon weights")
    cfg = CFG.model_copy(update={"deploy": CFG.deploy.model_copy(update={"adapter_sha": sha_json})})
    monkeypatch.setattr(ml, "TOON_SHA", sha_toon)
    dirs = ml.adapter_dirs(cfg, hub, mount)
    assert dirs == {"f_json_s1": hub / "adapter", "f_toon_s0": mount / "f_toon_s0"}
    monkeypatch.setattr(ml, "TOON_SHA", "0" * 16)  # a wrong adapter is never served
    with pytest.raises(ValueError, match="f_toon_s0: adapter sha"):
        ml.adapter_dirs(cfg, hub, mount)
    with pytest.raises(FileNotFoundError):
        ml.adapter_dirs(cfg, hub, tmp_path / "empty")


def test_vllm_is_served_as_in_the_c19_test_run():
    """Same flags as the Kaggle evaluation, both adapters, the base model pinned."""
    cmd = ml.vllm_command(CFG, {"f_json_s1": Path("/a/j"), "f_toon_s0": Path("/a/t")})
    assert cmd[:3] == [ml.VLLM_BIN, "serve", "Qwen/Qwen3-VL-2B-Instruct"]
    get = lambda flag: cmd[cmd.index(flag) + 1]  # noqa: E731
    assert (get("--dtype"), get("--max-model-len"), get("--gpu-memory-utilization")) == (
        "half", "4096", "0.85")  # fmt: skip
    assert get("--port") == "8000" and "--enable-lora" in cmd and get("--max-lora-rank") == "16"
    assert "f_json_s1=/a/j" in cmd and "f_toon_s0=/a/t" in cmd and get("--max-loras") == "2"
    assert get("--revision") == get("--tokenizer-revision") == ml.BASE_REVISION
    # the revision C5 counted tokens with
    c5 = (REPO_ROOT / "results" / "c05" / "format_stats.json").read_text()
    assert ml.BASE_REVISION in c5


def test_the_api_serves_both_adapters(monkeypatch):
    from rvlm.serving.settings import load_settings

    env = ml.api_env(CFG, {"PATH": "/bin"})
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    s = load_settings()
    assert s.base_url == "http://127.0.0.1:8000"
    assert s.models == {"json": "f_json_s1", "toon": "f_toon_s0"}


class _Models(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def log_message(self, *a):
        pass


def test_wait_ready(monkeypatch):
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Models)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    alive = types.SimpleNamespace(poll=lambda: None, returncode=None)
    try:
        assert ml.wait_ready(f"http://127.0.0.1:{srv.server_port}", alive, timeout_s=10) < 10
    finally:
        srv.shutdown()
        srv.server_close()
    dead = types.SimpleNamespace(poll=lambda: 1, returncode=1)
    with pytest.raises(RuntimeError, match="exited with 1"):
        ml.wait_ready("http://127.0.0.1:9", dead, timeout_s=5)


def test_modal_app_settings():
    text = (REPO_ROOT / "deploy" / "modal_app.py").read_text()
    smoke = (REPO_ROOT / "scripts" / "smoke_c25.py").read_text()
    assert 'APP_NAME = "receipt-vlm"' in text
    assert 'APP_NAME, FUNCTION = "receipt-vlm", "serve"' in smoke
    assert 'GPU = "T4"' in text and "max_containers=1" in text and "min_containers=0" in text
    assert "scaledown_window=300" in text and "web_server(port=8080" in text
    assert 'VLLM_VERSION = "0.35.0"' in text and CFG.inference.vllm_version == "0.35.0"
    assert 'Secret.from_local_environ(["RVLM_API_KEY"])' in text
    assert f'TOON_TAG, TOON_SHA = "{ml.TOON_TAG}", "{ml.TOON_SHA}"' in smoke
    # the image carries what the API reads: configs, the rule settings, the package
    for path in ('"configs"', '"rule_settings.json"', '"src"'):
        assert path in text
    assert re.search(r"modal==\d+\.\d+\.\d+", (REPO_ROOT / "requirements-modal.txt").read_text())


def test_modal_app_defines_the_endpoint(monkeypatch):
    pytest.importorskip("modal")
    import importlib.util

    monkeypatch.setenv("RVLM_API_KEY", "test")
    path = REPO_ROOT / "deploy" / "modal_app.py"
    spec = importlib.util.spec_from_file_location("modal_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.app.name == "receipt-vlm" and hasattr(mod.serve, "get_web_url")


# ---- the smoke script, with Modal, the dataset and HTTP replaced ----------------------


def _jpeg(img, rotate: bool) -> bytes:
    buf = io.BytesIO()
    exif = img.getexif()
    if rotate:
        exif[0x0112] = 6
    img.convert("RGB").save(buf, "JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _fake_modal(uploads: list, url: str):
    class Batch:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def put_directory(self, local, remote):
            uploads.append((local, remote))

    class Volume:
        @staticmethod
        def from_name(name, create_if_missing=False):
            assert name == "rvlm-adapters" and create_if_missing
            return types.SimpleNamespace(batch_upload=lambda force=False: Batch())

    class Function:
        @staticmethod
        def from_name(app, fn):
            assert (app, fn) == ("receipt-vlm", "serve")
            return types.SimpleNamespace(get_web_url=lambda: url)

    return types.SimpleNamespace(__version__="1.7.1", Volume=Volume, Function=Function)


@pytest.mark.parametrize("live_drift", [0, 3])
def test_smoke_c25_dry_run(tmp_path, monkeypatch, capsys, live_drift):
    """10 synthetic receipts, one photo EXIF-rotated; C19's predictions are the labels.
    live_drift = how many upright receipts the live endpoint gets wrong."""
    import runpy

    from rvlm.eval.score import score_receipt
    from rvlm.formats.codecs import JsonCodec
    from rvlm.testing.synthetic import make_receipt

    data, res = tmp_path / "data", tmp_path / "results"
    (res / "c19").mkdir(parents=True)
    syn = [make_receipt(i) for i in range(10)]
    recs = [types.SimpleNamespace(receipt_id=f"cord_test_{i:04d}", label=r.label,
                                  image_bytes=_jpeg(r.image, rotate=i == 3))
            for i, r in enumerate(syn)]  # fmt: skip
    for name in ("f_json_s1_r4", "f_toon_s0"):
        with (res / "c19" / f"preds_{name}.jsonl").open("w") as f:
            for r in recs:
                c = score_receipt(r.label, r.label).counts
                f.write(json.dumps({"id": r.receipt_id, "tp": c.tp, "fp": c.fp, "fn": c.fn,
                                    "text": JsonCodec().encode(r.label)}) + "\n")  # fmt: skip
    (res / "c19" / "f_json_s1_r4.json").write_text(json.dumps({"f1": 1.0}))
    toon_dir = tmp_path / "Downloads" / "adapter_f_toon_s0"
    _adapter(toon_dir, b"toon weights")
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update={
        "results_dir": str(res), "data_dir": str(data)})})  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("rvlm.data.cord.download", lambda *a, **k: {"test": []})
    monkeypatch.setattr("rvlm.data.cord.iter_split", lambda split, paths: iter(recs))
    uploads, deploys = [], []
    monkeypatch.setitem(sys.modules, "modal", _fake_modal(uploads, "https://x.modal.run/"))
    found = {}

    def find_adapter(roots, tag, sha, unzip_to):
        found.update(roots=roots, tag=tag, sha=sha)
        return toon_dir

    monkeypatch.setattr("rvlm.deploy.merge.find_adapter", find_adapter)

    def run(cmd, env=None, check=False, **k):
        deploys.append((cmd, env.get("RVLM_API_KEY")))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", run)
    by_bytes = {r.image_bytes: r for r in recs}
    wrong = {recs[i].receipt_id for i in (0, 1, 2, 4, 5)[:live_drift]}
    seen_keys = []

    def post_image(base, data, fields=None, timeout=120, api_key=None):
        seen_keys.append(api_key)
        if api_key is None:
            return 401, {"detail": "missing or wrong X-API-Key"}, 0.01
        r = by_bytes[data]
        receipt = {"total": {"total_price": "1"}} if r.receipt_id in wrong else r.label
        return 200, {"status": "accepted", "receipt": receipt, "retry": None,
                     "usage": {"model_ms": 900.0}}, 1.2  # fmt: skip

    monkeypatch.setattr("rvlm.serving.client.post_image", post_image)
    responses = {"/readyz": [(503, {"ready": False}), (200, {"ready": True})]}

    class Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(url, timeout=None):
        if url.endswith("/metrics"):
            return Resp(b'rvlm_requests_total{format="json",status="accepted"} 12.0\n')
        code, body = responses["/readyz"].pop(0)
        if code != 200:
            import urllib.error

            raise urllib.error.HTTPError(url, code, "x", {}, io.BytesIO(json.dumps(body).encode()))
        return Resp(json.dumps(body).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    main = runpy.run_path(str(REPO_ROOT / "scripts" / "smoke_c25.py"))["main"]
    code = main([])
    out = capsys.readouterr().out
    s = json.loads((res / "c25" / "summary.json").read_text())
    # the adapter goes to the volume and the deploy gets the key that the requests use
    assert found["tag"] == "f_toon_s0" and found["sha"] == "17cd73cecb793fcb"
    assert uploads == [(str(toon_dir), "/f_toon_s0")]
    key = (data / "modal_api_key.txt").read_text()
    assert deploys[0][0][-3:] == ["modal", "deploy", str(REPO_ROOT / "deploy" / "modal_app.py")]
    assert deploys[0][1] == key and seen_keys[0] is None and set(seen_keys[1:]) == {key}
    assert s["endpoint"] == "https://x.modal.run" and s["exif_rotated"] == ["cord_test_0003"]
    assert s["upright"] == 9 and s["toon"]["n"] == 10 and s["checks"]["refuses_without_key"]
    if live_drift == 0:
        assert code == 0 and "C25 SMOKE PASSED" in out
        assert s["diff_points"] == 0 and s["identical_receipts"] == 9
    else:  # three wrong receipts out of nine move F1 by far more than a point
        assert code == 1 and "C25 SMOKE FAILED" in out and not s["checks"]["json_within_rule"]
        assert s["diff_points"] < -1 and s["identical_receipts"] == 6


def test_analyse_c25_splits_the_gap(tmp_path, monkeypatch, capsys):
    """C19 failed to parse one receipt that the live API's retry fixed; one other differs."""
    import runpy

    from rvlm.formats.codecs import JsonCodec

    res = tmp_path / "results"
    (res / "c19").mkdir(parents=True)
    (res / "c25").mkdir()
    label = {"total": {"total_price": "10"}}
    c19, live = [], []
    for i in range(10):
        rid = f"cord_test_{i:04d}"
        good = {"id": rid, "tp": 9, "fp": 1, "fn": 1, "parsed": True}
        c19.append(good | {"text": JsonCodec().encode(label)})
        live.append(good | {"receipt": label, "retry": None})
    c19[2] = c19[2] | {"tp": 0, "fp": 0, "fn": 10, "parsed": False, "text": "{broken"}
    live[2] = live[2] | {"retry": "constrained"}  # the retry recovered it
    live[5] = live[5] | {"tp": 8, "fp": 2, "fn": 2, "receipt": {"total": {"total_price": "1"}}}
    for name, rows in (("c19/preds_f_json_s1_r4", c19), ("c25/preds_live_json", live)):
        (res / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update={"results_dir": str(res)})})
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    assert runpy.run_path(str(REPO_ROOT / "scripts" / "analyse_c25.py"))["main"]() == 0
    a = json.loads((res / "c25" / "analysis.json").read_text())
    assert a["identical"] == 8 and [r["id"] for r in a["differing"]] == [
        "cord_test_0002", "cord_test_0005"]  # fmt: skip
    assert a["retried"] == ["cord_test_0002"] and a["post_hoc"]
    # the gap splits exactly into the retry's part and the rest
    assert a["gap_points"] > 0 and a["gap_from_retry_points"] > a["gap_points"]
    assert a["gap_from_other_differences_points"] < 0
    total = a["gap_from_retry_points"] + a["gap_from_other_differences_points"]
    assert round(total, 2) == a["gap_points"]
    assert "rule's verdict stays" in capsys.readouterr().out
