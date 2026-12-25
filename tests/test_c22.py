"""C22: the API, end to end with a replay backend (no model)."""

from __future__ import annotations

import hashlib
import io
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from rvlm.config import load_config  # noqa: E402
from rvlm.formats.codecs import JsonCodec  # noqa: E402
from rvlm.infer.backends import GenResult  # noqa: E402
from rvlm.serving.app import build_service, create_app  # noqa: E402
from rvlm.serving.backends import ReplayBackend  # noqa: E402
from rvlm.serving.metrics import NAMES  # noqa: E402
from rvlm.serving.settings import load_settings  # noqa: E402
from rvlm.testing.synthetic import make_receipt  # noqa: E402

CFG = load_config()
GOOD = {
    "menu": [{"nm": "TEA", "cnt": "2", "unitprice": "5,000", "price": "10,000"},
             {"nm": "CAKE", "cnt": "1", "price": "20,000"}],
    "sub_total": {"subtotal_price": "30,000", "tax_price": "3,000"},
    "total": {"total_price": "33,000", "cashprice": "50,000", "changeprice": "17,000"},
}  # fmt: skip


def png(i=0, fmt="PNG", size=None, exif_rotate=False):
    im = make_receipt(i).image if size is None else Image.new("RGB", size, "white")
    buf = io.BytesIO()
    if exif_rotate:
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 degrees on display
        im.save(buf, format="JPEG", exif=exif)
    else:
        im.save(buf, format=fmt)
    return buf.getvalue()


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Calls(ReplayBackend):
    """Replay that also records which (format, constrained) backend was asked."""

    def __init__(self, outputs, log, tag):
        super().__init__(outputs)
        self.log, self.tag = log, tag

    def generate(self, requests):
        self.log.append(self.tag)
        return super().generate(requests)


def client(outputs, settings=None, retry_outputs=None, env=None, monkeypatch=None):
    s = settings or load_settings(env={})
    log = []
    first, retry = Calls(outputs, log, "first"), Calls(retry_outputs or outputs, log, "retry")
    svc = build_service(CFG, s, replay=first)
    svc.backends.get = lambda fmt, constrained: (
        first if (fmt, constrained) == (s.default_format, False) else retry
    )
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    return TestClient(create_app(svc)), svc, log


def post(c, data, **form):
    return c.post("/v1/extract", files={"file": ("r.png", data, "image/png")}, data=form)


def test_settings_load_and_env_overrides():
    s = load_settings(env={"RVLM_BASE_URL": "http://modal:9", "RVLM_MODELS":
                           '{"json": "m", "toon": "t"}', "RVLM_CONSTRAINED": "true"})  # fmt: skip
    assert s.base_url == "http://modal:9" and s.models == {"json": "m", "toon": "t"}
    assert s.constrained is True
    d = load_settings(env={})
    assert d.models["json"] == CFG.deploy.hf_repo and d.models["toon"] is None
    assert d.default_format == "json" and d.constrained is False and d.retry_constrained


def test_accepted_receipt():
    img = png(1)
    c, svc, _ = client({sha(img): JsonCodec().encode(GOOD)})
    r = post(c, img)
    b = r.json()
    assert r.status_code == 200 and b["status"] == "accepted" and b["review_reasons"] == []
    assert b["receipt"]["total"]["total_price"] == "33,000"
    assert {x["check"] for x in b["checks"]} >= {"schema", "cash_minus_total_is_change"}
    assert b["usage"]["visual_tokens"] > 0 and b["model_version"].endswith(CFG.deploy.adapter_sha)
    assert b["image_sha256"] == sha(img) and b["retry"] is None


def test_wrong_arithmetic_and_invented_key_go_to_review():
    bad = json.loads(json.dumps(GOOD))
    bad["total"]["changeprice"] = "7,000"
    bad["total"]["rounding_price"] = "0"
    img = png(2)
    c, svc, _ = client({sha(img): json.dumps(bad)})
    b = post(c, img).json()
    assert b["status"] == "needs_review"
    assert set(b["review_reasons"]) == {"schema", "cash_minus_total_is_change"}
    m = c.get("/metrics").text
    assert 'rvlm_rule_failures_total{check="cash_minus_total_is_change"} 1.0' in m
    assert 'rvlm_requests_total{format="json",status="needs_review"} 1.0' in m


def test_parse_failure_retries_constrained_once():
    img = png(3)
    c, svc, log = client({sha(img): "{not json"}, retry_outputs={sha(img): json.dumps(GOOD)})
    b = post(c, img).json()
    assert log == ["first", "retry"] and b["status"] == "accepted"
    assert b["retry"] == "constrained" and b["constrained"] is True
    m = c.get("/metrics").text
    assert 'rvlm_retries_total{kind="constrained"} 1.0' in m
    assert 'rvlm_parse_failures_total{format="json"} 1.0' in m


def test_second_parse_failure_is_failed():
    img = png(4)
    c, _, log = client({sha(img): "sorry"})
    b = post(c, img).json()
    assert b["status"] == "failed" and b["receipt"] is None and b["review_reasons"] == ["parse"]
    assert log == ["first", "retry"] and b["error"]


def test_no_retry_when_disabled():
    s = load_settings(env={"RVLM_RETRY_CONSTRAINED": "false"})
    img = png(5)
    c, _, log = client({sha(img): "sorry"}, settings=s)
    assert post(c, img).json()["status"] == "failed" and log == ["first"]


def test_toon_refused_unless_served_and_falls_back_to_json():
    img = png(6)
    c, _, _ = client({sha(img): json.dumps(GOOD)})
    r = post(c, img, format="toon")
    assert r.status_code == 400 and "not served" in r.json()["detail"]
    s = load_settings(env={"RVLM_MODELS": '{"json": "m", "toon": "f_toon_s0"}'})
    c, svc, log = client({sha(img): "menu[1]{"}, settings=s,
                         retry_outputs={sha(img): json.dumps(GOOD)})  # fmt: skip
    toon_backend, json_backend = svc.backends.replay, svc.backends.get("json", True)
    svc.backends.get = lambda fmt, constrained: toon_backend if fmt == "toon" else json_backend
    b = post(c, img, format="toon").json()
    assert b["retry"] == "json_fallback" and b["status"] == "accepted"


def test_constrained_on_request():
    img = png(7)
    c, _, log = client({}, retry_outputs={sha(img): json.dumps(GOOD)})
    b = post(c, img, constrained="true").json()
    assert log == ["retry"] and b["constrained"] is True and b["retry"] is None


def test_input_limits():
    c, _, _ = client({})
    assert post(c, b"x" * 100).status_code == 415
    gif = io.BytesIO()
    Image.new("RGB", (10, 10)).save(gif, format="GIF")
    assert post(c, gif.getvalue()).status_code == 415
    s = load_settings(env={"RVLM_MAX_UPLOAD_MB": "0.0001"})
    c, _, _ = client({}, settings=s)
    assert post(c, png(0)).status_code == 413
    s = load_settings(env={"RVLM_MAX_IMAGE_PIXELS": "100"})
    c, _, _ = client({}, settings=s)
    assert post(c, png(0, size=(20, 20))).status_code == 413
    assert "rejected" in c.get("/metrics").text


def test_exif_rotation_is_applied():
    img = png(size=(400, 100), exif_rotate=True)
    seen = {}
    c, svc, _ = client({sha(img): json.dumps(GOOD)})
    real = svc.call

    def spy(key, image, fmt, constrained):
        seen["size"] = image.size
        return real(key, image, fmt, constrained)

    svc.call = spy
    post(c, img)
    assert seen["size"][0] < seen["size"][1]  # 400x100 stored, 100x400 shown


def test_backend_error_is_502_and_counted():
    class Down:
        def generate(self, requests):
            return [GenResult(r.key, None, error="URLError: refused") for r in requests]

    c, svc, _ = client({})
    svc.backends.get = lambda fmt, constrained: Down()
    r = post(c, png(8))
    assert r.status_code == 502 and r.json()["status"] == "failed"
    assert "rvlm_backend_errors_total 1.0" in c.get("/metrics").text


def test_api_key(monkeypatch):
    monkeypatch.setenv("RVLM_API_KEY", "s3cret")
    img = png(9)
    c, _, _ = client({sha(img): json.dumps(GOOD)})
    assert post(c, img).status_code == 401
    r = c.post("/v1/extract", files={"file": ("r.png", img, "image/png")},
               headers={"X-API-Key": "s3cret"})  # fmt: skip
    assert r.status_code == 200
    assert c.get("/healthz").status_code == 200  # health stays open


def test_health_ready_and_every_metric_in_8_5():
    c, _, _ = client({})
    assert c.get("/healthz").json() == {"status": "ok"}
    assert c.get("/readyz").json()["ready"] is True
    m = c.get("/metrics").text
    for name in NAMES:
        base = name.removesuffix("_total")
        assert f"# HELP {base}" in m or f"# HELP {name}" in m, name
    assert "rvlm_model_info{" in m


def test_readyz_reports_unreachable_backend():
    s = load_settings(env={"RVLM_BASE_URL": "http://127.0.0.1:9"})
    svc = build_service(CFG, s)
    c = TestClient(create_app(svc))
    r = c.get("/readyz")
    assert r.status_code == 503 and r.json()["ready"] is False


def test_openai_backends_are_built_per_format_and_mode():
    s = load_settings(env={"RVLM_MODELS": '{"json": "m", "toon": "t"}'})
    svc = build_service(CFG, s)
    free, cd, toon = (svc.backends.get(*k) for k in (("json", False), ("json", True),
                                                      ("toon", False)))  # fmt: skip
    assert free.model == cd.model == "m" and toon.model == "t"
    assert "response_format" in cd.extra_body and not free.extra_body
    assert svc.backends.get("json", False) is free
