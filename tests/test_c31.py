"""C31: fixes from the review - upload limits before parsing, no upload on disk, bounded
metric labels, unverified receipts marked, vLLM supervised on Modal."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("prometheus_client")

from test_c22 import GOOD, client, png, post, sha  # noqa: E402

from rvlm.serving.settings import load_settings  # noqa: E402


def _small_limit():
    return load_settings(env={"RVLM_MAX_UPLOAD_MB": "1"})


def test_body_over_the_limit_is_refused_from_its_header():
    c, svc, log = client({}, settings=_small_limit())
    big = b"\xff\xd8" + b"0" * (3 * 1024 * 1024)
    r = post(c, big)
    assert r.status_code == 413 and r.json()["status"] == "rejected"
    assert log == []  # never reached the model


def test_streamed_body_over_the_limit_is_refused_while_streaming():
    c, _, log = client({}, settings=_small_limit())

    def chunks():  # no Content-Length: the client streams it chunked
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="r.png"\r\n\r\n'
        for _ in range(40):
            yield b"0" * (100 * 1024)

    r = c.post("/v1/extract", content=chunks(),
               headers={"content-type": "multipart/form-data; boundary=b"})  # fmt: skip
    assert r.status_code == 413 and log == []


def test_uploads_under_the_limit_stay_in_memory(monkeypatch):
    img = png(size=(1800, 2400))
    img = img + b"\0" * max(0, 1_500_000 - len(img))  # > Starlette's 1 MB spool; PNG ignores it
    c, svc, _ = client({sha(img): json.dumps(GOOD)})
    seen = []
    from starlette.datastructures import UploadFile

    real_read = UploadFile.read

    async def read(self, size=-1):
        seen.append(self.file._rolled)  # True once a SpooledTemporaryFile went to disk
        return await real_read(self, size)

    monkeypatch.setattr(UploadFile, "read", read)
    r = post(c, img)
    assert r.status_code == 200 and seen == [False]


def test_unknown_formats_share_one_metric_label():
    c, _, _ = client({})
    for f in ("x1", "x2", "../etc"):
        assert post(c, png(), format=f).status_code == 400
    m = c.get("/metrics").text
    assert 'format="invalid"' in m
    assert not any(f'format="{f}"' in m for f in ("x1", "x2", "../etc"))


def test_accepted_receipt_with_nothing_to_cross_check_is_marked_unverified():
    only_total = {"menu": [{"nm": "TEA"}], "total": {"total_price": "33,000"}}
    img_a, img_b = png(0), png(1)
    c, _, _ = client({sha(img_a): json.dumps(only_total), sha(img_b): json.dumps(GOOD)})
    a, b = post(c, img_a).json(), post(c, img_b).json()
    assert a["status"] == "accepted" and a["unverified"] is True and a["verified_by"] == []
    assert b["status"] == "accepted" and b["unverified"] is False
    assert "items_sum_to_subtotal" in b["verified_by"]


# ---- Modal launcher: vLLM is supervised, not exec'd away --------------------------------


def _proc(code: str):
    return subprocess.Popen([sys.executable, "-c", code])


def test_supervisor_stops_the_api_when_vllm_dies():
    from rvlm.deploy.modal_launch import supervise

    vllm = _proc("import sys, time; time.sleep(0.5); sys.exit(3)")
    api = _proc("import time; time.sleep(60)")
    code = supervise({"vLLM": vllm, "API": api}, poll_s=0.1)
    assert code == 3 and api.poll() is not None  # the API did not outlive vLLM


def test_supervisor_stops_vllm_when_the_api_dies():
    from rvlm.deploy.modal_launch import supervise

    vllm = _proc("import time; time.sleep(60)")
    api = _proc("import sys; sys.exit(0)")
    code = supervise({"vLLM": vllm, "API": api}, poll_s=0.1)
    assert code == 1 and vllm.poll() is not None  # a clean API exit is still a failure here


def test_first_screen_states_the_deployed_number_and_both_costs():
    from rvlm.config import REPO_ROOT
    from rvlm.eval import docs

    res = REPO_ROOT / "results"
    g = docs.glance(res)
    rows = {r["name"]: r for r in json.loads((res / "c19" / "summary.json").read_text())["rows"]}
    assert f"{rows['f_json_s1_r4']['f1']:.2f}" in g  # the deployed model, not only the headline
    assert "34 of the 72 accepted" in g and "$0.06" in g and "$0.71" in g
    readme = (REPO_ROOT / "README.md").read_text()
    assert readme.index("generated:glance") < readme.index("## Demo")


def test_placeholder_zeros_are_false_positives_only():
    from rvlm.config import REPO_ROOT
    from rvlm.eval import docs

    rows = docs._preds(REPO_ROOT / "results", "b0_json")
    assert all(r["placeholder_zeros"] <= r["fp"] for r in rows)
    assert "0.569 instead of 0.451" in docs.placeholders(REPO_ROOT / "results")
