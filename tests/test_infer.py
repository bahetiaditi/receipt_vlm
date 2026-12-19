import base64
import io
import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from rvlm.config import load_config
from rvlm.data.schema import validate
from rvlm.formats.codecs import JsonCodec
from rvlm.infer import vllm_server
from rvlm.infer.backends import GenRequest, MockBackend, OpenAIServerBackend, fit_image, to_data_url
from rvlm.infer.cache import PredictionCache, cache_key
from rvlm.infer.prompts import load_prompt
from rvlm.infer.runner import run_condition
from rvlm.testing.synthetic import make_receipt
from rvlm.validate.arith import Outcome, check_items, check_receipt
from rvlm.vision.tokens import visual_tokens

SPEC = load_config().vision.spec()


@dataclass
class Rec:
    receipt_id: str
    label: dict
    _img: Image.Image

    def image(self):
        return self._img


def recs(n=6, start=0):
    out = []
    for s in range(start, start + n):
        r = make_receipt(s)
        out.append(Rec(r.receipt_id, r.label, r.image))
    return out


# ---- images -----------------------------------------------------------------------


def test_fit_image_matches_processor_budget():
    big = Image.new("RGB", (3024, 4032), "white")
    fitted = fit_image(big, SPEC)
    assert fitted.width % 32 == 0 and fitted.height % 32 == 0
    assert fitted.width * fitted.height <= SPEC.max_pixels
    # Re-fitting is a no-op: the server-side processor will not resize again.
    assert fit_image(fitted, SPEC).size == fitted.size
    assert visual_tokens(fitted.height, fitted.width, SPEC) == visual_tokens(4032, 3024, SPEC)


def test_data_url_is_lossless_png():
    img = make_receipt(1).image
    url = to_data_url(img)
    assert url.startswith("data:image/png;base64,")
    back = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert back.tobytes() == img.convert("RGB").tobytes()


# ---- OpenAI-compatible backend against a local fake server -------------------------


class _Handler(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append(body)
        text = body["messages"][0]["content"][1]["text"]
        if "fail" in text:
            self.send_response(500)
            self.end_headers()
            return
        resp = {"choices": [{"message": {"content": '{"total":{"total_price":"5"}}'}}],
                "usage": {"prompt_tokens": 321, "completion_tokens": 9}}  # fmt: skip
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_server():
    _Handler.seen = []
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_openai_backend_request_and_parsing(fake_server):
    be = OpenAIServerBackend(fake_server, "qwen", concurrency=2)
    assert be.wait_until_ready(timeout_s=5)
    img = make_receipt(0).image
    res = be.generate([GenRequest("k1", img, "extract", 77), GenRequest("k2", img, "fail", 5)])
    assert res[0].text == '{"total":{"total_price":"5"}}'
    assert (res[0].prompt_tokens, res[0].output_tokens) == (321, 9)
    assert res[1].text is None and "HTTPError" in res[1].error
    sent = next(b for b in _Handler.seen if b["messages"][0]["content"][1]["text"] == "extract")
    assert sent["temperature"] == 0.0 and sent["max_tokens"] == 77
    assert sent["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png")


def test_unreachable_server_is_an_error_result_not_an_exception():
    be = OpenAIServerBackend("http://127.0.0.1:9", "qwen", timeout_s=2)
    res = be.generate([GenRequest("k", make_receipt(0).image, "x", 5)])
    assert res[0].text is None and res[0].error


# ---- cache ---------------------------------------------------------------------------


def test_cache_key_changes_with_every_input():
    base = dict(model="m", backend="b", prompt="p", image_sha="i", max_pixels=1, max_new_tokens=2)
    k = cache_key(**base)
    for field, val in [("model", "m2"), ("backend", "b2"), ("prompt", "p2"), ("image_sha", "i2"),
                       ("max_pixels", 3), ("max_new_tokens", 4)]:  # fmt: skip
        assert cache_key(**(base | {field: val})) != k


def test_cache_round_trip_and_failures_not_stored(tmp_path):
    from rvlm.infer.backends import GenResult

    c = PredictionCache(tmp_path / "p.sqlite")
    stored = c.put_many([GenResult("a", "txt", 1, 2, 0.5), GenResult("b", None, error="boom")])
    assert stored == 1 and len(c) == 1
    assert c.get("a").text == "txt" and c.get("b") is None
    c.close()
    assert PredictionCache(tmp_path / "p.sqlite").get("a").output_tokens == 2  # persists


# ---- runner --------------------------------------------------------------------------


def test_runner_scores_decodes_and_resumes_from_cache(tmp_path):
    rs = recs(6)
    codec = JsonCodec()
    # The backend recognises each receipt by its (resized) pixels: perfect answers for
    # even receipts, garbage for odd ones.
    answers = {
        fit_image(r.image(), SPEC).tobytes(): codec.encode(r.label) if i % 2 == 0 else "nonsense"
        for i, r in enumerate(rs)
    }
    mock = MockBackend(fn=lambda req: answers[req.image.tobytes()])
    cache = PredictionCache(tmp_path / "c.sqlite")
    rep = run_condition(rs, mock, codec, "P", SPEC, cache, "m", chunk=4, log=lambda *_: None)
    assert rep.generated == 6 and rep.cached == 0 and mock.calls == 6
    f1s = [p.score.counts.f1 for p in rep.predictions]
    assert f1s[0::2] == [1.0, 1.0, 1.0] and f1s[1::2] == [0.0, 0.0, 0.0]
    assert rep.metrics["parse_failure_rate"] == 0.5
    again = run_condition(rs, mock, codec, "P", SPEC, cache, "m", chunk=4, log=lambda *_: None)
    assert again.generated == 0 and again.cached == 6 and mock.calls == 6
    assert again.metrics["micro"] == rep.metrics["micro"]
    assert all(p.cached for p in again.predictions)
    # A different prompt is a different cache entry.
    other = run_condition(rs[:2], mock, codec, "P2", SPEC, cache, "m", log=lambda *_: None)
    assert other.generated == 2


def test_runner_survives_backend_errors(tmp_path):
    rs = recs(3)
    boom = MockBackend(fn=lambda r: (_ for _ in ()).throw(RuntimeError("GPU fell over")))
    rep = run_condition(rs, boom, JsonCodec(), "P", SPEC, PredictionCache(tmp_path / "e.sqlite"),
                        "m", log=lambda *_: None)  # fmt: skip
    assert rep.metrics["parse_failure_rate"] == 1.0
    assert all("GPU fell over" in p.error for p in rep.predictions)


# ---- prompt and server command -------------------------------------------------------


def test_prompt_example_is_canonical_and_arithmetically_consistent():
    text, h = load_prompt("zeroshot_json_v1")
    assert len(h) == 12
    example = json.loads(text.rsplit("\n", 1)[-1])
    validate(example)
    for res in check_items(example) + check_receipt(example):
        assert res.outcome is not Outcome.FAIL, res


def test_serve_command_pins_dtype_context_and_one_image():
    cmd = vllm_server.serve_command("/env/bin/vllm", "Qwen/Qwen3-VL-2B-Instruct", 8000, "half",
                                    4096, 0.85)  # fmt: skip
    joined = " ".join(cmd)
    assert cmd[:3] == ["/env/bin/vllm", "serve", "Qwen/Qwen3-VL-2B-Instruct"]
    assert "--dtype half" in joined and "--max-model-len 4096" in joined
    assert json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1]) == {"image": 1}


def test_start_without_env_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="setup_vllm_env"):
        vllm_server.start(str(tmp_path / "nope"), "m", 8000, "half", 4096, 0.8, 0, tmp_path / "l")
