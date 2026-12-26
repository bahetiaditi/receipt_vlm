"""C27: the ZeroGPU Space: in-process backend, demo page, bundle, deploy script."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import types
import urllib.request
from pathlib import Path

import pytest
import yaml
from PIL import Image

from rvlm.config import REPO_ROOT, load_config

pytest.importorskip("prometheus_client")  # the serving extra (requirements-serve.txt)

from rvlm.serving import space as sp  # noqa: E402
from rvlm.serving.app import build_service  # noqa: E402
from rvlm.serving.backends import Backends, ReplayBackend  # noqa: E402
from rvlm.serving.settings import load_settings  # noqa: E402

CFG = load_config()
RES = REPO_ROOT / "results"
C25 = [json.loads(x) for x in (RES / "c25" / "preds_live_json.jsonl").read_text().splitlines()]


def _script():
    path = REPO_ROOT / "scripts" / "smoke_c27.py"
    spec = importlib.util.spec_from_file_location("smoke_c27", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jpeg(seed: int, size=(400, 700)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (seed * 37 % 256, 20, 20)).save(buf, "JPEG")
    return buf.getvalue()


def _local_service(text_for: dict, default: str | None = None):
    settings = load_settings(env={"RVLM_MODELS": json.dumps({"json": "m", "toon": None})})
    local = ReplayBackend(text_for, default=default)
    local.info = lambda: {"backend": "fake"}
    return build_service(CFG, settings, local=local), local


def test_local_backend_answers_everything_and_has_no_constrained_decoding():
    s = load_settings(env={})
    local = types.SimpleNamespace(info=lambda: {"backend": "transformers"})
    b = Backends(s, local=local)
    assert b.get("json", False) is local and b.ready() and not b.supports_constrained
    assert b.describe() == "local:transformers"
    with pytest.raises(ValueError):
        b.get("json", True)
    assert Backends(s).supports_constrained  # the vLLM and llama.cpp servers have it


def test_space_service_never_retries_constrained_and_refuses_it():
    """A parse failure is reported, not retried (the API retries on vLLM: C25)."""
    svc, local = _local_service({}, default="not json at all")
    code, body = svc.extract(_jpeg(1), "json", None)
    assert code == 200 and body["status"] == "failed" and body["retry"] is None
    assert len(local.calls) == 1
    code, body = svc.extract(_jpeg(1), "json", True)
    assert code == 400 and "not available" in body["detail"]


def test_about_quotes_the_committed_results():
    about = sp.about_markdown(RES, "Aditibaheti/receipt-vlm-qwen3vl-2b", "4a820b8e" + "0" * 32)
    c26 = json.loads((RES / "c26" / "summary.json").read_text())
    c19 = json.loads((RES / "c19" / "f_json_s1_r4.json").read_text())
    u32 = c26["scenarios"]["json_u32"]
    for part in (f"{c19['f1']:.2f}", f"{u32['throughput_rps']:.1f}",
                 f"${u32['cost_per_1000_usd']['gpu_only']:.2f}", "ZeroGPU", "`4a820b8e`",
                 "CC BY 4.0"):  # fmt: skip
        assert part in about, part
    # C27.1: the Space shows the demo and the video; it does not discuss the CPU plan
    for absent in ("CPU", "paid", "llama.cpp", "GGUF"):
        assert absent not in about, absent


def test_readme_links_the_live_demo_and_the_video():
    readme = (REPO_ROOT / "README.md").read_text()
    space = f"https://huggingface.co/spaces/Aditibaheti/{_script().SPACE_NAME}"
    assert f"({space})" in readme and f"({space}/resolve/main/demo.mp4)" in readme


def test_stats_count_and_summarise():
    clock = iter([0.0]).__next__
    st = sp.Stats(window=3, clock=clock)
    assert "No requests" in st.markdown()
    for status, secs in [("accepted", 4.0), ("needs_review", 6.0), ("rejected", 0.1),
                         ("accepted", 5.0)]:  # fmt: skip
        st.add(status, secs)
    md = st.markdown()
    assert "| 4 | 2 | 1 | 1 | 33% |" in md  # review rate over the two answered kinds
    assert "last 3 requests: p50 5.0 s, p95 6.0 s" in md  # the window drops the oldest


def test_page_helpers():
    r = {"menu": [{"nm": "Es Teh", "cnt": "2", "price": "10.000"}],
         "sub_total": {"subtotal_price": "10.000"}, "total": {"total_price": "11.000"}}  # fmt: skip
    assert sp.rows_items(r) == [["Es Teh", "2", "", "10.000"]]
    assert sp.rows_totals(r) == [["sub_total.subtotal_price", "10.000"],
                                 ["total.total_price", "11.000"]]  # fmt: skip
    assert sp.rows_items(None) == [] and sp.rows_totals(None) == []
    body = {"status": "needs_review", "review_reasons": ["schema"], "usage": {"model_ms": 900},
            "checks": [{"check": "schema", "outcome": "fail", "routes": True,
                        "detail": "x"}]}  # fmt: skip
    assert sp.rows_checks(body) == [["schema", "fail", "yes", "x"]]
    md = sp.status_markdown(200, body, 2.0)
    assert "Needs review" in md and "schema" in md
    assert "HTTP 413" in sp.status_markdown(413, {"detail": "too big"}, 0.1)


def test_handler_runs_the_api_pipeline(tmp_path):
    data = _jpeg(2)
    receipt = next(r["receipt"] for r in C25 if r["status"] == "accepted")
    svc, _ = _local_service({hashlib.sha256(data).hexdigest(): json.dumps(receipt)})
    st = sp.Stats()
    handle = sp.make_handler(svc, st)
    assert handle(None)[0].startswith("Upload")

    (tmp_path / "x.jpg").write_bytes(data)
    status, items, totals, checks, body = handle(str(tmp_path / "x.jpg"))
    assert body["receipt"] == receipt and items and checks and st.counts[body["status"]] == 1

    # with a GPU wrapper only the model call is wrapped; stats still count in this process
    wrapped = []

    def gpu(f):
        def call(data):
            wrapped.append(len(data))
            return f(data)

        return call

    handle = sp.make_handler(svc, st, gpu)
    assert handle(None)[0].startswith("Upload") and not wrapped
    handle(str(tmp_path / "x.jpg"))
    assert wrapped == [len(data)] and sum(st.counts.values()) == 2


def test_space_tooling_is_pinned_to_the_space_sdk():
    lines = [x for x in (REPO_ROOT / "requirements-space.txt").read_text().splitlines()
             if x and not x.startswith("#")]  # fmt: skip
    assert lines == [
        f"gradio=={_script().SDK_VERSION}",
        "gradio_client==2.7.2",
        "imageio-ffmpeg==0.7.0",
    ]


def test_space_requirements_match_the_training_environment():
    req = dict(x.split("==") for x in (REPO_ROOT / "space" / "requirements.txt")
               .read_text().splitlines() if x and not x.startswith("#"))  # fmt: skip
    train = (REPO_ROOT / "requirements-train.txt").read_text()
    base = (REPO_ROOT / "requirements.txt").read_text()
    assert f"transformers=={req['transformers']}" in train
    assert (
        f"tokenizers=={req['tokenizers']}" in base and f"toon-format=={req['toon-format']}" in base
    )
    major, minor = map(int, req["torch"].split(".")[:2])
    assert (2, 8) <= (major, minor) <= (2, 13)  # the torch versions ZeroGPU supports
    # without torchvision the Space failed at start (Qwen3VLVideoProcessor needs it);
    # torchvision 0.N pairs with torch 2.(N-15)
    assert req["torchvision"].split(".")[:2] == ["0", str(minor + 15)]
    assert "gradio" not in req  # comes from sdk_version


def _records():
    return {rid: types.SimpleNamespace(receipt_id=rid, image_bytes=_jpeg(i), label=None)
            for i, rid in enumerate(_script().EXAMPLES)}  # fmt: skip


def test_space_bundle(tmp_path):
    s = _script()
    (tmp_path / "v.mp4").write_bytes(b"mp4")
    out = s.build_space(REPO_ROOT, tmp_path / "space", _records(), "u/m", "a" * 40,
                        tmp_path / "v.mp4")  # fmt: skip
    assert (out / "demo.mp4").read_bytes() == b"mp4" and "Demo video" in (
        out / "README.md"
    ).read_text()
    bare = s.build_space(REPO_ROOT, tmp_path / "bare", _records(), "u/m", "a" * 40)
    assert not (bare / "demo.mp4").exists() and "Demo video" not in (bare / "README.md").read_text()
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    for need in ("app.py", "requirements.txt", "README.md", "about.md", "space.json",
                 "configs/config.yaml", "configs/serving.yaml",
                 "results/c17/rule_settings.json", "src/rvlm/serving/space.py",
                 "src/rvlm/serving/local.py", "examples/cord_test_0075.jpg"):  # fmt: skip
        assert need in names, need
    assert not any("__pycache__" in n or n.startswith("src/rvlm/testing") for n in names)
    front = yaml.safe_load((out / "README.md").read_text().split("---")[1])
    assert front["sdk"] == "gradio" and front["sdk_version"] == s.SDK_VERSION
    assert front["app_file"] == "app.py" and front["suggested_hardware"] == "zero-a10g"
    assert len(front["short_description"]) <= 60 and front["models"] == ["u/m"]
    assert json.loads((out / "space.json").read_text()) == {"model_repo": "u/m",
                                                           "revision": "a" * 40}  # fmt: skip
    # the config resolves from the Space root, as REPO_ROOT does in the repo
    assert (out / "src" / "rvlm" / "config.py").exists()


def _ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _tiny_video(path: Path) -> Path | None:
    """Two seconds of a test pattern, or None without ffmpeg."""
    exe = _ffmpeg()
    if exe is None:
        return None
    subprocess.run([exe, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=320x200:rate=30:duration=2", str(path)], check=True)  # fmt: skip
    return path


def test_demo_video_is_made_small_and_browser_ready(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "make_demo_video", REPO_ROOT / "scripts" / "make_demo_video.py"
    )
    mv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mv)
    cmd = mv.command("ffmpeg", Path("a.mov"), Path("b.mp4"), 26, "libx264")
    for part in ("libx264", "26", "yuv420p", "+faststart", "-an", "scale='min(1920,iw)':-2,fps=30"):
        assert part in cmd, part
    assert "-b:v" in mv.command("ffmpeg", Path("a"), Path("b"), 26, "h264_videotoolbox")
    if _ffmpeg() is None:
        pytest.skip("no ffmpeg (pip install -r requirements-space.txt)")
    src = _tiny_video(tmp_path / "rec.mov")
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(
        update={"data_dir": str(tmp_path / "data")})})  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    assert mv.main(["--src", str(src)]) == 0
    out = tmp_path / "data" / "c27" / "demo.mp4"
    head = out.read_bytes()[:64]
    assert b"ftyp" in head and b"moov" in out.read_bytes()[:4096]  # index at the start
    assert mv.main(["--src", str(tmp_path / "missing.mov")]) == 1


def _free_port() -> int:
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        return so.getsockname()[1]


def test_space_runs_end_to_end_with_a_fake_model(tmp_path):
    """The real bundle and app.py, Gradio and its API; only the model and ZeroGPU are fakes."""
    if importlib.util.find_spec("gradio") is None:  # runs in the subprocess only
        pytest.skip("gradio not installed")
    gc = pytest.importorskip("gradio_client")
    s = _script()
    recs = _records()
    video = _tiny_video(tmp_path / "v.mp4")
    out = s.build_space(REPO_ROOT, tmp_path / "space", recs, "u/m", "a" * 40, video)
    good = [r["receipt"] for r in C25 if r["status"] == "accepted"][:3]
    replay = {hashlib.sha256(r.image_bytes).hexdigest(): json.dumps(good[i])
              for i, r in enumerate(recs.values())}  # fmt: skip
    (out / "src" / "rvlm" / "serving" / "local.py").write_text(
        "import json\nfrom rvlm.serving.backends import ReplayBackend\n"
        "class TransformersBackend(ReplayBackend):\n"
        "    def __init__(self, model_id, revision, dtype, device):\n"
        f"        super().__init__(json.loads({json.dumps(json.dumps(replay))}))\n"
        "        self.args = (model_id, revision, dtype, device)\n"
        "    def info(self):\n        return {'backend': 'fake'}\n"
    )
    (out / "spaces.py").write_text(
        "import json, pathlib\n"
        "def GPU(duration=60):\n"
        "    pathlib.Path('gpu.json').write_text(json.dumps({'duration': duration}))\n"
        "    return lambda f: f\n"
    )
    port = _free_port()
    env = os.environ | {"GRADIO_ANALYTICS_ENABLED": "False", "RVLM_DEVICE": "cpu"}
    code = ("import app; assert app.backend.args == ('u/m', 'a' * 40, 'float16', 'cpu'); "
            f"app.demo.launch(server_name='127.0.0.1', server_port={port})")  # fmt: skip
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=out, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)  # fmt: skip
    try:
        for _ in range(150):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1).close()
                break
            except OSError:
                if proc.poll() is not None:
                    pytest.fail(proc.stderr.read().decode()[-2000:])
                time.sleep(0.2)
        client = gc.Client(f"http://127.0.0.1:{port}/", verbose=False, analytics_enabled=False)
        assert list(client.view_api(print_info=False, return_format="dict")
                    ["named_endpoints"]) == ["/extract"]  # fmt: skip
        for ex in sorted((out / "examples").iterdir()):
            res = client.predict(gc.handle_file(str(ex)), api_name="/extract")
            body = res[-1]
            want = good[[r.receipt_id for r in recs.values()].index(ex.stem)]
            assert body["receipt"] == want and body["status"] in ("accepted", "needs_review")
            assert body["model_version"].startswith("u/m@")
        assert json.loads((out / "gpu.json").read_text()) == {"duration": 30}
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/config", timeout=10).read()
        assert (b"Demo video" in page) == (video is not None)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        proc.stderr.close()


class _FakeApi:
    def __init__(self, stages):
        self.stages, self.calls = list(stages), []

    def whoami(self):
        return {"name": "someone"}

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw["repo_id"], kw))

    def get_space_runtime(self, repo_id):
        stage = self.stages.pop(0) if len(self.stages) > 1 else self.stages[0]
        return types.SimpleNamespace(stage=stage, hardware="zero-a10g",
                                     requested_hardware="zero-a10g")  # fmt: skip

    def request_space_hardware(self, *a, **kw):
        self.calls.append(("request_space_hardware", a, kw))

    def fetch_space_logs(self, repo_id, build=False):
        return ["log line"]


def _dry_run(tmp_path, monkeypatch, api, fail_at=None, argv=()):
    s = _script()
    ids = [r["id"] for r in C25][:4]
    by_id = {r["id"]: r for r in C25}
    recs = {rid: types.SimpleNamespace(receipt_id=rid, image_bytes=_jpeg(i), label=by_id[rid]
                                       ["receipt"]) for i, rid in enumerate(ids)}  # fmt: skip
    for i, rid in enumerate(s.EXAMPLES):  # the examples must exist for build_space
        recs.setdefault(rid, types.SimpleNamespace(receipt_id=rid, image_bytes=_jpeg(10 + i),
                                                   label={}))  # fmt: skip
    res = tmp_path / "results"
    (res / "c25").mkdir(parents=True, exist_ok=True)
    (res / "c25" / "preds_live_json.jsonl").write_text(
        (RES / "c25" / "preds_live_json.jsonl").read_text()
    )
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(
        update={"results_dir": str(res), "data_dir": str(tmp_path / "data")})})  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("rvlm.data.cord.download", lambda *a, **k: {"test": None})
    monkeypatch.setattr(
        "rvlm.data.cord.iter_split",
        lambda split, path: iter(sorted(recs.values(), key=lambda r: r.receipt_id)),
    )
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token=None: api)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "tok")
    sent = []

    class FakeClient:
        def __init__(self, src, token=None, verbose=True):
            assert src == "someone/receipt-vlm-demo" and token == "tok"

        def predict(self, f, api_name):
            assert api_name == "/extract"
            rid = Path(f["path"] if isinstance(f, dict) else f).stem
            if fail_at is not None and len(sent) == fail_at:
                raise RuntimeError("You have exceeded your GPU quota")
            sent.append(rid)
            body = {"status": "accepted", "receipt": by_id[rid]["receipt"],
                    "usage": {"model_ms": 2500.0}}  # fmt: skip
            return ("md", {}, {}, {}, body)

    import gradio_client

    monkeypatch.setattr(gradio_client, "Client", FakeClient)
    monkeypatch.setattr(s.time, "sleep", lambda _: None)
    rc = s.main(["--n", "4", *argv])
    return rc, res, sent


def test_smoke_deploys_waits_checks_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("gradio_client")
    api = _FakeApi(["BUILDING", "APP_STARTING", "RUNNING"])
    rc, res, sent = _dry_run(tmp_path, monkeypatch, api, fail_at=2)
    assert rc == 1 and len(sent) == 2  # the allowance ran out: partial, resumable
    create = next(c for c in api.calls if c[0] == "create_repo")
    assert create[2]["space_sdk"] == "gradio" and create[2]["space_hardware"] == "zero-a10g"
    assert create[2]["private"] is False
    upload = next(c for c in api.calls if c[0] == "upload_folder")
    assert Path(upload[2]["folder_path"], "app.py").exists()
    rc, res, sent2 = _dry_run(tmp_path, monkeypatch, _FakeApi(["RUNNING"]), argv=["--skip-deploy"])
    assert rc == 0 and len(sent2) == 2  # only the two missing receipts were sent again
    summary = json.loads((res / "c27" / "summary.json").read_text())
    assert summary["n"] == 4 and summary["diff_points"] == 0.0
    assert summary["identical_receipts"] == 4 and all(summary["checks"].values())


def test_smoke_reports_a_failed_build(tmp_path, monkeypatch, capsys):
    pytest.importorskip("gradio_client")
    rc, _, sent = _dry_run(tmp_path, monkeypatch, _FakeApi(["BUILDING", "BUILD_ERROR"]))
    out = capsys.readouterr().out
    assert rc == 1 and not sent and "log line" in out and "Space not running" in out


def test_transformers_backend_on_a_tiny_model(tmp_path):
    pytest.importorskip("torch")
    from rvlm.infer.backends import GenRequest
    from rvlm.serving.local import TransformersBackend
    from rvlm.testing import tiny_vlm

    proc = tiny_vlm.processor()
    tiny_vlm.model(proc.tokenizer).save_pretrained(str(tmp_path / "m"))
    proc.save_pretrained(str(tmp_path / "m"))
    b = TransformersBackend(str(tmp_path / "m"), None, "float32", "cpu")
    assert b.info() == {"backend": "transformers", "model": str(tmp_path / "m"),
                        "revision": None, "dtype": "float32"}  # fmt: skip
    img = Image.new("RGB", (64, 64), (200, 200, 200))
    res = b.generate([GenRequest("k", img, "Extract.", 4)])[0]
    assert res.error is None and res.output_tokens is not None and res.output_tokens <= 4
    assert re.match(r"^cpu", str(next(b.model.parameters()).device))
