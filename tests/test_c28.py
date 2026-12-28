"""C28: golden set, replay test, accuracy gate, workflows, CI helpers."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import pytest
import yaml
from PIL import Image

from rvlm.config import REPO_ROOT, load_config
from rvlm.eval import golden
from rvlm.formats.codecs import JsonCodec
from rvlm.validate.layer import Settings

CFG = load_config()
SETTINGS = Settings.load(CFG.resolve(CFG.rules.settings_file))
MIN_SIM = CFG.eval.item_match_min_name_sim
C16 = [json.loads(x) for x in (REPO_ROOT / golden.SERVED_PREDS).read_text().splitlines() if x]
WF = REPO_ROOT / ".github" / "workflows"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_golden(tmp_path: Path, monkeypatch) -> dict:
    """Golden labels = the served model's own decoded outputs (so its F1 is 1.0)."""
    ids = golden.select_ids([r["id"] for r in C16])
    codec = JsonCodec()
    labels = {r["id"]: codec.decode(r["text"]).receipt for r in C16 if r["id"] in ids}
    labels = {k: v for k, v in labels.items() if v is not None}
    gdir = tmp_path / "golden"
    gdir.mkdir()
    (gdir / "labels.jsonl").write_text(
        "".join(json.dumps({"id": k, "label": v}) + "\n" for k, v in sorted(labels.items()))
    )
    monkeypatch.setattr(golden, "GOLDEN_DIR", gdir)
    monkeypatch.setattr(golden, "RELEASES", tmp_path / "releases.json")
    return labels


def test_golden_ids_are_fixed_and_drawn_from_validation():
    ids = [f"cord_validation_{i:04d}" for i in range(100)]
    a = golden.select_ids(ids)
    assert len(a) == 50 == len(set(a)) and a == sorted(a) and set(a) <= set(ids)
    assert a == golden.select_ids(list(reversed(ids)))  # order of the input does not matter


def test_save_and_load_golden(tmp_path):
    recs = [types.SimpleNamespace(receipt_id=f"cord_validation_{i:04d}", label={"menu": [i]})
            for i in range(100)]  # fmt: skip
    ids = golden.save_golden(tmp_path, recs, "rev123")
    loaded = golden.load_golden(tmp_path)
    assert sorted(loaded) == ids and loaded[ids[0]] == {"menu": [int(ids[0][-4:])]}
    readme = (tmp_path / "README.md").read_text()
    assert "CC BY 4.0" in readme and "rev123" in readme and "Random(0)" in readme


def test_evaluate_matches_the_api_status():
    codec = JsonCodec()
    rows = [r for r in C16 if r["text"]][:10]
    receipts = {r["id"]: codec.decode(r["text"]).receipt for r in rows}
    labels = dict(receipts)
    res = golden.evaluate({**receipts, rows[0]["id"]: None}, labels, SETTINGS, MIN_SIM)
    by_id = {r["id"]: r for r in res["rows"]}
    assert by_id[rows[0]["id"]]["status"] == "failed" and by_id[rows[0]["id"]]["reasons"] == [
        "parse"]  # fmt: skip
    assert all(by_id[r["id"]]["exact"] for r in rows[1:]) and res["n"] == 10
    assert sum(res["statuses"].values()) == 10 and res["f1"] < 1.0


def test_replay_reproduces_itself_and_catches_a_broken_rule(tmp_path, monkeypatch):
    _fake_golden(tmp_path, monkeypatch)
    a = golden.replay(REPO_ROOT, SETTINGS, MIN_SIM)
    assert golden.diff_replay(a, golden.replay(REPO_ROOT, SETTINGS, MIN_SIM)) == []
    smoke = _script("smoke_c28")
    with smoke.broken_rule():
        b = golden.replay(REPO_ROOT, SETTINGS, MIN_SIM)
    diff = golden.diff_replay(a, b)
    assert diff and all("status" in d or "reasons" in d for d in diff)
    assert b["statuses"].get("needs_review", 0) > a["statuses"].get("needs_review", 0)
    assert golden.diff_replay(a, golden.replay(REPO_ROOT, SETTINGS, MIN_SIM)) == []  # restored


def test_ci_replay_script(tmp_path, monkeypatch, capsys):
    _fake_golden(tmp_path, monkeypatch)
    replay = _script("ci_replay")
    assert replay.main([]) == 1 and "missing" in capsys.readouterr().out
    assert replay.main(["--write"]) == 0 and replay.main([]) == 0
    with _script("smoke_c28").broken_rule():
        assert replay.main([]) == 1
    assert "REPLAY FAILED" in capsys.readouterr().out


def test_committed_replay_expectation_holds():
    """The CI replay test, also inside pytest: committed outputs, labels and expectation."""
    if not (REPO_ROOT / golden.GOLDEN_DIR / "replay_expected.json").exists():
        pytest.skip("results/golden is written by smoke_c28.py local")
    assert _script("ci_replay").main([]) == 0


def test_gate_rule():
    assert golden.gate(0.5, [])["passed"]
    rel = [{"version": "v1.0.0", "golden": {"f1": 0.85}}]
    assert golden.gate(0.845, rel)["passed"] and golden.gate(0.84, rel)["passed"]  # 1.0 point
    v = golden.gate(0.8399, rel)
    assert not v["passed"] and v["min_f1"] == 0.84 and v["drop_points"] == 1.01
    assert golden.gate(0.95, rel)["passed"]


def test_record_release(tmp_path):
    path = tmp_path / "releases.json"
    res = {"n": 50, "f1": 0.8, "exact": 0.5, "statuses": {"accepted": 40}}
    verdict = golden.gate(0.8, [])
    e = golden.record_release(path, "v1.0.0", res, "m@x", "space:u/s", "abc1234", verdict)
    assert golden.load_releases(path) == [e] and e["golden"]["f1"] == 0.8
    with pytest.raises(ValueError):
        golden.record_release(path, "v1.0.0", res, "m", "e", "c", verdict)


def _jpeg(i: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (i, 0, 0)).save(buf, "JPEG")
    return buf.getvalue()


def test_eval_gate_end_to_end(tmp_path, monkeypatch, capsys):
    """Endpoint mode with a fake client, then saved outputs: pass, record, block."""
    pytest.importorskip("gradio_client")
    labels = _fake_golden(tmp_path, monkeypatch)
    paths = {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "res")}
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update=paths)})
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    recs = [types.SimpleNamespace(receipt_id=k, image_bytes=_jpeg(i), label=v)
            for i, (k, v) in enumerate(sorted(labels.items()))]  # fmt: skip
    monkeypatch.setattr("rvlm.data.cord.download", lambda *a, **k: {"validation": None})
    monkeypatch.setattr("rvlm.data.cord.iter_split", lambda split, path: iter(recs))
    import gradio_client
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "tok")
    calls = []

    class FakeClient:
        def __init__(self, src, token=None, verbose=True, httpx_kwargs=None):
            assert token == "tok"
            assert httpx_kwargs["timeout"].write >= 300  # big photos upload slowly

        def predict(self, f, api_name):
            rid = Path(f["path"] if isinstance(f, dict) else f).stem
            if len(calls) == 7 and not getattr(FakeClient, "resumed", False):
                FakeClient.resumed = True
                raise RuntimeError("You have exceeded your GPU quota")
            calls.append(rid)
            return ("md", {}, {}, {}, {"status": "accepted", "receipt": labels[rid],
                                       "model_version": "m@f_json_s1:x"})  # fmt: skip

    monkeypatch.setattr(gradio_client, "Client", FakeClient)
    gate = _script("eval_gate")
    assert gate.main(["--space", "u/s", "--record", "v1.0.0"]) == 1  # allowance ran out
    assert "INCOMPLETE" in capsys.readouterr().out and len(calls) == 7
    assert gate.main(["--space", "u/s", "--record", "v1.0.0"]) == 0  # resumes, then records
    assert len(calls) == len(labels)
    rel = golden.load_releases(golden.RELEASES)
    assert [r["version"] for r in rel] == ["v1.0.0"] and rel[0]["golden"]["f1"] == 1.0
    assert rel[0]["endpoint"] == "space:u/s" and rel[0]["model"] == "m@f_json_s1:x"
    # saved outputs: the served model's own outputs pass; the zero-shot base model is blocked
    assert gate.main(["--preds", str(REPO_ROOT / golden.SERVED_PREDS), "--record", "v9"]) == 0
    assert (
        "not recorded" in capsys.readouterr().out
        and len(golden.load_releases(golden.RELEASES)) == 1
    )
    b0 = REPO_ROOT / _script("smoke_c28").B0_PREDS
    assert gate.main(["--preds", str(b0)]) == 1
    out = json.loads((tmp_path / "res" / "c28" / f"gate_{gate.slug(str(b0))}.json").read_text())
    assert not out["verdict"]["passed"] and out["verdict"]["last"] == "v1.0.0"


def _wf(name: str) -> dict:
    return yaml.safe_load((WF / name).read_text())


def test_ci_workflow_runs_replay_first_then_lint_and_tests():
    wf = _wf("ci.yml")
    on = wf[True]  # yaml reads the key `on` as True
    assert on["push"]["branches"] == ["**"] and "pull_request" in on
    steps = [s.get("name") or s.get("uses") for s in wf["jobs"]["test"]["steps"]]
    assert steps.index("Replay test") < steps.index("Lint") < steps.index("Tests")
    run = {s.get("name"): s.get("run", "") for s in wf["jobs"]["test"]["steps"]}
    assert run["Replay test"].strip() == "python scripts/ci_replay.py"
    assert "requirements-serve.txt" in run["Install"] and wf["permissions"] == {"contents": "read"}


def test_release_and_gate_workflows():
    rel = _wf("release.yml")
    assert rel[True] == {"push": {"tags": ["v*"]}} and rel["permissions"]["packages"] == "write"
    build = next(s for s in rel["jobs"]["image"]["steps"]
                 if str(s.get("uses", "")).startswith("docker/build-push-action"))  # fmt: skip
    assert build["with"]["file"] == "deploy/docker/api.Dockerfile" and build["with"]["push"]
    space = rel["jobs"]["space"]["steps"]
    assert any("smoke_c27.py --deploy-only" in s.get("run", "") for s in space)
    gate = _wf("eval-gate.yml")
    assert "workflow_dispatch" in gate[True]
    step = next(s for s in gate["jobs"]["gate"]["steps"] if s.get("name") == "Gate")
    assert "${{" not in step["run"]  # the input reaches the shell as a variable, not as code
    for f in ("ci.yml", "release.yml", "eval-gate.yml"):
        for job in _wf(f)["jobs"].values():
            for s in job["steps"]:
                if "uses" in s:
                    assert "@v" in s["uses"], s["uses"]  # pinned to a major version


def test_broken_rule_branch_code_is_valid_python(tmp_path, monkeypatch):
    smoke = _script("smoke_c28")
    src = (REPO_ROOT / "src" / "rvlm" / "validate" / "layer.py").read_text() + smoke.BROKEN_RULE
    (tmp_path / "layer_demo.py").write_text(src)
    spec = importlib.util.spec_from_file_location("layer_demo", tmp_path / "layer_demo.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "layer_demo", mod)  # dataclasses look the module up
    spec.loader.exec_module(mod)
    receipt = {"menu": [{"nm": "a", "price": "1"}], "total": {"total_price": "1"}}
    outcomes = {c.check: c.outcome.value for c in mod.run_checks(receipt)}
    assert outcomes["has_total"] == "fail" and outcomes["parse"] == "pass"


def test_github_helpers(monkeypatch):
    smoke = _script("smoke_c28")
    assert smoke.owner_repo("https://github.com/bahetiaditi/receipt_vlm.git") == (
        "bahetiaditi/receipt_vlm")  # fmt: skip
    assert smoke.owner_repo("git@github.com:a/b.git") == "a/b"
    with pytest.raises(ValueError):
        smoke.owner_repo("https://gitlab.com/a/b")
    seq = [
        {"workflow_runs": []},
        {"workflow_runs": [{"name": "CI", "head_branch": "main", "run_number": 3,
                            "status": "in_progress", "conclusion": None, "html_url": "u",
                            "id": 1}]},
        {"workflow_runs": [{"name": "CI", "head_branch": "main", "run_number": 3,
                            "status": "completed", "conclusion": "failure", "html_url": "u",
                            "id": 1},
                           {"name": "Release", "head_branch": "v1", "run_number": 1,
                            "status": "queued", "conclusion": None, "html_url": "r", "id": 2}]},
        {"jobs": [{"steps": [{"name": "Install", "conclusion": "success"},
                             {"name": "Replay test", "conclusion": "failure"},
                             {"name": "Tests", "conclusion": "skipped"}]}]},
    ]  # fmt: skip
    monkeypatch.setattr(smoke, "gh", lambda path: seq.pop(0))
    monkeypatch.setattr(smoke.time, "sleep", lambda _: None)
    run = smoke.wait_run("o/r", "CI", "abc", "main")
    assert run["conclusion"] == "failure" and smoke.failed_steps("o/r", run) == ["Replay test"]


def test_space_redeploy_keeps_the_video_unless_a_new_one_is_sent(tmp_path):
    s = _script("smoke_c27")
    calls = []
    api = types.SimpleNamespace(
        create_repo=lambda *a, **k: None,
        upload_folder=lambda **k: calls.append(k["delete_patterns"]),
        get_space_runtime=lambda _: types.SimpleNamespace(hardware=s.HARDWARE,
                                                          requested_hardware=s.HARDWARE),
    )  # fmt: skip
    folder = tmp_path / "f"
    folder.mkdir()
    s.deploy(api, "u/s", folder, "m")
    (folder / "demo.mp4").write_bytes(b"x")
    s.deploy(api, "u/s", folder, "m")
    assert "demo.mp4" not in calls[0] and "demo.mp4" in calls[1]
