"""C19: the test run repeats validation exactly, and the script's wiring works end to end."""

from __future__ import annotations

import json
import shutil

import pytest

from rvlm.config import load_config
from rvlm.eval import testrun

CFG = load_config()
RES = CFG.resolve(CFG.paths.results_dir)


def test_conditions_cover_every_claim_and_the_second_dataset():
    cs = {c.name: c for c in testrun.conditions(CFG)}
    assert list(cs) == ["b0_json", "b0_toon", "b1", "b2", "f_json_s0", "f_json_s1", "f_json_s2",
                        "f_toon_s0", "f_json_s1_r1", "f_json_s1_r3", "f_json_s1_r4",
                        "f_json_s1_r5", "f_json_s1_cd_r4", "a4_fp16", "a1_r4", "b0_sroie",
                        "f_sroie"]  # fmt: skip
    assert cs["b1"].server == "base4b" and cs["b1"].model == "Qwen/Qwen3-VL-4B-Instruct"
    assert all(c.server == "lora" for n, c in cs.items() if n != "b1")
    assert cs["b2"].ocr and cs["b2"].max_pixels is None
    assert [cs[f"f_json_s1_r{i}"].max_pixels for i in (1, 3, 4, 5)] == [
        2097152,
        741376,
        441344,
        262144,
    ]
    assert cs["f_json_s1_cd_r4"].constrained and cs["f_json_s1_cd_r4"].max_pixels == 441344
    assert {cs["b0_sroie"].dataset, cs["f_sroie"].dataset} == {"sroie"}
    assert testrun.codec_for(CFG, cs["f_toon_s0"]).name == "toon-comma-pad"
    assert testrun.codec_for(CFG, cs["f_sroie"]).name == "json_sroie"


def test_everything_matches_its_validation_run():
    assert testrun.check_frozen(CFG, RES, testrun.conditions(CFG)) == []
    assert {t: testrun.adapter_sha(RES, t) for t in testrun.ADAPTERS} == {
        "f_json_s0": "be24632092f44218", "f_json_s1": "dcadcc413ae033ed",
        "f_json_s2": "df14f677cd1fc0fc", "f_toon_s0": "17cd73cecb793fcb",
        "f_sroie_json_s1": "ad0cb9e92b459869", "a4_fp16": "d84b9bc120ce28c6",
        "a1_r4": "df7700088c45484c"}  # fmt: skip


def test_a_change_after_validation_is_caught(monkeypatch):
    from rvlm.infer import prompts

    real = prompts.load_prompt
    monkeypatch.setattr(prompts, "load_prompt",
                        lambda n: (real(n)[0], "000000000000") if n == "train_json_v1"
                        else real(n))  # fmt: skip
    cs = testrun.conditions(CFG)
    problems = testrun.check_frozen(CFG, RES, cs)
    assert any(p.startswith("f_json_s0: prompt") for p in problems)
    moved = [c if c.name != "b0_json" else testrun.Condition(**(c.__dict__ | {"max_pixels": 1}))
             for c in cs]  # fmt: skip
    monkeypatch.setattr(prompts, "load_prompt", real)
    assert testrun.check_frozen(CFG, RES, moved) == ["b0_json: max_pixels 1 vs validation 1247232"]


def test_freeze_record():
    f = testrun.freeze_record(CFG, RES, testrun.conditions(CFG), {"f_json_s1": "x"})
    assert len(f["config_sha256"]) == 64 and set(f["splits_sha16"]) == {"cord", "sroie"}
    assert f["prompts"]["zeroshot_json_v2"] == "106ca0f1f149"
    assert f["adapters"]["f_json_s1"]["found"] and not f["adapters"]["a4_fp16"]["found"]


# ---- the script, end to end, with GPU, network and OCR replaced -----------------------


class FakeCord:
    def __init__(self, i):
        from rvlm.testing.synthetic import make_receipt

        r = make_receipt(i)
        self.receipt_id, self.label = f"cord_test_{i:04d}", r.label
        import io

        buf = io.BytesIO()
        r.image.save(buf, format="PNG")
        self.image_bytes, self.raw_gt, self._img = buf.getvalue(), json.dumps(r.label), r.image

    def image(self):
        return self._img


class FakeSroie:
    def __init__(self, i):
        from PIL import Image

        self.receipt_id = f"sroie_test_X{i:04d}"
        self.label = {"sroie": {"company": f"KEDAI {i}", "total": "9.00"}}
        self._img = Image.new("RGB", (64, 128), "white")

    def image(self):
        return self._img


def test_smoke_c19_dry_run(tmp_path, monkeypatch, capsys):
    import runpy

    from rvlm.data import cord, sroie
    from rvlm.data import splits as cord_splits
    from rvlm.deploy import merge
    from rvlm.infer import backends, runner, vllm_server
    from rvlm.infer.report import report_from_texts
    from rvlm.train import experiment

    res = tmp_path / "results"
    for d in ("c07_1", "c08", "c09", "c11", "c12", "c13", "c15", "c16", "c18", "c18_2"):
        shutil.copytree(RES / d, res / d, ignore=shutil.ignore_patterns("*.log", "preds_*"))
    cfg = CFG.model_copy(update={
        "paths": CFG.paths.model_copy(update={"results_dir": str(res),
                                              "data_dir": str(tmp_path / "data")}),
        "ocr": CFG.ocr.model_copy(update={"cache_dir": str(tmp_path / "ocr")}),
        "inference": CFG.inference.model_copy(update={"cache_file": str(tmp_path / "c.sqlite")}),
    })  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)

    def find(roots, tag, sha, unzip_to):
        if tag == "a1_r4":
            raise FileNotFoundError("not attached")
        return tmp_path / "adapters" / tag

    monkeypatch.setattr(merge, "find_adapter", find)
    recs = [FakeCord(i) for i in range(4)]
    monkeypatch.setattr(cord, "download", lambda *a, **k: {"test": None})
    monkeypatch.setattr(cord, "iter_split", lambda *a: recs)
    monkeypatch.setattr(
        cord_splits,
        "read",
        lambda p: {
            "splits": {
                "test": {
                    r.receipt_id: cord_splits.fingerprint(r.image_bytes, r.raw_gt) for r in recs
                }
            }
        },
    )
    srecs = [FakeSroie(i) for i in range(3)]
    frozen_sroie = json.loads(CFG.resolve(CFG.data.sroie.splits_file).read_text())["splits"]
    monkeypatch.setattr(sroie, "find_roots", lambda *a: [])
    monkeypatch.setattr(sroie, "load", lambda *a: ({"test": srecs}, None))
    monkeypatch.setattr(sroie, "splits_file", lambda *a: {"splits": frozen_sroie})
    ocr = tmp_path / "ocr"
    ocr.mkdir()
    (ocr / "cord_test.jsonl").write_text("".join(
        json.dumps({"id": r.receipt_id, "texts": ["TOTAL", "9,000"], "boxes": [[0, 0, 9, 9]] * 2,
                    "scores": [1.0, 1.0]}) + "\n" for r in recs))  # fmt: skip

    class Proc:
        def poll(self):
            return None

    started = []

    def start(env, model, port, *a, **k):
        started.append((model, port, k.get("gpu"), sorted(k.get("lora") or {})))
        return Proc()

    monkeypatch.setattr(vllm_server, "start", start)
    monkeypatch.setattr(vllm_server, "stop", lambda p: None)
    monkeypatch.setattr(vllm_server, "log_facts", lambda p: [])
    monkeypatch.setattr(backends.OpenAIServerBackend, "wait_until_ready", lambda self, **k: True)
    monkeypatch.setattr(experiment, "gpu_count", lambda: 2)
    calls = []

    def fake_run(records, backend, codec, prompt, spec, cache, version, *a, texts=None, **k):
        calls.append((backend.model, spec.max_pixels, bool(backend.extra_body), texts is not None))
        g = {r.receipt_id: r.label for r in records}
        out = [codec.encode(r.label) for r in records]
        return report_from_texts(list(g), out, g, codec, 0.5, wall_s=1.0)

    monkeypatch.setattr(runner, "run_condition", fake_run)
    monkeypatch.setattr("sys.argv", ["smoke_c19.py"])
    code = None
    try:
        runpy.run_path(str(CFG.resolve("scripts/smoke_c19.py")), run_name="__main__")
    except SystemExit as e:
        code = e.code
    out = capsys.readouterr().out
    assert code == 0, out
    assert "adapter a1_r4: not attached, its condition is skipped" in out
    assert started[0][:3] == ("Qwen/Qwen3-VL-4B-Instruct", 8002, "0")
    assert started[1][:3] == ("Qwen/Qwen3-VL-2B-Instruct", 8001, "1")
    assert started[1][3] == ["a4_fp16", "f_json_s0", "f_json_s1", "f_json_s2",
                             "f_sroie_json_s1", "f_toon_s0"]  # fmt: skip
    assert calls[0][0] == "Qwen/Qwen3-VL-4B-Instruct" and calls[-1][3]  # B1 first, B2 last
    assert ("f_json_s1", 441344, True, False) in calls  # constrained at R4
    s = json.loads((res / "c19" / "summary.json").read_text())
    assert len(s["rows"]) == 16 and not s["errors"]
    assert all(r["f1"] == 1.0 for r in s["rows"])
    t = json.loads((res / "c19" / "b2.json").read_text())
    assert t["split"] == "test" and t["input"] == "ocr_text" and t["prompt_hash"] == "9568e2f1cdc6"
    assert (
        json.loads((res / "c19" / "frozen.json").read_text())["adapters"]["a1_r4"]["found"] is False
    )
    assert "C19 SMOKE PASSED" in out


def test_missing_required_adapter_stops_before_gpu(tmp_path, monkeypatch, capsys):
    import runpy

    from rvlm.deploy import merge
    from rvlm.infer import vllm_server

    res = tmp_path / "results"
    shutil.copytree(RES, res, ignore=shutil.ignore_patterns("*.log", "preds_*", "*.jsonl"))
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update={"results_dir": str(res)})})
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)

    def find(roots, tag, sha, unzip_to):
        raise FileNotFoundError(f"no adapter with sha {sha} for {tag}")

    monkeypatch.setattr(merge, "find_adapter", find)
    monkeypatch.setattr(vllm_server, "start", lambda *a, **k: pytest.fail("GPU work started"))
    monkeypatch.setattr("sys.argv", ["smoke_c19.py"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(CFG.resolve("scripts/smoke_c19.py")), run_name="__main__")
    assert e.value.code == 1 and "Required adapter missing" in capsys.readouterr().out
