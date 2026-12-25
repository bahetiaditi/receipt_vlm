"""C18.1: the release switches to the fp16-LoRA model; card, checks and publishing."""

from __future__ import annotations

import json

from rvlm.config import load_config
from rvlm.deploy import release
from rvlm.deploy.model_card import model_card

CFG = load_config()
RES = CFG.resolve(CFG.paths.results_dir)
S = {"f1": 0.9177, "exact": 0.61, "mean_output_tokens": 108.7}


def card(**kw):
    args = dict(repo="u/receipt-vlm", base_id="Qwen/Qwen3-VL-2B-Instruct",
                adapter_tag="a4_fp16", adapter_sha="d84b9bc120ce28c6",
                prompt="Extract the contents of this receipt as JSON.", val=S,
                seeds={"min": 0.8866, "max": 0.903, "mean": 0.895, "deployed": 1},
                baselines={"Previous release (QLoRA, seed 1)": {"f1": 0.8954, "exact": 0.56,
                                                                "mean_output_tokens": 108.6},
                           "This model": S},
                merge_check={"merged_f1": 0.9177, "adapter_f1": 0.9177},
                github="https://github.com/x/y", recipe="lora_fp16",
                previous={"f1": 0.8954, "hub_revision": "4a820b8e"})  # fmt: skip
    return model_card(**(args | kw))


def test_lora_card_says_what_was_trained_and_what_it_replaced():
    c = card()
    head = c.split("---", 2)[1]
    assert "- lora\n" in head and "qlora" not in head
    assert "fine-tuned with LoRA" in c and "Plain LoRA on the fp16 base" in c
    assert "QLoRA (4-bit NF4 base) scored 89.5 on validation" in c and "revision 4a820b8e" in c
    assert "| This model | 91.8 | 61.0 | 108.7 |" in c
    assert "Three seeds of the QLoRA fine-tune score 88.7 to 90.3" in c and "one seed" in c
    assert "None" not in c and "{" not in c.split("```python")[0].split("---", 2)[2]


def test_qlora_card_unchanged_by_default():
    c = card(recipe="qlora", previous=None, adapter_tag="f_json_s1")
    assert "- qlora\n" in c and "the\nmedian of three seeds" in c


def test_serving_check_and_identical_outputs():
    assert release.serving_check(0.9177, 0.905, 2.0) == {
        "loss_points": 1.27,
        "max_loss_points": 2.0,
        "keeps_serving_level": True,
    }
    assert release.serving_check(0.92, 0.89, 2.0)["keeps_serving_level"] is False
    a = [{"id": "x", "text": "1"}, {"id": "y", "text": "2"}]
    assert release.identical_outputs(a, [{"id": "y", "text": "2"}, {"id": "x", "text": "9"}]) == 1


def test_publish_pushes_model_adapter_and_card(tmp_path, monkeypatch):
    import sys
    import types

    calls = []

    class Api:
        def __init__(self, token):
            calls.append(("token", token))

        def create_repo(self, repo, private, exist_ok):
            calls.append(("create", repo, private))

        def upload_folder(self, repo_id, folder_path, commit_message, path_in_repo=None):
            calls.append(("upload", path_in_repo, commit_message))

        def model_info(self, repo):
            return types.SimpleNamespace(sha="abcdef1234")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    (tmp_path / "m").mkdir()
    out = release.publish("t", "u/r", False, tmp_path / "m", tmp_path / "a", "# card", "Release",
                          log=lambda *a: None)  # fmt: skip
    assert out == "https://huggingface.co/u/r (commit abcdef12)"
    assert (tmp_path / "m" / "README.md").read_text() == "# card"
    assert [c[1] for c in calls if c[0] == "upload"] == [None, "adapter"]


def test_smoke_c18_1_dry_run(tmp_path, monkeypatch, capsys):
    """The whole script with GPU parts replaced: files, checks and card wiring."""
    import runpy

    import pytest

    pytest.importorskip("torch")  # the script imports torch first
    import shutil

    from rvlm.data import cord
    from rvlm.deploy import merge as merge_mod
    from rvlm.infer import report

    res = tmp_path / "results"
    for d in ("c07_1", "c08", "c09", "c13", "c14", "c16", "c18"):
        shutil.copytree(RES / d, res / d, ignore=shutil.ignore_patterns("*.log"))
    a4 = CFG.deploy.model_copy(update={"adapter_tag": "a4_fp16", "adapter_sha": "d84b9bc120ce28c6",
                                       "adapter_run": "c18", "recipe": "lora_fp16"})  # fmt: skip
    cfg = CFG.model_copy(update={"deploy": a4, "paths": CFG.paths.model_copy(
        update={"results_dir": str(res)})})  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(merge_mod, "find_adapter", lambda *a: tmp_path / "adapter")
    monkeypatch.setattr(merge_mod, "load_fp16_base", lambda *a: (object(), object()))
    monkeypatch.setattr(merge_mod, "merge", lambda *a: {"lora_layers_merged": 196,
                                                         "size_gb": 4.27})  # fmt: skip
    monkeypatch.setattr(cord, "download", lambda *a, **k: {"validation": None})

    class Rec:
        def __init__(self, rid):
            self.receipt_id, self.label = rid, {}

    ids = [json.loads(ln)["id"] for ln in (res / "c18" / "preds_a4_fp16.jsonl").open()]
    monkeypatch.setattr(cord, "iter_split", lambda *a: [Rec(i) for i in ids])
    monkeypatch.setattr(release, "serve_and_score",
                        lambda cfg, path, runs, *a, **k: {n: n for n in runs})  # fmt: skip
    monkeypatch.setattr(release, "hf_token", lambda: None)

    def fake_save(rep, golds, out_dir, name, meta):
        src = "c18/preds_a4_fp16.jsonl"  # same rows at R2 and R4: both checks pass
        shutil.copy(res / src, out_dir / f"preds_{name}.jsonl")
        s = json.loads((res / src.replace("preds_", "").replace(".jsonl", ".json")).read_text())
        return s | {"name": name}

    monkeypatch.setattr(report, "save_run", fake_save)
    monkeypatch.setattr("sys.argv", ["smoke_c18_1.py"])
    try:
        runpy.run_path(str(CFG.resolve("scripts/smoke_c18_1.py")), run_name="__main__")
    except SystemExit as e:
        code = e.code
    out = capsys.readouterr().out
    assert code == 0, out
    assert "identical outputs on 100/100 -> PASS" in out
    assert "Serving check: R2 0.9177 -> R4 0.9177 (loss 0.0 points, max 2.0) -> PASS" in out
    assert "previous release 0.8854 -> this release 0.9177" in out
    assert "skipped: no HF_TOKEN" in out
    s = json.loads((res / "c18_1" / "summary.json").read_text())
    assert s["previous_hub_revision"] == "4a820b8e" and s["recipe"] == "lora_fp16"
    assert "Previous release (QLoRA, seed 1)" in (res / "c18_1" / "model_card.md").read_text()
