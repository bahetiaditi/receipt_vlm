"""C21: verdict rules and their application to the committed test run."""

from __future__ import annotations

import json

import pytest

from rvlm.config import load_config
from rvlm.eval import verdicts
from rvlm.eval.claims import claim4

CFG = load_config()
RES = CFG.resolve(CFG.paths.results_dir)
R = CFG.decision_rules


def test_claim4_boundaries():
    assert claim4(0.50, 0.70, R)["verdict"] == "supported"
    assert claim4(0.49, 0.99, R)["verdict"] == "inconclusive"
    assert claim4(0.90, 0.69, R)["verdict"] == "inconclusive"
    assert claim4(0.90, 0.49, R)["verdict"] == "falsified"


def test_seed_average_averages_counts_per_receipt():
    a = [{"id": "x", "tp": 2, "fp": 0, "fn": 1}, {"id": "y", "tp": 1, "fp": 1, "fn": 0}]
    b = [{"id": "y", "tp": 3, "fp": 1, "fn": 0}, {"id": "x", "tp": 0, "fp": 2, "fn": 1}]
    avg = {r["id"]: r for r in verdicts.seed_average([a, b])}
    assert avg["x"] == {"id": "x", "tp": 1.0, "fp": 1.0, "fn": 1.0}
    assert avg["y"]["tp"] == 2.0
    with pytest.raises(ValueError):
        verdicts.seed_average([a, b[:1]])


def test_route_rows_reproduces_c17():
    from rvlm.infer.report import load_rows
    from rvlm.validate.layer import Settings, route_rows

    s = Settings.load(CFG.resolve(CFG.rules.settings_file))
    x = route_rows(load_rows(RES / "c16" / "preds_f_json_free_r4.jsonl"), s)
    c17 = json.loads((RES / "c17" / "summary.json").read_text())["routing"]["free_r4"]
    assert (x["review"], x["precision"], x["recall"]) == (
        c17["review"],
        c17["flag_precision"],
        c17["flag_recall"],
    )


def test_prompt_overhead_is_constant():
    assert verdicts.prompt_overhead(RES) == 19.0


def test_verdicts_on_the_committed_test_run():
    v = verdicts.compute(CFG, RES)
    assert [v[k]["verdict"] for k in ("claim1", "claim2a", "claim2b", "claim3", "claim4")] == [
        "supported",
        "inconclusive",
        "falsified",
        "inconclusive",
        "inconclusive",
    ]
    assert v["f_json"]["f1_seed_averaged"] == 0.8632 and v["cord_receipts"] == 100
    assert v["claim3"]["levels_at_or_below_token_fraction"] == ["R4", "R5"]
    assert v["claim3"]["loss_points"] == {"R4": 4.06, "R5": 6.92}
    assert v["claim2b"]["token_criterion"] == "failed"
    assert v["sroie"]["receipts"] == 347 and v["sroie"]["lo"] > 0
    # the committed files are what this code produces
    assert json.loads((RES / "c21" / "verdicts.json").read_text()) == json.loads(json.dumps(v))
    assert (RES / "c21" / "verdicts.md").read_text() == verdicts.markdown(v)
    md = verdicts.markdown(v)
    assert "| 1. Fine-tuning beats zero-shot and OCR | supported |" in md


def test_smoke_refuses_a_changed_config(tmp_path, monkeypatch, capsys):
    import runpy
    import shutil

    shutil.copytree(RES / "c19", tmp_path / "c19", ignore=shutil.ignore_patterns("preds_*"))
    f = json.loads((tmp_path / "c19" / "frozen.json").read_text())
    f["config_sha256"] = "0" * 64
    (tmp_path / "c19" / "frozen.json").write_text(json.dumps(f))
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(
        update={"results_dir": str(tmp_path)})})  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("sys.argv", ["smoke_c21.py"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(CFG.resolve("scripts/smoke_c21.py")), run_name="__main__")
    assert e.value.code == 1 and "changed since the test run" in capsys.readouterr().out
