"""C29: figures and case studies from committed results."""

from __future__ import annotations

import importlib.util
import io
import json
import types

import pytest
from PIL import Image

from rvlm.config import REPO_ROOT, load_config
from rvlm.eval import figures as f

RES = REPO_ROOT / "results"
CFG = load_config()


def test_routing_counts_match_the_claim_4_verdict():
    d = f.routing_data(RES, REPO_ROOT)
    served = json.loads((RES / "c21" / "verdicts.json").read_text())["claim4"][
        "served_configuration"]  # fmt: skip
    review = d["review"]["right"] + d["review"]["wrong"]
    wrong = d["review"]["wrong"] + d["accepted"]["wrong"]
    assert review == served["review"] and wrong == served["wrong"]
    assert round(d["review"]["wrong"] / review, 4) == served["precision"]
    assert round(d["review"]["wrong"] / wrong, 4) == served["recall"]


def test_figure_data_comes_from_results():
    base = f.baselines_data(RES)
    assert [round(x[1], 4) for x in base] == [0.3639, 0.4506, 0.7117, 0.8632]
    assert [x[3] for x in base] == [False, False, False, True]
    assert [p["name"] for p in f.resolution_data(RES)] == ["R1", "R2", "R3", "R4", "R5"]
    assert f.data_curve(RES) == [(100, 0.6848), (200, 0.7806), (400, 0.8483), (800, 0.8954)]
    fm = f.formats_data(RES)
    assert (
        fm["fine-tuned"]["json"]["name"] == "f_json_s0"
        and fm["zero-shot"]["toon"]["name"] == "b0_toon"
    )


def test_cases_are_chosen_by_rule():
    sel = f.select_cases(RES, REPO_ROOT)
    assert sel["clean"]["id"] == "cord_test_0075"  # the receipt in the demo video
    t = sel["toon_win"]
    assert t["f1"] == 1.0 and t["vs_f1"] < 1.0 and t["n_toon_exact_wins"] < t["n_json_exact_wins"]
    assert set(sel["flagged_total"]["reasons"]) & set(f.TOTAL_CHECKS)
    rows = f._rows(RES, "f_json_s1_r4")
    assert rows[sel["missed"]["id"]]["f1"] < 1 and rows[sel["flagged_total"]["id"]]["f1"] < 1


def test_compare_lines_marks_what_differs():
    gold = {"menu": [{"nm": "Es Teh", "price": "10,000"}], "total": {"total_price": "10.000"}}
    pred = {"menu": [{"nm": "ES TEH", "price": "10.000"}, {"nm": "Kopi", "price": "5,000"}],
            "total": {"total_price": "12,000"}}  # fmt: skip
    gl, ml = f.compare_lines(pred, gold)
    assert [ok for *_, ok in gl] == [True, True, False]  # total differs
    assert [ok for *_, ok in ml] == [True, True, False, False, False]
    assert f.compare_lines(None, gold)[1] == []


def test_long_columns_keep_every_difference_that_fits():
    lines = [(f"menu[{i}].nm", "x", i != 30) for i in range(40)]
    shown = f._visible(lines, 25)
    assert len(shown) <= 25 and ("menu[30].nm", "x", False) in shown and None in shown
    assert f._visible(lines[:10], 25) == lines[:10]
    many = [(f"menu[{i}].nm", "x", i % 2 == 0) for i in range(60)]  # 30 differences
    shown = f._visible(many, 23)
    assert len(shown) <= 23 and shown[-1][0] == "more"
    listed = [x for x in shown if x and x[0] != "more"]
    assert shown[-1][1] == 60 - len(listed) and shown[-1][2] > 0


def test_captions_quote_the_results():
    caps = f.captions(RES, REPO_ROOT)
    assert set(caps) == set(f.CHARTS)
    assert "41.2 points" in caps["fig1_baselines.png"] and "falsified" in caps["fig3_formats.png"]
    assert "recall 0.44" in caps["fig4_review.png"] and "2.40" in caps["fig5_load.png"]
    md = f.readme(caps)
    assert md.count("![") == len(caps) and "CC BY 4.0" in md


def test_charts_render(tmp_path):
    pytest.importorskip("matplotlib")
    made = f.make_charts(RES, REPO_ROOT, tmp_path)
    assert [p.name for p in made] == list(f.CHARTS)
    for p in made:
        with Image.open(p) as im:
            assert im.format == "PNG" and im.width >= 1000 and im.height >= 400


def test_case_studies_and_script(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    sel = f.select_cases(RES, REPO_ROOT)
    from rvlm.formats.codecs import codec_from_config

    recs = {}
    for i, c in enumerate(sel.values()):  # labels = the model's own output: scores are 1.0
        row = f._rows(RES, c["run"])[c["id"]]
        label = codec_from_config(c["codec"], CFG.formats).decode(row["text"]).receipt
        buf = io.BytesIO()
        Image.new("RGB", (300, 600), (240, 240, 240 - i)).save(buf, "PNG")
        recs[c["id"]] = types.SimpleNamespace(receipt_id=c["id"], image_bytes=buf.getvalue(),
                                              label=label)  # fmt: skip
    made = f.make_cases(RES, REPO_ROOT, tmp_path, recs)
    assert list(made) == list(f.CASES) and all(m["f1_rescored"] == 1.0 for m in made.values())
    assert all((tmp_path / n).exists() for n in f.CASES)
    # the script, with these stand-in labels: case scores differ from the committed ones
    path = REPO_ROOT / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    paths = {"results_dir": str(tmp_path / "res"), "data_dir": str(tmp_path / "data")}
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update=paths)})
    import shutil

    shutil.copytree(RES, tmp_path / "res")
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("rvlm.data.cord.download", lambda *a, **k: {"test": None})
    monkeypatch.setattr("rvlm.data.cord.iter_split", lambda split, path: iter(recs.values()))
    rc = mod.main([])
    readme = (tmp_path / "res" / "figures" / "README.md").read_text()
    assert readme.count("![") == 10 and (tmp_path / "res" / "figures" / "cases.json").exists()
    exact = all(f._rows(RES, c["run"])[c["id"]]["f1"] == 1.0 for c in sel.values())
    assert rc == (0 if exact else 1)  # stand-in labels: the score check notices
    assert mod.main(["--charts-only"]) == 0
