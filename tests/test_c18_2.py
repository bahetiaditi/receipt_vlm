"""C18.2: SROIE discovery, labels, codec, scoring, splits and the experiment hook."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from rvlm.config import load_config
from rvlm.data import sroie
from rvlm.eval.normalise import norm_decimal, normalise
from rvlm.eval.score import aggregate, score_receipt
from rvlm.formats.codecs import SroieJsonCodec

CFG = load_config()


def ents(i):
    return {"company": f"KEDAI {i} SDN BHD", "date": "25/12/2018",
            "address": f"NO {i}, JALAN SAGU 18, 81100 JOHOR", "total": f"{i}.50"}  # fmt: skip


def make_dataset(base, n_train=12, n_test=5):
    """The layout we expect from the Kaggle mirror, at Kaggle's datasets/<owner>/<slug>
    mount point: SROIE2019/{train,test}/{img,box,entities}, plus noise."""
    root = base / "datasets" / "urbikn" / "sroie-datasetv2" / "SROIE2019"
    for split, n in (("train", n_train), ("test", n_test)):
        for d in ("img", "box", "entities"):
            (root / split / d).mkdir(parents=True)
        for i in range(n):
            stem = f"X{split[:2].upper()}{i:04d}"
            Image.new("RGB", (60 + i, 120), "white").save(root / split / "img" / f"{stem}.jpg")
            (root / split / "box" / f"{stem}.txt").write_text(
                "72,25,326,25,326,64,72,64,TAN WOON YANN\n"
            )
            (root / split / "entities" / f"{stem}.txt").write_text(json.dumps(ents(i), indent=4))
    # an image without a key file, and a key file in non-strict JSON
    Image.new("RGB", (10, 10)).save(root / "train" / "img" / "XORPHAN.jpg")
    (root / "train" / "entities" / "XTR0001.txt").write_text(
        '{\n "company": "KEDAI 1 SDN BHD",\n "date": "25/12/2018",\n'
        ' "address": "NO 1,  JALAN SAGU 18,\n 81100 JOHOR",\n "total": "1.50",\n}'
    )
    (base / "other-dataset").mkdir()
    Image.new("RGB", (10, 10)).save(base / "other-dataset" / "train.jpg")
    return root


def test_parse_entities_strict_lenient_and_box_files():
    assert sroie.parse_entities(json.dumps(ents(3))) == ents(3)
    lenient = sroie.parse_entities('{"company": "A  B", "total": "9.00",}')
    assert lenient == {"company": "A B", "total": "9.00"}
    assert sroie.parse_entities("72,25,326,25,326,64,72,64,TOTAL 9.00") is None
    assert sroie.parse_entities('{"company": "", "date": null}') == {}


def test_discovery_pairs_images_with_key_files_and_reports_the_rest(tmp_path):
    make_dataset(tmp_path)
    roots = sroie.find_roots(tmp_path, CFG.data.sroie.input_glob)
    assert [r.name for r in roots] == ["sroie-datasetv2"]
    d = sroie.discover(roots)
    assert len(d.records["train"]) == 12 and len(d.records["test"]) == 5
    assert d.images_without_label == ["train/XORPHAN"]
    r = {x.receipt_id: x for x in d.records["train"]}["sroie_train_XTR0001"]
    assert r.label == {"sroie": {"company": "KEDAI 1 SDN BHD", "date": "25/12/2018",
                                 "address": "NO 1, JALAN SAGU 18, 81100 JOHOR",
                                 "total": "1.50"}}  # fmt: skip
    assert r.image().size == (61, 120) and len(r.fingerprint()) == 16
    s = d.summary()
    assert s["counts"] == {"train": 12, "test": 5}
    assert s["field_coverage"]["test"]["total"] == 5


def test_validation_carve_is_fixed_and_disjoint(tmp_path):
    make_dataset(tmp_path, n_train=40)
    roots = sroie.find_roots(tmp_path, "*sroie*")
    a, _ = sroie.load(roots, 0.1, 0)
    b, _ = sroie.load(roots, 0.1, 0)
    assert [r.receipt_id for r in a["validation"]] == [r.receipt_id for r in b["validation"]]
    assert len(a["validation"]) == 4 and len(a["train"]) == 36
    assert all(r.receipt_id.startswith("sroie_validation_") for r in a["validation"])
    stems = {r.receipt_id.rsplit("_", 1)[1] for r in a["validation"]}
    assert not stems & {r.receipt_id.rsplit("_", 1)[1] for r in a["train"]}
    f = sroie.splits_file(a, "urbikn/sroie-datasetv2", 0.1, 0)
    assert f["counts"] == {"train": 36, "validation": 4, "test": 5}


def test_codec_round_trip_and_tolerant_decoding():
    c = SroieJsonCodec()
    label = sroie.to_label(ents(7))
    text = c.encode(label)
    assert text.startswith('{"company":"KEDAI 7') and c.decode(text).receipt == label
    d = c.decode('```json\n{"company": "X", "total": 9.5, "items": [1], "tel": "0"}\n```')
    assert d.receipt == {"sroie": {"company": "X", "total": "9.5"}}
    assert c.decode('{"sroie": {"date": "01/01/2019"}}').receipt == {
        "sroie": {"date": "01/01/2019"}
    }
    assert c.decode('{"menu": []}').receipt is None
    assert c.decode("not json").error.startswith("JSONDecodeError")


def test_scoring_normalises_totals_and_text():
    assert norm_decimal("RM 1,234.50") == norm_decimal("1234.5") == "123450"
    assert normalise("sroie.total", "9.00") == normalise("sroie.total", "9") == "amt:900"
    assert normalise("sroie.company", "Tan  Woon Yann") == normalise(
        "sroie.company", "TAN WOON YANN"
    )
    gold = sroie.to_label(ents(9))
    pred = {"sroie": {**gold["sroie"], "total": "RM9.5", "address": "elsewhere"}}
    s = score_receipt(pred, gold)
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (3, 1, 1) and not s.exact
    assert aggregate([s, score_receipt(None, gold)])["by_group"]["sroie"]["tp"] == 3


def test_prompts_and_experiment_hook():
    from rvlm.infer.prompts import load_prompt
    from rvlm.train.experiment import Plan, codec_and_prompt

    zs, _ = load_prompt(CFG.data.sroie.prompt_zeroshot)
    assert all(f'"{k}"' in zs for k in sroie.FIELDS) and "Output only the JSON" in zs
    tr, _ = load_prompt(CFG.data.sroie.prompt_train)
    assert tr == "Extract the company, date, address and total of this receipt as JSON."
    codec, name = codec_and_prompt(CFG, Plan("json", 1, "f_sroie_json_s1", dataset="sroie"))
    assert codec.name == "json_sroie" and name == "train_sroie_json_v1"
    assert codec_and_prompt(CFG, Plan("json", 1, "x"))[1] == "train_json_v1"
    with pytest.raises(ValueError):
        codec_and_prompt(CFG, Plan("toon", 1, "x", dataset="sroie"))


def test_smoke_c18_2_dry_run(tmp_path, monkeypatch, capsys):
    """The script end to end on a fake dataset, with vLLM, the tokenizer and training
    replaced, so the data, token, scoring and archive wiring is checked."""
    import runpy

    from rvlm.deploy import release
    from rvlm.formats import tokens
    from rvlm.infer.report import report_from_texts
    from rvlm.train import experiment

    make_dataset(tmp_path / "input", n_train=670, n_test=347)
    res = tmp_path / "results"
    cfg = CFG.model_copy(update={
        "paths": CFG.paths.model_copy(update={"results_dir": str(res),
                                              "data_dir": str(tmp_path / "data")}),
        "data": CFG.data.model_copy(update={"sroie": CFG.data.sroie.model_copy(
            update={"splits_file": str(tmp_path / "splits" / "sroie.json")})}),
    })  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setenv("KAGGLE_INPUT", str(tmp_path / "input"))

    class Tok:
        def encode(self, text, add_special_tokens=False):
            class E:
                ids = text.split()

            return E()

    monkeypatch.setattr(tokens, "load_tokenizer", lambda *a, **k: Tok())
    codec = SroieJsonCodec()

    def fake_serve(cfg_, model, runs, records, prompt, gpu, log_path, version, **k):
        golds = {r.receipt_id: r.label for r in records}
        texts = [json.dumps({"company": r.label["sroie"]["company"]}) for r in records]
        return {n: report_from_texts(list(golds), texts, golds, codec, 0.5) for n in runs}

    monkeypatch.setattr(release, "serve_and_score", fake_serve)

    def fake_run(cfg_, plan, train, val, out_dir, adapter_root, log=print):
        from rvlm.infer.report import save_run

        assert plan.dataset == "sroie" and len(train) == 603 and len(val) == 67
        golds = {r.receipt_id: r.label for r in val}
        rep = report_from_texts(
            list(golds), [codec.encode(r.label) for r in val], golds, codec, 0.5
        )
        save_run(rep, golds, out_dir, plan.tag, {"dataset": "sroie"})
        return {"train_log": {"n_train": len(train), "train_s": 60.0, "peak_gib": 9.0,
                              "adapter_sha": "0" * 16}}  # fmt: skip

    monkeypatch.setattr(experiment, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["smoke_c18_2.py"])
    code = None
    try:
        runpy.run_path(str(CFG.resolve("scripts/smoke_c18_2.py")), run_name="__main__")
    except SystemExit as e:
        code = e.code
    out = capsys.readouterr().out
    assert code == 0, out
    assert "train: 603 receipts" in out and "test: 347 receipts" in out
    assert "F-SROIE-TOON" in out and "C18.2 SMOKE PASSED" in out
    s = json.loads((res / "c18_2" / "summary.json").read_text())
    assert s["f_sroie"]["f1"] == 1.0 and s["b0"]["f1"] < 1.0
    assert s["f_sroie_minus_b0"]["diff"] > 0
    frozen = json.loads((tmp_path / "splits" / "sroie.json").read_text())
    assert frozen["counts"] == {"train": 603, "validation": 67, "test": 347}
