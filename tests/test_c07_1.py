"""C7.1: decoder policy for empty containers and stray top-level keys; re-scoring."""

import json

import pytest

from rvlm.config import load_config
from rvlm.data.schema import SchemaError, canonicalize
from rvlm.eval.score import aggregate, score_receipt
from rvlm.formats.codecs import JsonCodec, ToonCodec
from rvlm.infer.backends import MockBackend, fit_image
from rvlm.infer.cache import PredictionCache
from rvlm.infer.prompts import load_prompt
from rvlm.infer.report import load_rows, rescore, save_run
from rvlm.infer.runner import run_condition
from rvlm.testing.synthetic import make_receipt

CFG = load_config()
SPEC = CFG.vision.spec()
GOLD = {"menu": [{"nm": "TEA", "cnt": "1", "price": "8,000"}], "total": {"total_price": "8,000"}}


@pytest.mark.parametrize("empty", ["", None])
def test_empty_string_or_null_container_means_absent(empty):
    raw = {"menu": [{"nm": "TEA", "cnt": "1", "price": "8,000", "sub": empty}],
           "void_menu": empty, "sub_total": empty, "total": {"total_price": "8,000"}}  # fmt: skip
    label, repairs = canonicalize(raw)
    assert label == GOLD
    assert sum(r.kind == "empty_container_dropped" for r in repairs) == 3


def test_other_wrong_container_types_still_fail():
    with pytest.raises(SchemaError):
        canonicalize({"menu": [{"nm": "TEA", "sub": "LESS ICE"}]})
    with pytest.raises(SchemaError):
        canonicalize({"menu": [{"nm": "TEA", "sub": ["LESS ICE"]}]})


def test_labels_stay_strict_about_unknown_top_level_keys():
    with pytest.raises(SchemaError):
        canonicalize(GOLD | {"menutype_cnt": "1"})


def test_model_output_keeps_stray_top_level_scalars_as_wrong_fields():
    text = json.dumps(GOLD | {"menutype_cnt": 1, "menuqty_cnt": "0", "store": {"nm": "X"}})
    assert not JsonCodec().decode(text).ok  # a nested unknown group still fails
    text = json.dumps(GOLD | {"menuqty_cnt": "1", "menutype_cnt": 1})
    dec = JsonCodec().decode(text)
    assert dec.ok and dec.receipt["extra"] == {"menuqty_cnt": "1", "menutype_cnt": "1"}
    assert list(dec.receipt) == ["menu", "total", "extra"]
    s = score_receipt(dec.receipt, GOLD)
    # Everything real is scored as before; the two stray keys are two false positives,
    # not a whole receipt of false negatives.
    assert (s.counts.tp, s.counts.fp, s.counts.fn) == (4, 2, 0) and s.parsed
    assert aggregate([s])["by_group"]["extra"]["fp"] == 2


def test_stray_keys_alone_are_still_a_parse_failure():
    for text in ('{"menutype_cnt": 1}', 'note: "nothing here"'):
        codec = JsonCodec() if text.startswith("{") else ToonCodec("comma", "pad")
        dec = codec.decode(text)
        assert not dec.ok and "no receipt fields" in dec.error


def test_the_c7_failure_shapes_now_parse():
    # Shapes copied from C7's raw outputs (cord_validation_0008, _0002).
    sub_empty = ('```json\n{"menu":[{"nm":"TALAM UNGU","cnt":"3","price":"19,500","sub":""}],'
                 '"total":{"total_price":"19,500"}}\n```')  # fmt: skip
    top_cnt = ('{"menu":[{"nm":"S-Ovaltine","price":"20,000"}],"void_menu":[],'
               '"total":{"total_price":"20,000"},"menutype_cnt":1,"menuqty_cnt":1}')  # fmt: skip
    assert JsonCodec().decode(sub_empty).ok
    assert JsonCodec().decode(top_cnt).receipt["extra"] == {"menuqty_cnt": "1",
                                                             "menutype_cnt": "1"}  # fmt: skip


def test_toon_v2_shows_a_header_the_decoder_accepts_and_one_it_rejects():
    text, _ = load_prompt("zeroshot_toon_v2")
    wrong = text.split("Wrong: ", 1)[1].split("\n", 1)[0]
    right_block = text.split("Right: ", 1)[1].split("\n- ", 1)[0]
    right = "\n".join(line.strip() if i == 0 else "  " + line.strip()
                      for i, line in enumerate(right_block.splitlines()))  # fmt: skip
    codec = ToonCodec("comma", "pad")
    assert not codec.decode(wrong).ok
    assert codec.decode(right).receipt == {
        "menu": [{"nm": "ICED LATTE", "cnt": "2", "price": "56,000"}]}  # fmt: skip


def test_rescore_reproduces_a_run_and_picks_up_decoder_changes(tmp_path):
    class Rec:
        def __init__(self, r):
            self.receipt_id, self.label, self._img = r.receipt_id, r.label, r.image

        def image(self):
            return self._img

    recs = [Rec(make_receipt(s)) for s in range(4)]
    codec = JsonCodec()
    answers = {fit_image(r.image(), SPEC).tobytes(): codec.encode(r.label) for r in recs}
    mock = MockBackend(fn=lambda req: answers[req.image.tobytes()])
    rep = run_condition(recs, mock, codec, "P", SPEC, PredictionCache(tmp_path / "c.sqlite"), "m",
                        log=lambda *_: None)  # fmt: skip
    golds = {r.receipt_id: r.label for r in recs}
    save_run(rep, golds, tmp_path, "x", {})
    rows = load_rows(tmp_path / "preds_x.jsonl")
    again = rescore(rows, golds, codec, 0.5)
    assert again.metrics == rep.metrics
    # Replace one output with a C7-style "sub": "" answer: it parses under the new decoder.
    lab = dict(recs[0].label)
    lab["menu"] = [it if "sub" in it else dict(it, sub="") for it in lab["menu"]]
    rows[0]["text"] = json.dumps(lab)
    changed = rescore(rows, golds, codec, 0.5)
    assert '"sub": ""' in rows[0]["text"]
    assert changed.predictions[0].score.exact
