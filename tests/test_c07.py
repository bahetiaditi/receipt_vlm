"""C7: zero-shot prompt files, the placeholder-zero diagnostic and the results writer."""

import json

import pytest

from rvlm.config import load_config
from rvlm.data.schema import validate
from rvlm.eval.score import placeholder_zeros
from rvlm.formats.codecs import JsonCodec, ToonCodec
from rvlm.infer.backends import MockBackend, fit_image
from rvlm.infer.cache import PredictionCache
from rvlm.infer.prompts import load_prompt
from rvlm.infer.report import save_run
from rvlm.infer.runner import run_condition
from rvlm.testing.synthetic import make_receipt
from rvlm.validate.arith import Outcome, check_items, check_receipt

CFG = load_config()
SPEC = CFG.vision.spec()
PROMPTS = ["zeroshot_json_v1", "zeroshot_json_v2", "zeroshot_toon_v1", "zeroshot_toon_v2"]


def _example(name):
    text, _ = load_prompt(name)
    marker = "so those fields are absent):\n"
    body = text.split(marker, 1)[1] if marker in text else text.rsplit("\n", 1)[-1]
    return body.strip()


@pytest.mark.parametrize("name", PROMPTS)
def test_prompt_examples_decode_to_a_valid_consistent_receipt(name):
    body = _example(name)
    codec = ToonCodec("comma", "pad") if "toon" in name else JsonCodec()
    dec = codec.decode(body)
    assert dec.receipt is not None and not dec.recovered, dec.error
    validate(dec.receipt)
    for res in check_items(dec.receipt) + check_receipt(dec.receipt):
        assert res.outcome is not Outcome.FAIL, res


def test_json_and_toon_prompts_show_the_same_example_receipt():
    js = JsonCodec().decode(_example("zeroshot_json_v2")).receipt
    to = ToonCodec("comma", "pad").decode(_example("zeroshot_toon_v1")).receipt
    to2 = ToonCodec("comma", "pad").decode(_example("zeroshot_toon_v2")).receipt
    assert js == to == to2 == JsonCodec().decode(_example("zeroshot_json_v1")).receipt


def test_prompt_versions_are_distinct_and_capped_at_three():
    hashes = {load_prompt(n)[1] for n in PROMPTS}
    assert len(hashes) == len(PROMPTS)
    for fmt in ("json", "toon"):
        assert sum(n.startswith(f"zeroshot_{fmt}_") for n in PROMPTS) <= 3


def test_v2_prompts_forbid_placeholders_and_fences():
    for name in ("zeroshot_json_v2", "zeroshot_toon_v1"):
        text, _ = load_prompt(name)
        assert "Do not write a field as 0" in text and "no code fences" in text


# ---- placeholder zeros ---------------------------------------------------------------


def test_placeholder_zeros_counts_only_fields_the_receipt_lacks():
    gold = {"menu": [{"nm": "FREE ICE TEA", "price": "0"}, {"nm": "A", "price": "5,000"}],
            "total": {"total_price": "5,000"}}  # fmt: skip
    pred = {"menu": [{"nm": "FREE ICE TEA", "price": "0", "discountprice": "0"},
                     {"nm": "A", "price": "5,000", "cnt": "0"}],
            "total": {"total_price": "5,000", "changeprice": "0", "cashprice": "0.00",
                      "emoneyprice": "7"}}  # fmt: skip
    # price "0" is a real value (the gold has a price field); discountprice, cnt,
    # changeprice and cashprice are invented zeros; emoneyprice "7" is wrong but not a zero.
    assert placeholder_zeros(pred, gold) == 4
    assert placeholder_zeros(None, gold) == 0
    assert placeholder_zeros(gold, gold) == 0


# ---- results writer ------------------------------------------------------------------


def test_save_run_writes_metrics_and_replayable_outputs(tmp_path):
    rs = [make_receipt(s) for s in range(4)]

    class Rec:
        def __init__(self, r):
            self.receipt_id, self.label, self._img = r.receipt_id, r.label, r.image

        def image(self):
            return self._img

    recs = [Rec(r) for r in rs]
    codec = JsonCodec()
    padded = []
    for r in rs:
        lab = json.loads(json.dumps(r.label))
        lab.setdefault("total", {})["othersvc_price"] = "0"
        padded.append(lab)
    answers = {
        fit_image(r.image(), SPEC).tobytes(): codec.encode(p)
        for r, p in zip(recs, padded, strict=True)
    }
    mock = MockBackend(fn=lambda req: answers[req.image.tobytes()])
    rep = run_condition(recs, mock, codec, "P", SPEC, PredictionCache(tmp_path / "c.sqlite"), "m",
                        log=lambda *_: None)  # fmt: skip
    golds = {r.receipt_id: r.label for r in recs}
    s = save_run(rep, golds, tmp_path / "out", "b0_x", {"format": "json"})
    assert s["receipts"] == 4 and s["format"] == "json"
    assert s["placeholder_zeros_per_receipt"] == 1.0
    assert s["parse_failure_rate"] == 0.0 and s["recall"] == 1.0 and s["precision"] < 1.0
    rows = [json.loads(line) for line in open(tmp_path / "out" / "preds_b0_x.jsonl")]
    assert [r["id"] for r in rows] == [r.receipt_id for r in recs]
    # Every raw output is kept and re-decodes to what was scored.
    for row, p in zip(rows, rep.predictions, strict=True):
        assert codec.decode(row["text"]).receipt == p.decoded
    full = json.loads((tmp_path / "out" / "b0_x.json").read_text())
    assert full["metrics"]["micro"]["f1"] == s["f1"]
