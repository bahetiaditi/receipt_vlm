"""C8: OCR layout, the PaddleOCR script (with a stub Paddle), text-only requests."""

import json
import subprocess
import sys
import textwrap

import pytest
from PIL import Image

from rvlm.config import load_config
from rvlm.formats.codecs import JsonCodec
from rvlm.infer.backends import GenRequest, MockBackend, OpenAIServerBackend
from rvlm.infer.cache import PredictionCache
from rvlm.infer.prompts import load_prompt
from rvlm.infer.runner import TEXT_SLOT, run_condition
from rvlm.ocr.layout import OcrPage, gold_value_coverage, ocr_text, read_pages, to_lines
from rvlm.testing.synthetic import make_receipt

CFG = load_config()
SPEC = CFG.vision.spec()


def page(*rows):
    """rows of (x1, y1, x2, y2, text); scores all 0.9."""
    return OcrPage("r", [r[4] for r in rows], [list(r[:4]) for r in rows], [0.9] * len(rows))


# ---- reading order -------------------------------------------------------------------


def test_boxes_on_one_row_are_joined_left_to_right_and_rows_go_top_down():
    p = page((300, 52, 380, 70, "56,000"), (10, 50, 120, 72, "ICED LATTE"),
             (10, 10, 200, 30, "KOPI KITA"), (200, 51, 220, 69, "2"),
             (10, 90, 100, 110, "TOTAL"), (300, 91, 380, 109, "56,000"))  # fmt: skip
    assert to_lines(p) == ["KOPI KITA", "ICED LATTE  2  56,000", "TOTAL  56,000"]


def test_slightly_tilted_rows_stay_separate_when_they_barely_touch():
    p = page((10, 50, 120, 70, "A"), (300, 66, 380, 86, "B"))  # 4 px of 20 overlap
    assert to_lines(p) == ["A", "B"]


def test_low_scores_and_blank_texts_are_dropped_only_when_asked():
    p = OcrPage("r", ["KEEP", " ", "NOISE"], [[0, 0, 9, 9], [0, 20, 9, 29], [0, 40, 9, 49]],
                [0.9, 0.9, 0.2])  # fmt: skip
    assert to_lines(p) == ["KEEP", "NOISE"]
    assert ocr_text(p, min_score=0.5) == "KEEP"


def test_gold_coverage_counts_verbatim_values():
    gold = {"menu": [{"nm": "Iced  Latte", "price": "56,000"}], "total": {"total_price": "60,000"}}
    assert gold_value_coverage(gold, "ICED LATTE  2  56,000\nTOTAL 60.000") == (2, 3)


# ---- the PaddleOCR script, with stub paddle/paddleocr modules ----------------------------

STUB_PADDLEOCR = textwrap.dedent("""
    import numpy as np
    __version__ = "0.0-stub"
    class PaddleOCR:
        def __init__(self, **kw):
            assert kw["enable_mkldnn"] is False  # paddle 3.3.x oneDNN bug: off by default
            self.kw = kw
        def predict(self, path):
            if "bad" in path:
                raise RuntimeError("cannot read")
            return [{"rec_texts": ["TOTAL", "56,000"], "rec_scores": np.array([0.99, 0.95]),
                     "rec_boxes": np.array([[10, 90, 100, 110], [300, 91, 380, 109]])}]
""")


def test_ocr_script_writes_resumable_jsonl_and_meta(tmp_path):
    stubs = tmp_path / "stubs"
    (stubs / "paddleocr").mkdir(parents=True)
    (stubs / "paddleocr" / "__init__.py").write_text(STUB_PADDLEOCR)
    (stubs / "paddle.py").write_text('__version__ = "0.0-stub"\n')
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for name in ("cord_validation_0000.jpg", "cord_validation_0001.png", "bad_0002.png"):
        Image.new("RGB", (40, 30), "white").save(imgs / name)
    (imgs / "notes.txt").write_text("not an image")
    out = tmp_path / "ocr" / "val.jsonl"
    cmd = [sys.executable, "scripts/ocr_paddle.py", str(imgs), str(out), "--det", "D", "--rec", "R"]
    env = {"PYTHONPATH": str(stubs), "PATH": "/usr/bin:/bin"}
    run = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=CFG.resolve("."))
    assert run.returncode == 0, run.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["bad_0002", "cord_validation_0000", "cord_validation_0001"]
    assert "RuntimeError" in rows[0]["error"]
    assert rows[1]["texts"] == ["TOTAL", "56,000"] and rows[1]["width"] == 40
    assert rows[1]["boxes"][1] == [300.0, 91.0, 380.0, 109.0]
    meta = json.loads(out.with_suffix(".meta.json").read_text())
    assert meta["errors"] == 1 and meta["det_model"] == "D" and meta["paddleocr"] == "0.0-stub"
    assert meta["enable_mkldnn"] is False and meta["peak_rss_mb"] > 0
    assert "FIRST OCR ERROR on bad_0002.png" in run.stdout and "cannot read" in run.stderr
    pages = read_pages(out)
    assert ocr_text(pages["cord_validation_0000"]) == "TOTAL  56,000"
    # Second run: nothing left to do, file unchanged.
    again = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=CFG.resolve("."))
    assert again.returncode == 0 and "OCR 0 of 3" in again.stdout
    assert len(out.read_text().splitlines()) == 3


# ---- text-only requests --------------------------------------------------------------


def test_text_only_payload_has_no_image():
    be = OpenAIServerBackend("http://127.0.0.1:1", "m")
    sent = be.payload(GenRequest("k", None, "hello", 10))
    assert sent["messages"][0]["content"] == [{"type": "text", "text": "hello"}]
    with_img = be.payload(GenRequest("k", Image.new("RGB", (32, 32)), "hello", 10))
    assert with_img["messages"][0]["content"][0]["type"] == "image_url"


def test_ocr_prompt_matches_the_frozen_json_prompt_except_its_opening():
    ocr, _ = load_prompt("ocr_json_v1")
    frozen, _ = load_prompt("zeroshot_json_v2")
    assert ocr.count(TEXT_SLOT) == 1
    assert ocr.split("Output only the JSON", 1)[1] == frozen.split("Output only the JSON", 1)[1]


def test_text_condition_sends_each_receipts_text_and_caches_on_it(tmp_path):
    class Rec:
        def __init__(self, r):
            self.receipt_id, self.label = r.receipt_id, r.label

        def image(self):  # B2 must never look at the image
            raise AssertionError("image used in a text-only run")

    recs = [Rec(make_receipt(s)) for s in range(3)]
    codec = JsonCodec()
    by_text = {f"text of {r.receipt_id}": codec.encode(r.label) for r in recs}
    seen = []

    def answer(req):
        assert req.image is None
        seen.append(req.prompt)
        return by_text[req.prompt.split("<<", 1)[1].split(">>", 1)[0]]

    texts = {r.receipt_id: f"text of {r.receipt_id}" for r in recs}
    cache = PredictionCache(tmp_path / "c.sqlite")
    rep = run_condition(recs, MockBackend(fn=answer), codec, "P <<{ocr_text}>>", SPEC, cache, "m",
                        log=lambda *_: None, texts=texts)  # fmt: skip
    assert rep.metrics["micro"]["f1"] == 1.0 and len(seen) == 3
    again = run_condition(recs, MockBackend(fn=answer), codec, "P <<{ocr_text}>>", SPEC, cache,
                          "m", log=lambda *_: None, texts=texts)  # fmt: skip
    assert again.generated == 0
    # Different OCR text for one receipt = a new request for that receipt only.
    texts[recs[0].receipt_id] = "re-run OCR text"
    by_text["re-run OCR text"] = codec.encode(recs[0].label)
    third = run_condition(recs, MockBackend(fn=answer), codec, "P <<{ocr_text}>>", SPEC, cache,
                          "m", log=lambda *_: None, texts=texts)  # fmt: skip
    assert third.generated == 1
    with pytest.raises(ValueError, match="ocr_text"):
        run_condition(recs, MockBackend(fn=answer), codec, "P", SPEC, cache, "m", texts=texts)


def test_ocr_config_is_pinned():
    o = CFG.ocr
    assert o.paddleocr_version == "3.8.0" and o.paddle_version == "3.3.1"
    assert o.det_model.endswith("_det") and o.rec_model.endswith("_rec")
    # The OCR prompt plus a long receipt's text must leave room for the answer.
    assert 1500 + 1200 + CFG.inference.max_new_tokens <= CFG.inference.max_model_len


# ---- paired bootstrap ------------------------------------------------------------------


def test_paired_bootstrap_interval_contains_the_difference_and_detects_a_clear_gap():
    from rvlm.eval.stats import micro_f1, paired_bootstrap

    a = [{"id": str(i), "tp": 5, "fp": 5, "fn": 5} for i in range(50)]
    b = [{"id": str(i), "tp": 9, "fp": 1, "fn": 1} for i in range(50)]
    r = paired_bootstrap(a, b, n=200)
    assert r["diff"] == round(micro_f1(b) - micro_f1(a), 4) == 0.4
    assert r["lo"] > 0 and r["p_b_better"] == 1.0
    same = paired_bootstrap(a, a, n=200)
    assert same["diff"] == same["lo"] == same["hi"] == 0.0
    with pytest.raises(ValueError):
        paired_bootstrap(a, b[:-1])


def test_ocr_script_stops_early_when_every_image_fails(tmp_path):
    stubs = tmp_path / "stubs"
    (stubs / "paddleocr").mkdir(parents=True)
    (stubs / "paddleocr" / "__init__.py").write_text(
        '__version__ = "x"\nclass PaddleOCR:\n    def __init__(self, **kw): pass\n'
        '    def predict(self, p): raise NotImplementedError("onednn")\n'
    )
    (stubs / "paddle.py").write_text('__version__ = "x"\n')
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    for i in range(10):
        Image.new("RGB", (8, 8)).save(imgs / f"r{i}.png")
    out = tmp_path / "o.jsonl"
    run = subprocess.run(
        [sys.executable, "scripts/ocr_paddle.py", str(imgs), str(out), "--det", "D", "--rec", "R"],
        env={"PYTHONPATH": str(stubs), "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, cwd=CFG.resolve("."),
    )  # fmt: skip
    assert run.returncode == 1
    assert "OCR STOPPED: the first 3 images all failed" in run.stdout
    assert len(out.read_text().splitlines()) == 3
