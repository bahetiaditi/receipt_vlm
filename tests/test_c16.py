"""C16: the receipt JSON Schema accepts every canonical label shape and nothing else."""

import json

from PIL import Image

from rvlm.config import load_config
from rvlm.formats.codecs import JsonCodec
from rvlm.formats.json_schema import conforms, receipt_json_schema, response_format
from rvlm.infer.backends import GenRequest, OpenAIServerBackend
from rvlm.infer.prompts import load_prompt
from rvlm.testing.synthetic import make_receipt

CFG = load_config()
SCHEMA = receipt_json_schema()


def test_synthetic_labels_and_the_prompt_example_conform():
    for seed in range(200):
        label = make_receipt(seed).label
        assert conforms(label, SCHEMA) == [], seed
    text, _ = load_prompt("zeroshot_json_v2")
    example = JsonCodec().decode(text.split("so those fields are absent):\n", 1)[1]).receipt
    assert conforms(example, SCHEMA) == []


def test_the_schema_rejects_what_the_decoder_would_have_to_repair():
    ok = {"menu": [{"nm": "TEA", "price": "8,000"}], "total": {"total_price": "8,000"}}
    bad = {
        "number value": {"total": {"total_price": 8000}},
        "empty string": {"total": {"total_price": ""}},
        "unknown key": {"total": {"total_price": "1"}, "menutype_cnt": "1"},
        "unknown item key": {"menu": [{"nm": "TEA", "qty": "1"}]},
        "empty list": {"menu": []},
        "empty group": {"total": {}},
        "sub as string": {"menu": [{"nm": "TEA", "sub": ""}]},
        "empty receipt": {},
    }  # fmt: skip
    assert conforms(ok, SCHEMA) == []
    for name, obj in bad.items():
        assert conforms(obj, SCHEMA), name


def test_properties_follow_the_canonical_order():
    item = SCHEMA["properties"]["menu"]["items"]["properties"]
    assert list(item)[:3] == ["nm", "num", "unitprice"] and list(item)[-1] == "sub"
    assert list(SCHEMA["properties"]) == ["menu", "void_menu", "sub_total", "total"]


def test_constrained_requests_carry_the_schema():
    extra = {"response_format": response_format()}
    be = OpenAIServerBackend("http://127.0.0.1:1", "m", extra_body=extra)
    body = be.payload(GenRequest("k", Image.new("RGB", (32, 32)), "p", 10))
    rf = body["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == SCHEMA
    json.dumps(body)  # serialisable


def test_serving_resolution_is_the_c15_level():
    v = CFG.vision
    assert v.serving_max_pixels == v.sweep_levels[3] == 441344
    assert v.serving_max_pixels < v.max_pixels
