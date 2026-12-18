import json

import pytest

from rvlm.data.schema import canonicalize
from rvlm.formats.codecs import (
    DELIMITERS,
    JsonCodec,
    ToonCodec,
    codec_from_config,
    strip_fences,
)
from rvlm.testing.synthetic import make_receipt

ALL_CODECS = [JsonCodec()] + [ToonCodec(d, n) for d in DELIMITERS for n in ("list", "pad")]

AWKWARD = {
    "menu": [
        {"nm": "Kopi | Susu", "cnt": "1", "price": "18,000"},  # pipe inside a value
        {"nm": "- Gyro Platter", "cnt": "2 x", "unitprice": "40,000.", "price": "80,000."},
        {"nm": 'Say "hi": tea', "price": "0"},  # quotes and a colon
        {"nm": "Latte", "price": "30,000", "sub": [{"nm": "Oat", "price": "5,000"}]},
    ],
    "sub_total": {"subtotal_price": "128,000", "etc": "-45"},
    "total": {"total_price": "1.00", "menuqty_cnt": "05", "cashprice": "true"},
}


@pytest.mark.parametrize("codec", ALL_CODECS, ids=lambda c: c.name)
def test_round_trip_synthetic(codec):
    for s in range(150):
        lab = make_receipt(s).label
        out = codec.decode(codec.encode(lab))
        assert out.ok and out.receipt == lab and not out.recovered, (codec.name, s)


@pytest.mark.parametrize("codec", ALL_CODECS, ids=lambda c: c.name)
def test_round_trip_awkward_strings(codec):
    lab, _ = canonicalize(AWKWARD)
    out = codec.decode(codec.encode(lab))
    assert out.receipt == lab
    # Strings that look like numbers or booleans stay strings, character for character.
    assert out.receipt["total"]["total_price"] == "1.00"
    assert out.receipt["total"]["menuqty_cnt"] == "05"
    assert out.receipt["total"]["cashprice"] == "true"


def test_uniform_items_use_the_table_and_pad_extends_it():
    uniform = {"menu": [{"nm": "A", "price": "1,000"}, {"nm": "B", "price": "2,000"}]}
    ragged = {"menu": [{"nm": "A", "cnt": "1", "price": "1,000"}, {"nm": "B", "price": "2,000"}]}
    assert "]{nm|price}:" in ToonCodec("pipe", "list").encode(uniform)
    assert "{" not in ToonCodec("pipe", "list").encode(ragged)  # list form
    padded = ToonCodec("pipe", "pad").encode(ragged)
    assert "]{nm|cnt|price}:" in padded and '""' in padded
    assert ToonCodec("pipe", "pad").decode(padded).receipt == ragged


def test_pad_leaves_receipts_with_sub_items_alone():
    lab = {"menu": [{"nm": "A", "price": "1", "sub": [{"nm": "x", "price": "0"}]},
                    {"nm": "B", "cnt": "2", "price": "2"}]}  # fmt: skip
    assert ToonCodec("pipe", "pad").encode(lab) == ToonCodec("pipe", "list").encode(lab)


def test_comma_delimiter_quotes_prices_and_pipe_does_not():
    lab = {"total": {"total_price": "1,591,600"}}
    assert '"1,591,600"' in ToonCodec("comma", "list").encode(lab)
    assert '"' not in ToonCodec("pipe", "list").encode(lab)


def test_json_is_minified_and_keeps_canonical_order():
    lab = make_receipt(3).label
    text = JsonCodec().encode(lab)
    assert " " not in text.replace("x ", "").split('"nm"')[0]  # no padding whitespace
    assert list(json.loads(text)) == list(lab)


@pytest.mark.parametrize(
    "text",
    ['```json\n{"total":{"total_price":"5"}}\n```', '```\n{"total":{"total_price":"5"}}```',
     '  {"total":{"total_price":"5"}}  '],
)  # fmt: skip
def test_fences_and_whitespace_are_stripped(text):
    assert JsonCodec().decode(text).receipt == {"total": {"total_price": "5"}}


def test_model_style_json_is_coerced_to_canonical():
    # Numbers instead of strings, a single item as a dict, null fields.
    text = '{"menu":{"nm":"Tea","cnt":2,"price":8000.50,"num":null},"total":{"total_price":8000}}'
    out = JsonCodec().decode(text)
    assert out.receipt == {"menu": [{"nm": "Tea", "cnt": "2", "price": "8000.50"}],
                           "total": {"total_price": "8000"}}  # fmt: skip


def test_toon_numbers_come_back_as_written():
    text = "menu[1|]{nm|cnt|price}:\n  Tea|2.50|8000"
    out = ToonCodec("pipe", "list").decode(text)
    assert out.receipt == {"menu": [{"nm": "Tea", "cnt": "2.50", "price": "8000"}]}


def test_toon_wrong_row_count_is_recovered_and_flagged():
    text = "menu[3|]{nm|price}:\n  Tea|8,000\n  Kopi|9,000"
    out = ToonCodec("pipe", "list").decode(text)
    assert out.ok and out.recovered and len(out.receipt["menu"]) == 2


@pytest.mark.parametrize("codec", [JsonCodec(), ToonCodec("pipe", "list")], ids=lambda c: c.name)
@pytest.mark.parametrize(
    "text", ["", "not a receipt at all {", "[1, 2, 3]", '{"store": {"nm": "X"}}']
)
def test_garbage_is_a_parse_failure_not_an_exception(codec, text):
    out = codec.decode(text)
    assert not out.ok and out.error


def test_empty_and_null_leaves_are_dropped_by_canonicalize():
    lab, repairs = canonicalize({"menu": [{"nm": "Tea", "cnt": "", "price": None}, {"nm": " "}],
                                 "total": {"total_price": "5", "etc": ""}})  # fmt: skip
    assert lab == {"menu": [{"nm": "Tea"}], "total": {"total_price": "5"}}
    kinds = {r.kind for r in repairs}
    assert {"empty_leaf_dropped", "null_leaf_dropped", "empty_item_dropped"} <= kinds


def test_strip_fences_leaves_plain_text():
    assert strip_fences("abc") == "abc"


def test_codec_from_config_requires_pinned_toon_settings():
    from types import SimpleNamespace

    assert codec_from_config("json", None).name == "json"
    with pytest.raises(ValueError, match="C5"):
        codec_from_config("toon", SimpleNamespace(toon_delimiter=None, toon_nonuniform=None))
    c = codec_from_config("toon", SimpleNamespace(toon_delimiter="tab", toon_nonuniform="pad"))
    assert c.name == "toon-tab-pad"


def test_token_counter_uses_the_given_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers

    from rvlm.formats.tokens import count_tokens

    tok = Tokenizer(models.WordLevel({"a": 0, "b": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    assert count_tokens(tok, "a b a zz") == 4
