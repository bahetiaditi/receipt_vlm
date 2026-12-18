import json

import pytest

from rvlm.testing.synthetic import (
    IMAGE_WIDTH,
    format_amount,
    make_receipt,
    parse_amount,
    write_fixture_set,
)

SEEDS = range(300)


def test_same_seed_same_receipt():
    a, b = make_receipt(7), make_receipt(7)
    assert a.label == b.label
    assert a.lines == b.lines
    assert a.image.tobytes() == b.image.tobytes()


def test_different_seeds_differ():
    labels = {json.dumps(make_receipt(s).label, sort_keys=True) for s in range(50)}
    assert len(labels) == 50


@pytest.mark.parametrize("seed", SEEDS)
def test_arithmetic_is_consistent(seed):
    lab = make_receipt(seed).label
    items_sum = 0
    for item in lab["menu"]:
        price = parse_amount(item["price"])
        subs = sum(parse_amount(s["price"]) for s in item.get("sub", []))
        if "unitprice" in item:
            assert int(item["cnt"]) * parse_amount(item["unitprice"]) + subs == price
        items_sum += price
    subtotal = parse_amount(lab["sub_total"]["subtotal_price"])
    assert items_sum == subtotal
    tax = parse_amount(lab["sub_total"].get("tax_price", "0"))
    total = parse_amount(lab["total"]["total_price"])
    assert subtotal + tax == total
    if "cashprice" in lab["total"]:
        cash = parse_amount(lab["total"]["cashprice"])
        assert cash > total
        assert cash - total == parse_amount(lab["total"]["changeprice"])
    else:
        assert parse_amount(lab["total"]["creditcardprice"]) == total


def test_variation_needed_by_later_commits_is_present():
    labels = [make_receipt(s).label for s in SEEDS]
    items = [i for lab in labels for i in lab["menu"]]
    prices = [i["price"] for i in items]
    assert any("unitprice" not in i for i in items), "non-uniform rows (C5)"
    assert any("unitprice" in i for i in items)
    assert any("sub" in i for i in items), "nested sub-items (C5)"
    assert any("cashprice" in lab["total"] for lab in labels)
    assert any("creditcardprice" in lab["total"] for lab in labels)
    assert any("tax_price" not in lab["sub_total"] for lab in labels)
    assert any("," in p for p in prices) and any("." in p for p in prices), "separators (C4)"


def test_every_label_value_appears_on_the_image_text():
    for s in range(30):
        r = make_receipt(s)
        text = "\n".join(r.lines)
        for item in r.label["menu"]:
            assert item["nm"] in text
            assert item["price"] in text
        assert r.label["total"]["total_price"] in text


def test_image_size_tracks_content():
    r = make_receipt(3)
    assert r.image.mode == "RGB"
    assert r.image.width == IMAGE_WIDTH
    longer = max((make_receipt(s) for s in range(30)), key=lambda x: len(x.lines))
    shorter = min((make_receipt(s) for s in range(30)), key=lambda x: len(x.lines))
    assert longer.image.height > shorter.image.height


def test_write_fixture_set_round_trips(tmp_path):
    labels_path = write_fixture_set(tmp_path, n=5, seed=10)
    rows = [json.loads(line) for line in labels_path.read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"syn_{s:05d}" for s in range(10, 15)]
    assert len(list((tmp_path / "images").glob("*.png"))) == 5
    assert rows[2]["label"] == make_receipt(12).label


@pytest.mark.parametrize("sep", [",", "."])
def test_amount_format_round_trip(sep):
    for v in [0, 500, 56_000, 1_234_500]:
        assert parse_amount(format_amount(v, sep)) == v
    assert format_amount(56_000, sep) == f"56{sep}000"


def test_bad_separator_rejected():
    with pytest.raises(ValueError):
        format_amount(1000, " ")
