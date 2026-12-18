import pytest

from rvlm.testing.synthetic import make_receipt
from rvlm.validate.arith import (
    Outcome,
    amount,
    check_items,
    check_receipt,
    parse_amount,
    separator_style,
)


@pytest.mark.parametrize(
    "text,value,decimals,negative",
    [
        ("28,000", 28000, False, False),
        ("28.000", 28000, False, False),
        ("Rp 28.000", 28000, False, False),
        ("28,000.00", 28000, True, False),
        ("1.234.500,00", 1234500, True, False),
        ("-5.000", 5000, False, True),
        ("(5,000)", 5000, False, True),
        ("2x", 2, False, False),
        ("abc", None, False, False),
        ("28.00", 2800, False, False),  # ambiguous alone: treated as thousands, not cents
    ],
)
def test_parse_amount(text, value, decimals, negative):
    a = parse_amount(text)
    assert (a.value, a.had_decimals, a.negative) == (value, decimals, negative)


def test_amount_is_signed():
    assert amount("-5.000") == -5000
    assert amount(None) is None
    assert amount("n/a") is None


@pytest.mark.parametrize(
    "text,style",
    [("28,000", "comma"), ("28.000", "dot"), ("1.234,00", "both"), ("28000", "none"),
     ("28 000", "space")],
)  # fmt: skip
def test_separator_style(text, style):
    assert separator_style(text) == style


def outcomes(results):
    return [r.outcome for r in results]


def test_synthetic_receipts_pass_every_applicable_rule():
    for s in range(200):
        lab = make_receipt(s).label
        res = check_items(lab) + check_receipt(lab)
        assert Outcome.FAIL not in outcomes(res), (s, [r for r in res if r.outcome is Outcome.FAIL])


def test_wrong_total_fails():
    lab = {"menu": [{"nm": "A", "price": "10,000"}], "sub_total": {"subtotal_price": "10,000"},
           "total": {"total_price": "12,000"}}  # fmt: skip
    res = {r.rule: r.outcome for r in check_receipt(lab)}
    assert res["subtotal_plus_charges_is_total"] is Outcome.FAIL
    assert res["items_sum_to_subtotal"] is Outcome.PASS
    assert res["cash_minus_total_is_change"] is Outcome.NA


def test_discount_and_service_are_applied():
    lab = {"menu": [{"nm": "A", "price": "100"}],
           "sub_total": {"subtotal_price": "100", "service_price": "5", "tax_price": "10",
                         "discount_price": "-15"},
           "total": {"total_price": "100", "cashprice": "150", "changeprice": "50"}}  # fmt: skip
    res = {r.rule: r for r in check_receipt(lab)}
    assert res["subtotal_plus_charges_is_total"].detail == "variant=strict"
    assert res["cash_minus_total_is_change"].outcome is Outcome.PASS


def test_tax_inclusive_variant_is_reported_separately():
    lab = {"menu": [{"nm": "A", "price": "110"}],
           "sub_total": {"subtotal_price": "110", "tax_price": "10"},
           "total": {"total_price": "110"}}  # fmt: skip
    res = {r.rule: r for r in check_receipt(lab)}
    assert res["subtotal_plus_charges_is_total"].detail == "variant=inclusive"


def test_item_rule_variants():
    plain = {"menu": [{"nm": "A", "cnt": "2", "unitprice": "5", "price": "10"}]}
    subs = {"menu": [{"nm": "A", "cnt": "1", "unitprice": "5", "price": "7",
                      "sub": [{"nm": "B", "price": "2"}]}]}  # fmt: skip
    bad = {"menu": [{"nm": "A", "cnt": "2", "unitprice": "5", "price": "11"}]}
    missing = {"menu": [{"nm": "A", "price": "11"}]}
    assert check_items(plain)[0].detail == "variant=plain"
    assert check_items(subs)[0].detail == "variant=with_subs"
    assert check_items(bad)[0].outcome is Outcome.FAIL
    assert check_items(missing)[0].outcome is Outcome.NA


def test_tolerance_is_relative():
    lab = {"menu": [{"nm": "A", "price": "1000"}], "sub_total": {"subtotal_price": "1005"}}
    assert check_receipt(lab, tolerance=0.0)[0].outcome is Outcome.FAIL
    assert check_receipt(lab, tolerance=0.01)[0].outcome is Outcome.PASS


def test_negative_change_is_compared_by_size():
    lab = {"total": {"total_price": "334,000", "cashprice": "350,000", "changeprice": "-16,000"}}
    res = {r.rule: r.outcome for r in check_receipt(lab)}
    assert res["cash_minus_total_is_change"] is Outcome.PASS
