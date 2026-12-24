"""C17: validation layer (rvlm.validate.layer) and the items->subtotal variants."""

from __future__ import annotations

import json

from rvlm.formats.codecs import JsonCodec
from rvlm.validate.arith import Outcome, check_receipt
from rvlm.validate.layer import CHECKS, Settings, choose_settings, route, run_checks

GOOD = {
    "menu": [
        {"nm": "TEA", "cnt": "2", "unitprice": "5,000", "price": "10,000"},
        {"nm": "CAKE", "cnt": "1", "price": "20,000"},
    ],
    "sub_total": {"subtotal_price": "30,000", "tax_price": "3,000"},
    "total": {"total_price": "33,000", "cashprice": "50,000", "changeprice": "17,000"},
}


def outcomes(receipt, tol=None):
    return {r.check: r.outcome for r in run_checks(receipt, tol)}


def test_clean_receipt_passes_every_check():
    o = outcomes(GOOD)
    assert list(o) == list(CHECKS)
    assert all(v is Outcome.PASS for v in o.values()), o


def test_unparsed_output_fails_parse_and_nothing_else():
    o = outcomes(None)
    assert o["parse"] is Outcome.FAIL
    assert all(v is Outcome.NA for k, v in o.items() if k != "parse")


def test_invented_key_fails_schema():
    # Seen in C16 free decoding: invented total fields.
    text = json.dumps({**GOOD, "total": {**GOOD["total"], "rounding_price": "0"}})
    receipt = JsonCodec().decode(text).receipt
    res = {r.check: r for r in run_checks(receipt)}
    assert res["schema"].outcome is Outcome.FAIL
    assert "rounding_price" in res["schema"].detail


def test_stray_top_level_scalar_fails_schema():
    receipt = JsonCodec().decode(json.dumps({**GOOD, "menutype_cnt": "2"})).receipt
    assert "extra" in receipt
    assert outcomes(receipt)["schema"] is Outcome.FAIL


def test_arithmetic_failures_are_caught():
    bad = json.loads(json.dumps(GOOD))
    bad["menu"][0]["price"] = "11,000"
    bad["total"]["changeprice"] = "7,000"
    o = outcomes(bad)
    assert o["item_cnt_x_unit"] is Outcome.FAIL
    assert o["items_sum_to_subtotal"] is Outcome.FAIL
    assert o["cash_minus_total_is_change"] is Outcome.FAIL
    assert o["subtotal_plus_charges_is_total"] is Outcome.PASS


def test_tolerance_is_relative():
    off = json.loads(json.dumps(GOOD))
    off["total"]["total_price"] = "33,010"  # 0.03% off
    off["total"]["changeprice"] = "16,990"
    assert outcomes(off)["subtotal_plus_charges_is_total"] is Outcome.FAIL
    assert outcomes(off, {"subtotal_plus_charges_is_total": 0.001})[
        "subtotal_plus_charges_is_total"] is Outcome.PASS  # fmt: skip


def test_missing_total_and_bad_amount():
    r = {"menu": [{"nm": "TEA", "price": "18,182 15,455"}]}
    o = outcomes(r)
    assert o["has_total"] is Outcome.FAIL
    assert o["amount_format"] is Outcome.FAIL
    assert o["subtotal_plus_charges_is_total"] is Outcome.NA


def test_items_subtotal_variants():
    def rule(r):
        return next(x for x in check_receipt(r) if x.rule == "items_sum_to_subtotal")

    tax_incl = {"menu": [{"nm": "A", "price": "33,000"}],
                "sub_total": {"subtotal_price": "30,000", "tax_price": "3,000"}}  # fmt: skip
    assert rule(tax_incl).detail == "variant=tax_inclusive"
    disc = {"menu": [{"nm": "A", "price": "10,000", "discountprice": "-2,000"}],
            "sub_total": {"subtotal_price": "8,000"}}  # fmt: skip
    assert rule(disc).detail == "variant=item_discounts"
    subs = {"menu": [{"nm": "A", "price": "10,000", "sub": [{"nm": "x", "price": "1,000"}]}],
            "sub_total": {"subtotal_price": "11,000"}}  # fmt: skip
    assert rule(subs).detail == "variant=with_subs"
    wrong = {"menu": [{"nm": "A", "price": "10,000"}], "sub_total": {"subtotal_price": "9,000"}}
    assert rule(wrong).outcome is Outcome.FAIL


def test_route_only_counts_active_checks():
    bad = json.loads(json.dumps(GOOD))
    bad["menu"][0]["price"] = "11,000"
    res = run_checks(bad)
    assert route(res, ["parse", "schema"]) == ("auto", [])
    decision, reasons = route(res, ["parse", "schema", "item_cnt_x_unit"])
    assert decision == "review" and reasons == ["item_cnt_x_unit"]


def test_choose_settings_picks_smallest_passing_tolerance(tmp_path):
    golds = []
    for i in range(100):
        g = json.loads(json.dumps(GOOD))
        if i < 10:  # 10% off by 0.03%: exact fails, 0.001 passes
            g["total"]["total_price"] = "33,010"
            g["total"]["changeprice"] = "16,990"
        if i < 8:  # 8% wrong item arithmetic at every tolerance -> advisory
            g["menu"][0]["price"] = "15,000"
            g["menu"][1]["price"] = "15,000"
        golds.append(g)
    s = choose_settings(golds, [0.0, 0.001, 0.01], 0.05)
    assert s.tolerances["subtotal_plus_charges_is_total"] == 0.001
    assert "subtotal_plus_charges_is_total" in s.active
    assert "item_cnt_x_unit" not in s.active
    assert s.gold_fail_rates["item_cnt_x_unit"]["0.01"] == 0.08
    assert {"parse", "schema", "has_total"} <= set(s.active)
    s.save(tmp_path / "s.json")
    assert Settings.load(tmp_path / "s.json") == s


def test_config_points_at_settings_file():
    from rvlm.config import load_config

    cfg = load_config()
    assert cfg.rules.settings_file == "results/c17/rule_settings.json"
    assert cfg.rules.max_gold_failure_rate == 0.05
