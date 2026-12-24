"""Amount parsing and the receipt arithmetic checks (REFERENCE Section 8.3).

C3 uses these to audit the *gold* labels: a rule that real receipts break often
(discounts, rounding, partial labels) must be loosened before it can be trusted to
flag model errors. C17 builds the full validation layer on top of them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

_DECIMAL_TAIL = re.compile(r"[.,](\d{1,2})$")


@dataclass(frozen=True)
class Amount:
    value: int | None  # whole currency units; None if no digits or several amounts
    had_decimals: bool  # a trailing ,dd or .dd after another separator was dropped
    negative: bool
    multiple: bool = False  # the text holds several amounts, e.g. "18,182 15,455"


_AMOUNT_LIKE = re.compile(r"^\d{1,3}([.,]\d{3})+([.,]\d{1,2})?$|^\d{3,}([.,]\d{1,2})?$")


def _several_amounts(s: str) -> bool:
    """True when whitespace separates two or more tokens that each look like a whole
    amount. CORD joins multi-valued labels with spaces ("18,182 15,455"); a single
    amount printed with a space as thousands separator ("28 000") has short groups and
    is not caught, because "28" alone does not look like an amount."""
    tokens = [re.sub(r"[^\d.,]", "", t) for t in s.split()]
    return sum(1 for t in tokens if t and _AMOUNT_LIKE.match(t)) >= 2


def parse_amount(text: str) -> Amount:
    """Parse a printed amount such as "28,000", "Rp 28.000", "-5.000", "1,400 -" or "28,000.00".

    Indonesian receipts use "." or "," as thousands separators and rarely print cents.
    A trailing 1-2 digit group is treated as decimals only when another separator
    precedes it ("28,000.00"), because "28.00" alone is far more often 28,00(0) cut off
    than 28 rupiah. Decimals are dropped, and recorded, rather than guessed.
    """
    s = text.strip()
    if _several_amounts(s):
        return Amount(None, False, False, multiple=True)
    # Leading minus, trailing minus ("1,400 -", printed by some POS systems) or brackets.
    negative = s.startswith("-") or s.endswith("-") or (s.startswith("(") and s.endswith(")"))
    body = re.sub(r"[^\d.,]", "", s)
    had_decimals = False
    m = _DECIMAL_TAIL.search(body)
    if m and re.search(r"[.,]", body[: m.start()]):
        body = body[: m.start()]
        had_decimals = True
    digits = re.sub(r"\D", "", body)
    return Amount(int(digits) if digits else None, had_decimals, negative)


def amount(text: str | None) -> int | None:
    """Signed integer value or None (missing field or no digits)."""
    if text is None:
        return None
    a = parse_amount(text)
    if a.value is None:
        return None
    return -a.value if a.negative else a.value


def separator_style(text: str) -> str:
    """Classify how an amount is written: none, comma, dot, both, or space."""
    body = re.sub(r"[^\d., ]", "", text.strip()).strip()
    has_c, has_d, has_s = "," in body, "." in body, " " in body
    if has_c and has_d:
        return "both"
    if has_c:
        return "comma"
    if has_d:
        return "dot"
    if has_s:
        return "space"
    return "none"


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NA = "not_applicable"  # a field the rule needs is missing or unparseable


@dataclass(frozen=True)
class RuleResult:
    rule: str
    outcome: Outcome
    detail: str = ""


def _close(a: int, b: int, tolerance: float) -> bool:
    # tolerance is relative (0.01 = 1%); 0 means exact.
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def check_items(receipt: dict, tolerance: float = 0.0) -> list[RuleResult]:
    """Rule 1: count x unit price = price, per item where all three are present."""
    results = []
    for i, item in enumerate(receipt.get("menu", [])):
        cnt, unit, price = (
            amount(item.get("cnt")),
            amount(item.get("unitprice")),
            amount(item.get("price")),
        )
        if None in (cnt, unit, price):
            results.append(RuleResult("item_cnt_x_unit", Outcome.NA, f"menu[{i}]"))
            continue
        subs = sum(amount(s.get("price")) or 0 for s in item.get("sub", []))
        # The variant that passed is recorded so the EDA can tell how CORD prices
        # sub-items (inside the parent's price or separately) instead of assuming.
        if _close(cnt * unit, price, tolerance):
            results.append(RuleResult("item_cnt_x_unit", Outcome.PASS, "variant=plain"))
        elif subs and _close(cnt * unit + subs, price, tolerance):
            results.append(RuleResult("item_cnt_x_unit", Outcome.PASS, "variant=with_subs"))
        else:
            results.append(RuleResult("item_cnt_x_unit", Outcome.FAIL, f"menu[{i}]"))
    return results


def check_receipt(receipt: dict, tolerance: float = 0.0) -> list[RuleResult]:
    """Rules 2-4 on one canonical receipt (rule 1 is per item: ``check_items``)."""
    st, tot = receipt.get("sub_total", {}), receipt.get("total", {})
    results = []

    prices = [amount(it.get("price")) for it in receipt.get("menu", [])]
    subtotal = amount(st.get("subtotal_price"))
    if not prices or None in prices or subtotal is None:
        results.append(RuleResult("items_sum_to_subtotal", Outcome.NA))
    else:
        # Variants (added in C17 from the C3 failure examples, before the C17 gold run):
        # plain; item discounts printed as separate negative amounts; add-ons priced
        # outside their item; prices that include tax/service while the printed
        # subtotal is net (C3: sum 33,000 vs subtotal 30,000 with 10% tax).
        total_items = sum(prices)
        item_disc = sum(abs(amount(it.get("discountprice")) or 0) for it in receipt["menu"])
        subs = sum(amount(s.get("price")) or 0 for it in receipt["menu"]
                   for s in it.get("sub", []))  # fmt: skip
        charges = sum(amount(st.get(k)) or 0 for k in ("tax_price", "service_price"))
        variants = [("plain", total_items)]
        if item_disc:
            variants.append(("item_discounts", total_items - item_disc))
        if subs:
            variants.append(("with_subs", total_items + subs))
        if charges:
            variants.append(("tax_inclusive", total_items - charges))
        hit = next((name for name, val in variants if _close(val, subtotal, tolerance)), None)
        results.append(
            RuleResult(
                "items_sum_to_subtotal",
                Outcome.PASS if hit else Outcome.FAIL,
                f"variant={hit}" if hit else f"sum={total_items} subtotal={subtotal}",
            )
        )

    total = amount(tot.get("total_price"))
    if subtotal is None or total is None:
        results.append(RuleResult("subtotal_plus_charges_is_total", Outcome.NA))
    else:
        extras = sum(amount(st.get(k)) or 0 for k in ("tax_price", "service_price",
                                                      "othersvc_price"))  # fmt: skip
        discount = abs(amount(st.get("discount_price")) or 0)
        expected = subtotal + extras - discount
        name = "subtotal_plus_charges_is_total"
        if _close(expected, total, tolerance):
            results.append(RuleResult(name, Outcome.PASS, "variant=strict"))
        elif extras and _close(subtotal, total, tolerance):
            # Tax already inside the subtotal; counted separately so C17 can decide
            # whether to accept it.
            results.append(RuleResult(name, Outcome.PASS, "variant=inclusive"))
        else:
            results.append(RuleResult(name, Outcome.FAIL, f"expected={expected} total={total}"))

    cash, change = amount(tot.get("cashprice")), amount(tot.get("changeprice"))
    if None in (cash, change, total):
        results.append(RuleResult("cash_minus_total_is_change", Outcome.NA))
    else:
        # Some receipts print change as "-16,000"; its size is what the rule checks.
        ok = _close(cash - total, abs(change), tolerance)
        results.append(
            RuleResult(
                "cash_minus_total_is_change",
                Outcome.PASS if ok else Outcome.FAIL,
                f"cash={cash} total={total} change={change}",
            )
        )
    return results
