"""Normalisation applied only by the scorer, never to targets (REFERENCE Section 3.3).

The rules are deliberately strict and fixed before any model runs:
- amounts compare as signed whole-unit integers, so "28,000", "28.000" and
  "Rp 28.000" agree, and "-2,727" differs from "2,727";
- counts compare as integers, so "1 x", "1x" and "1" agree;
- everything else compares as text after trimming, collapsing runs of whitespace and
  case-folding.
A value that cannot be parsed as its type (no digits, or several amounts in one
field) falls back to the text rule, so it only matches an identical string.
"""

from __future__ import annotations

import re

from rvlm.data.schema import AMOUNT_FIELDS, COUNT_FIELDS
from rvlm.validate.arith import parse_amount

_WS = re.compile(r"\s+")


def norm_text(value: str) -> str:
    return _WS.sub(" ", value.strip()).casefold()


def norm_amount(value: str) -> str | None:
    a = parse_amount(value)
    if a.value is None:
        return None
    return f"-{a.value}" if a.negative and a.value else str(a.value)


def norm_count(value: str) -> str | None:
    digits = re.findall(r"\d+", value)
    # "1 x" -> 1; "2.00" -> 2 (decimals on counts are printing noise); "x2" -> 2.
    if len(digits) == 1 or (len(digits) == 2 and set(digits[1]) == {"0"}):
        return str(int(digits[0]))
    return None


def norm_decimal(value: str) -> str | None:
    """SROIE totals ("9.00", "RM 1,234.50", "1234.5"): Malaysian receipts use "." for
    decimals and "," for thousands, so compare the value in cents."""
    s = re.sub(r"(?i)\brm\b|[^0-9.,\-]", "", value).replace(",", "")
    try:
        return str(round(float(s) * 100))
    except ValueError:
        return None


def normalise(field: str, value: str) -> str:
    """Comparison key for one leaf; ``field`` is an index-free name like "menu.price"."""
    if field == "sroie.total":
        n = norm_decimal(value)
        if n is not None:
            return "amt:" + n
    elif field in AMOUNT_FIELDS:
        n = norm_amount(value)
        if n is not None:
            return "amt:" + n
    elif field in COUNT_FIELDS:
        n = norm_count(value)
        if n is not None:
            return "cnt:" + n
    return "txt:" + norm_text(value)
