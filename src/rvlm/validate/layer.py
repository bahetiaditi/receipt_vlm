"""Validation layer: check an extracted receipt and route it to auto-accept or review.

Checks (each PASS, FAIL or NA for one receipt):

- parse                           the model output could be decoded at all
- schema                          only known keys, string values, nothing empty
                                  (rvlm.formats.json_schema); catches invented keys
- has_total                       total.total_price is present
- amount_format                   every amount field parses to exactly one amount
- item_cnt_x_unit                 count x unit price = price, per item
- items_sum_to_subtotal           item prices add up to the subtotal (with variants)
- subtotal_plus_charges_is_total  subtotal + tax + service - discount = total
- cash_minus_total_is_change      cash - total = change

Which checks may route a receipt to review is measured, not assumed (C17, REFERENCE 8):
a check is active only if it fails at most ``rules.max_gold_failure_rate`` (5%) of the
correct labels it applies to, at the smallest tolerance in ``rules.audit_tolerances``
that achieves this. Otherwise it is advisory: reported, never routing, because it would
send too many correct receipts to review. parse and schema are always active (the
schema is built so that every canonical label passes it).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rvlm.data.schema import AMOUNT_FIELDS, field_name, iter_leaves
from rvlm.formats.json_schema import conforms, receipt_json_schema
from rvlm.validate.arith import Outcome, check_items, check_receipt, parse_amount

ARITH = ("item_cnt_x_unit", "items_sum_to_subtotal", "subtotal_plus_charges_is_total",
         "cash_minus_total_is_change")  # fmt: skip
CHECKS = ("parse", "schema", "has_total", "amount_format", *ARITH)
ALWAYS_ACTIVE = ("parse", "schema")
_SCHEMA = receipt_json_schema()


@dataclass
class CheckResult:
    check: str
    outcome: Outcome
    detail: str = ""


@dataclass
class Settings:
    tolerances: dict[str, float]
    active: list[str]
    gold_fail_rates: dict[str, dict[str, float]] = field(default_factory=dict)
    gold_receipts: int = 0
    max_gold_failure_rate: float = 0.05

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> Settings:
        return cls(**json.loads(Path(path).read_text()))


def run_checks(
    receipt: dict | None, tolerances: dict[str, float] | None = None
) -> list[CheckResult]:
    """All checks on one decoded receipt (None = the output could not be decoded)."""
    tol = tolerances or {}
    if receipt is None:
        return [CheckResult("parse", Outcome.FAIL)] + [
            CheckResult(c, Outcome.NA) for c in CHECKS[1:]]  # fmt: skip
    out = [CheckResult("parse", Outcome.PASS)]
    errs = conforms(receipt, _SCHEMA)
    out.append(CheckResult("schema", Outcome.FAIL if errs else Outcome.PASS, "; ".join(errs[:3])))
    has = bool(receipt.get("total", {}).get("total_price"))
    out.append(CheckResult("has_total", Outcome.PASS if has else Outcome.FAIL))
    bad = [f"{field_name(p)}={v!r}" for p, v in iter_leaves(receipt)
           if field_name(p) in AMOUNT_FIELDS
           and (parse_amount(v).value is None or parse_amount(v).multiple)]  # fmt: skip
    amounts = any(field_name(p) in AMOUNT_FIELDS for p, _ in iter_leaves(receipt))
    out.append(CheckResult("amount_format",
                           Outcome.FAIL if bad else Outcome.PASS if amounts else Outcome.NA,
                           "; ".join(bad[:3])))  # fmt: skip
    items = check_items(receipt, tol.get("item_cnt_x_unit", 0.0))
    fails = [r.detail for r in items if r.outcome is Outcome.FAIL]
    applies = any(r.outcome is not Outcome.NA for r in items)
    out.append(CheckResult("item_cnt_x_unit",
                           Outcome.FAIL if fails else Outcome.PASS if applies else Outcome.NA,
                           ", ".join(fails[:3])))  # fmt: skip
    for name in ARITH[1:]:
        r = next(r for r in check_receipt(receipt, tol.get(name, 0.0)) if r.rule == name)
        out.append(CheckResult(name, r.outcome, r.detail))
    return out


def route(results: list[CheckResult], active: list[str]) -> tuple[str, list[str]]:
    """("review", reasons) if any active check failed, else ("auto", [])."""
    reasons = [r.check for r in results if r.outcome is Outcome.FAIL and r.check in active]
    return ("review" if reasons else "auto"), reasons


def choose_settings(gold_labels: list[dict], grid: list[float], max_fail: float) -> Settings:
    """Pick each check's tolerance and whether it is active, from correct labels only."""
    rates: dict[str, dict[str, float]] = {}
    tolerances: dict[str, float] = {}
    active = list(ALWAYS_ACTIVE)
    for check in CHECKS[2:]:
        rates[check] = {}
        tuned = check in ARITH
        for t in grid if tuned else [0.0]:
            outcomes = [next(r for r in run_checks(lab, {check: t}) if r.check == check).outcome
                        for lab in gold_labels]  # fmt: skip
            applicable = [o for o in outcomes if o is not Outcome.NA]
            rate = (
                sum(o is Outcome.FAIL for o in applicable) / len(applicable) if applicable else 0.0
            )
            rates[check][str(t)] = round(rate, 4)
            if check not in tolerances and rate <= max_fail:
                tolerances[check] = t
        if check in tolerances:
            active.append(check)
        elif tuned:
            tolerances[check] = grid[-1]  # advisory: report at the loosest tolerance
        else:
            tolerances[check] = 0.0
    return Settings(tolerances, active, rates, len(gold_labels), max_fail)


def route_rows(rows: list[dict], settings: Settings) -> dict:
    """Route saved predictions (results/*/preds_*.jsonl rows) and measure the flags
    against "wrong" = not an exact match (F1 < 1). Used by C17 on validation and C21 on
    test."""
    from rvlm.formats.codecs import JsonCodec

    codec = JsonCodec()
    n = wrong = review = caught = 0
    fires: dict[str, int] = {}
    for row in rows:
        receipt = codec.decode(row["text"]).receipt if row.get("text") is not None else None
        res = run_checks(receipt, settings.tolerances)
        decision, reasons = route(res, settings.active)
        is_wrong = row["f1"] < 1.0
        n += 1
        wrong += is_wrong
        if decision == "review":
            review += 1
            caught += is_wrong
            for c in reasons:
                fires[c] = fires.get(c, 0) + 1
    return {"n": n, "wrong": wrong, "review": review, "review_rate": round(review / n, 4),
            "precision": round(caught / review, 4) if review else None,
            "recall": round(caught / wrong, 4) if wrong else None,
            "base_wrong_rate": round(wrong / n, 4), "fires": fires}  # fmt: skip
