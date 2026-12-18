"""Exploratory statistics for a receipt dataset, computed from canonical records.

Every number later sections depend on comes from here, not from dataset cards:
field coverage (what the model must learn), item structure (which TOON layout fits,
C5), image sizes (the resolution sweep, C15), number formats (the scorer's
normaliser, C4) and how often gold labels break the arithmetic rules (C17).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from rvlm.data.schema import field_name, iter_leaves
from rvlm.validate.arith import Outcome, check_items, check_receipt, parse_amount, separator_style
from rvlm.vision.tokens import VisionSpec, visual_tokens

PRICE_FIELDS = {
    "menu.unitprice", "menu.price", "menu.discountprice", "menu.itemsubtotal",
    "menu.sub.unitprice", "menu.sub.price", "void_menu.price",
    "sub_total.subtotal_price", "sub_total.discount_price", "sub_total.service_price",
    "sub_total.othersvc_price", "sub_total.tax_price", "total.total_price",
    "total.cashprice", "total.changeprice", "total.creditcardprice", "total.emoneyprice",
}  # fmt: skip
PIXEL_UNIT = 32 * 32  # one Qwen3-VL visual token (patch 16 x merge 2, measured in C2)


def _pct(values, qs=(0, 10, 50, 90, 100)) -> dict:
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {f"p{q}": float(np.percentile(arr, q)) for q in qs}


def item_key_signature(item: dict) -> tuple[str, ...]:
    return tuple(k for k in item if k != "sub")


def propose_sweep(
    pixels: list[int], spec: VisionSpec, coverage_q: float, span: float, ceiling_tokens: int
) -> list[int]:
    """Five descending max_pixels levels, geometric over ``span``, multiples of PIXEL_UNIT.

    R1 keeps the ``coverage_q`` quantile of images at native resolution (rounded up to
    whole tokens) unless that exceeds ``ceiling_tokens``; R5 = R1 / span, never below
    the processor's ``min_pixels``.
    """
    native = float(np.quantile(np.asarray(pixels, dtype=float), coverage_q))
    r1 = min(math.ceil(native / PIXEL_UNIT), ceiling_tokens) * PIXEL_UNIT
    # Keep the full span above the processor's floor; for small images R1 then sits
    # above native resolution, where it simply has no effect.
    r1 = max(r1, math.ceil(spec.min_pixels * span / PIXEL_UNIT) * PIXEL_UNIT)
    levels = []
    for i in range(5):
        px = r1 / (span ** (i / 4))
        levels.append(max(spec.min_pixels, round(px / PIXEL_UNIT) * PIXEL_UNIT))
    if len(set(levels)) != 5:
        raise ValueError(f"sweep collapsed to duplicate levels: {levels}")
    return levels


EXAMPLE_REPAIRS = {"list_leaf_joined", "list_leaf_deduped", "list_group_merged"}


def compute(
    records,
    spec: VisionSpec,
    coverage_q: float = 0.9,
    span: float = 8.0,
    ceiling_tokens: int = 2048,
    max_examples: int = 5,
    tolerances: tuple[float, ...] = (0.0,),
    max_repair_examples: int = 80,
) -> dict:
    counts = Counter()
    repairs_by_kind, repairs_by_field = Counter(), Counter()
    field_receipts = Counter()  # receipts containing the field at least once
    field_leaves = Counter()
    items_per_receipt, subs_per_item = [], []
    n_receipts_with_sub = n_receipts_with_void = n_uniform = 0
    missing_in_items = Counter()
    sep_styles: dict[str, Counter] = defaultdict(Counter)
    amount_flags = Counter()
    heights, widths, pixels = [], [], []
    rule_counts: dict[str, Counter] = defaultdict(Counter)
    rule_variants: dict[str, Counter] = defaultdict(Counter)
    rule_examples: dict[str, list] = defaultdict(list)
    all_item_fields: Counter = Counter()
    errors = []
    repair_examples = []
    tol_fail: dict[str, Counter] = defaultdict(Counter)  # rule -> tolerance -> fails
    tol_applicable: dict[str, Counter] = defaultdict(Counter)

    for r in records:
        if getattr(r, "error", None):
            errors.append({"id": r.receipt_id, "error": r.error})
            continue
        counts[r.split] += 1
        for rep in r.repairs:
            repairs_by_kind[rep.kind] += 1
            repairs_by_field[f"{rep.kind}:{field_name(rep.path)}"] += 1
            if rep.kind in EXAMPLE_REPAIRS and len(repair_examples) < max_repair_examples:
                repair_examples.append(
                    {"id": r.receipt_id, "kind": rep.kind, "path": rep.path, "raw": rep.raw}
                )

        names = set()
        for path, value in iter_leaves(r.label):
            name = field_name(path)
            names.add(name)
            field_leaves[name] += 1
            if name in PRICE_FIELDS:
                sep_styles[name][separator_style(value)] += 1
                a = parse_amount(value)
                amount_flags["values"] += 1
                amount_flags["no_digits"] += a.value is None
                amount_flags["decimals_dropped"] += a.had_decimals
                amount_flags["negative"] += a.negative
        field_receipts.update(names)

        menu = r.label.get("menu", [])
        items_per_receipt.append(len(menu))
        n_receipts_with_void += "void_menu" in r.label
        if any("sub" in it for it in menu):
            n_receipts_with_sub += 1
        for it in menu:
            subs_per_item.append(len(it.get("sub", [])))
            all_item_fields.update(item_key_signature(it))
        if (
            menu
            and len({item_key_signature(it) for it in menu}) == 1
            and not any("sub" in it for it in menu)
        ):
            n_uniform += 1
        union = set().union(*(item_key_signature(it) for it in menu)) if menu else set()
        for it in menu:
            for k in union - set(item_key_signature(it)):
                missing_in_items[k] += 1

        h, w = r.image_size()
        heights.append(h)
        widths.append(w)
        pixels.append(h * w)

        for tol in tolerances:
            for res in check_items(r.label, tol) + check_receipt(r.label, tol):
                if res.outcome is not Outcome.NA:
                    tol_applicable[res.rule][tol] += 1
                    tol_fail[res.rule][tol] += res.outcome is Outcome.FAIL

        for res in check_items(r.label) + check_receipt(r.label):
            rule_counts[res.rule][res.outcome.value] += 1
            if res.outcome is Outcome.PASS and res.detail.startswith("variant="):
                rule_variants[res.rule][res.detail[8:]] += 1
            if res.outcome is Outcome.FAIL and len(rule_examples[res.rule]) < max_examples:
                rule_examples[res.rule].append({"id": r.receipt_id, "detail": res.detail})

    n = sum(counts.values())
    n_items = len(subs_per_item)
    tokens_default = [visual_tokens(h, w, spec) for h, w in zip(heights, widths, strict=True)]
    sweep = propose_sweep(pixels, spec, coverage_q, span, ceiling_tokens)
    tokens_by_level = {
        str(m): _pct([visual_tokens(h, w, spec.with_max_pixels(m))
                      for h, w in zip(heights, widths, strict=True)])
        for m in sweep
    }  # fmt: skip

    rules = {}
    for rule, c in sorted(rule_counts.items()):
        applicable = c["pass"] + c["fail"]
        rules[rule] = {
            "pass": c["pass"],
            "fail": c["fail"],
            "not_applicable": c["not_applicable"],
            "fail_rate_when_applicable": round(c["fail"] / applicable, 4) if applicable else None,
            "pass_variants": dict(rule_variants[rule]),
            "fail_rate_by_tolerance": {
                str(t): round(tol_fail[rule][t] / tol_applicable[rule][t], 4)
                for t in tolerances
                if tol_applicable[rule][t]
            },
            "fail_examples": rule_examples[rule],
        }

    return {
        "receipts": n,
        "by_split": dict(counts),
        "canonicalize_errors": errors,
        "repairs": {
            "by_kind": dict(repairs_by_kind),
            "by_kind_and_field": dict(repairs_by_field),
            "examples": repair_examples,
        },
        "fields": {
            name: {
                "receipts": field_receipts[name],
                "share": round(field_receipts[name] / n, 4),
                "leaves": field_leaves[name],
            }
            for name in sorted(field_receipts, key=lambda k: -field_receipts[k])
        },  # fmt: skip
        "items": {
            "per_receipt": _pct(items_per_receipt),
            "total_items": n_items,
            "receipts_with_sub_items": n_receipts_with_sub,
            "items_with_sub_items": sum(1 for s in subs_per_item if s),
            "receipts_with_void_menu": n_receipts_with_void,
            "receipts_with_uniform_items": n_uniform,
            "item_field_frequency": dict(all_item_fields.most_common()),
            "missing_field_within_receipt": dict(missing_in_items.most_common()),
        },
        "amounts": {
            "flags": dict(amount_flags),
            "separator_style": {k: dict(v) for k, v in sorted(sep_styles.items())},
        },
        "images": {
            "height": _pct(heights),
            "width": _pct(widths),
            "pixels": _pct(pixels),
            "visual_tokens_default": _pct(tokens_default),
            "proposed_sweep_levels": sweep,
            "visual_tokens_by_level": tokens_by_level,
        },
        "gold_rule_audit": rules,
    }
