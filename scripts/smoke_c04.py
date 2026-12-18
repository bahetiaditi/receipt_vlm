"""C4 smoke (Mac): the scorer on real CORD labels, with controlled corruptions.

Uses the CORD files already cached by C3 (no new download, no GPU):
    python scripts/smoke_c04.py
Checks that gold scored against itself is perfect on all 1,000 receipts, that each
corruption moves the metrics the way it should, times the scorer, and re-runs the
gold-rule audit with C4's stricter amount parser. Writes results/c04/scorer_checks.json.
"""

from __future__ import annotations

import copy
import json
import random
import sys
import time

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.data.schema import TOTAL_FIELDS
from rvlm.eval.normalise import norm_amount
from rvlm.eval.score import aggregate, score_receipt
from rvlm.validate.arith import Outcome, check_items, check_receipt


def drop_last_item(lab, rng):
    if lab.get("menu"):
        lab["menu"].pop()
    return lab


def misread_total(lab, rng):
    t = lab.get("total", {}).get("total_price")
    if t and any(c.isdigit() for c in t):
        i = max(i for i, c in enumerate(t) if c.isdigit())
        lab["total"]["total_price"] = t[:i] + str((int(t[i]) + 1) % 10) + t[i + 1 :]
    return lab


def swap_separators(lab, rng):
    """Same amounts written with the other thousands separator: F1 must not move."""

    def flip(v):
        return v.translate(str.maketrans(",.", ".,"))

    for g in ("sub_total", "total"):
        for k in lab.get(g, {}):
            # Only single, parseable amounts: a multi-amount label is compared as text.
            if k.endswith("price") and norm_amount(lab[g][k]) is not None:
                lab[g][k] = flip(lab[g][k])
    return lab


def shuffle_items(lab, rng):
    if lab.get("menu"):
        rng.shuffle(lab["menu"])
    return lab


def add_hallucination(lab, rng):
    """Add a total field the receipt does not have (C4.1: the first version overwrote
    an existing emoneyprice, which also removed a true value and lowered recall)."""
    total = lab.setdefault("total", {})
    missing = [k for k in TOTAL_FIELDS if k not in total]
    if missing:
        total[missing[0]] = "12,345"
    return lab


CORRUPTIONS = {
    "drop_last_item": drop_last_item,
    "misread_total": misread_total,
    "swap_separators": swap_separators,
    "shuffle_items": shuffle_items,
    "add_hallucination": add_hallucination,
    "parse_failure": None,
}


def main() -> int:
    cfg = load_config()
    c = cfg.data.cord
    min_sim = cfg.eval.item_match_min_name_sim
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache")
    records = [r for s in cord.SPLITS for r in cord.iter_split(s, paths[s])]
    golds = {r.receipt_id: r.label for r in records}
    print(f"loaded {len(golds)} canonical labels @ {c.revision[:8]}")

    t0 = time.perf_counter()
    self_scores = [score_receipt(copy.deepcopy(g), g, min_sim) for g in golds.values()]
    secs = time.perf_counter() - t0
    self_agg = aggregate(self_scores)
    print(
        f"gold vs gold: micro F1 {self_agg['micro']['f1']}, exact {self_agg['exact_match_rate']},"
        f" TED {self_agg['ted_accuracy']} | {1000 * secs / len(golds):.1f} ms per receipt"
    )

    val = [r.label for r in records if r.split == "validation"]
    rng = random.Random(0)
    val_ids = [r.receipt_id for r in records if r.split == "validation"]
    corrupted = {}
    for name, fn in CORRUPTIONS.items():
        scores = []
        for g in val:
            pred = None if fn is None else fn(copy.deepcopy(g), rng)
            scores.append(score_receipt(pred, g, min_sim))
        a = aggregate(scores)
        if name in ("shuffle_items", "swap_separators"):
            # These must not change F1 on any receipt; name the ones that do.
            bad = [i for i, s in zip(val_ids, scores, strict=True) if s.counts.f1 < 1.0]
            if bad:
                print(f"  {name}: F1 < 1 on {bad}")
        corrupted[name] = {k: a[k] for k in ("micro", "exact_match_rate", "ted_accuracy",
                                             "parse_failure_rate")}  # fmt: skip
        print(
            f"  {name:<18} F1 {a['micro']['f1']:.4f}  P {a['micro']['precision']:.4f}  "
            f"R {a['micro']['recall']:.4f}  exact {a['exact_match_rate']:.2f}  "
            f"TED {a['ted_accuracy']:.4f}"
        )

    # Expected directions, decided before looking at the numbers.
    checks = {
        "gold_vs_gold_perfect": self_agg["micro"]["f1"] == 1.0
        and self_agg["exact_match_rate"] == 1.0 and self_agg["ted_accuracy"] == 1.0,
        "separator_swap_keeps_f1": corrupted["swap_separators"]["micro"]["f1"] == 1.0,
        "shuffle_keeps_f1": corrupted["shuffle_items"]["micro"]["f1"] == 1.0,
        "drop_lowers_recall_only": corrupted["drop_last_item"]["micro"]["precision"] == 1.0
        and corrupted["drop_last_item"]["micro"]["recall"] < 1.0,
        "hallucination_lowers_precision_only": corrupted["add_hallucination"]["micro"]["recall"]
        == 1.0 and corrupted["add_hallucination"]["micro"]["precision"] < 1.0,
        "misread_lowers_both": corrupted["misread_total"]["micro"]["precision"] < 1.0
        and corrupted["misread_total"]["micro"]["recall"] < 1.0,
        "parse_failure_zero": corrupted["parse_failure"]["micro"]["f1"] == 0.0,
    }  # fmt: skip
    print("checks:", json.dumps(checks, indent=1))

    audit = {}
    for tol in cfg.rules.audit_tolerances:
        fails, applicable = {}, {}
        for g in golds.values():
            for res in check_items(g, tol) + check_receipt(g, tol):
                if res.outcome is not Outcome.NA:
                    applicable[res.rule] = applicable.get(res.rule, 0) + 1
                    fails[res.rule] = fails.get(res.rule, 0) + (res.outcome is Outcome.FAIL)
        audit[str(tol)] = {k: round(fails[k] / applicable[k], 4) for k in sorted(applicable)}
    print("gold-rule fail rate by tolerance (C4 parser):", json.dumps(audit, indent=1))

    out = cfg.resolve(cfg.paths.results_dir) / "c04" / "scorer_checks.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "revision": c.revision, "min_name_sim": min_sim,
        "ms_per_receipt": round(1000 * secs / len(golds), 2),
        "gold_vs_gold": self_agg["micro"] | {"exact": self_agg["exact_match_rate"],
                                             "ted": self_agg["ted_accuracy"]},
        "corruptions_on_validation": corrupted, "checks": checks, "gold_rule_audit": audit,
    }, indent=1) + "\n")  # fmt: skip
    ok = all(checks.values())
    print("C4 SMOKE PASSED" if ok else "C4 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
