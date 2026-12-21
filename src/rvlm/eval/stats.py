"""Paired bootstrap for differences in corpus micro F1 between two conditions.

Both conditions are scored on the same receipts, so resampling receipts (not fields)
and recomputing each condition's micro F1 on the same resample gives an interval for
the difference that respects the pairing (REFERENCE 9: claims need paired 95% intervals).
"""

from __future__ import annotations

import random


def _f1(tp: int, fp: int, fn: int) -> float:
    if tp == 0:
        return 1.0 if fp == fn == 0 else 0.0
    return 2 * tp / (2 * tp + fp + fn)


def micro_f1(rows: list[dict]) -> float:
    return _f1(sum(r["tp"] for r in rows), sum(r["fp"] for r in rows), sum(r["fn"] for r in rows))


def paired_bootstrap(a: list[dict], b: list[dict], n: int = 1000, ci: float = 0.95,
                     seed: int = 0) -> dict:  # fmt: skip
    """Rows carry id, tp, fp, fn (results/*/preds_*.jsonl). Returns F1(b) - F1(a) with a
    percentile interval and the share of resamples where b beats a."""
    by_id = {r["id"]: r for r in a}
    if set(by_id) != {r["id"] for r in b} or len(by_id) != len(a):
        raise ValueError("paired bootstrap needs the same receipts in both conditions")
    pairs = [(by_id[r["id"]], r) for r in b]
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        diffs.append(micro_f1([p[1] for p in sample]) - micro_f1([p[0] for p in sample]))
    diffs.sort()
    lo = diffs[int((1 - ci) / 2 * n)]
    hi = diffs[min(n - 1, int((1 + ci) / 2 * n))]
    return {"diff": round(micro_f1(b) - micro_f1(a), 4), "lo": round(lo, 4), "hi": round(hi, 4),
            "p_b_better": round(sum(d > 0 for d in diffs) / n, 4), "n": n, "ci": ci}  # fmt: skip
