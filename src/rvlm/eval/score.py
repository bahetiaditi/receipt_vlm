"""Field-level scoring of one predicted receipt against its gold label (REFERENCE 3.3).

Every leaf is a (field, value) pair. Line items in ``menu`` and ``void_menu`` are
first paired with gold items by Hungarian assignment on name similarity, with
sub-items paired the same way inside each matched item; ``sub_total`` and ``total``
fields pair by key. A leaf is a true positive when its paired gold leaf has the same
normalised value. Unpaired predicted leaves are false positives, unpaired gold leaves
false negatives. A failed parse scores every gold leaf as a false negative.

Why pair items first: flattening into (field, value) multisets, as some benchmarks do,
gives credit when the model writes the right price on the wrong item. Pairing makes an
item swap or merge cost what it should.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import numpy as np
from scipy.optimize import linear_sum_assignment

from rvlm.eval.normalise import norm_text, normalise
from rvlm.eval.ted import ted_accuracy

ITEM_GROUPS = ("menu", "void_menu")


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 1.0  # nothing to find and nothing claimed


@dataclass
class ReceiptScore:
    counts: Counts
    by_field: dict[str, Counts] = field(default_factory=dict)
    exact: bool = False
    ted: float = 0.0
    parsed: bool = True


def name_similarity(a: dict, b: dict) -> float:
    na, nb = norm_text(a.get("nm", "")), norm_text(b.get("nm", ""))
    if not na and not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _sub_overlap(p: dict, g: dict, prefix: str) -> int:
    """Shared sub-item leaves, so same-name rows that differ only in their add-ons
    ("ICE LATTE + oat milk" vs "ICE LATTE + less sugar") still pair correctly."""

    def keys(item: dict) -> Counter:
        return Counter(
            (k, normalise(f"{prefix}.sub.{k}", v))
            for s in item.get("sub", [])
            for k, v in s.items()
        )

    return sum((keys(p) & keys(g)).values())


def pair_items(
    pred: list[dict], gold: list[dict], min_sim: float, prefix: str = "menu"
) -> list[tuple[int, int]]:
    """Hungarian pairing maximising name similarity; pairs below ``min_sim`` are dropped.

    A small bonus per agreeing field (compared with the scorer's own typed
    normalisation) breaks ties between items with the same name, such as two
    "Tahu Telor Asin" rows priced "40,000." and "40,000" (C4.1: comparing them as raw
    text left the tie to chance, so shuffling items changed the score). It also lets
    nameless rows pair when their other fields agree.
    """
    if not pred or not gold:
        return []
    score = np.zeros((len(pred), len(gold)))
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            agree = sum(
                1
                for k in set(p) & set(g)
                if k not in ("nm", "sub")
                and normalise(f"{prefix}.{k}", p[k]) == normalise(f"{prefix}.{k}", g[k])
            )
            score[i, j] = name_similarity(p, g) + 0.01 * (agree + _sub_overlap(p, g, prefix))
    rows, cols = linear_sum_assignment(-score)
    pairs = []
    for i, j in zip(rows, cols, strict=True):
        has_names = "nm" in pred[i] or "nm" in gold[j]
        if (has_names and name_similarity(pred[i], gold[j]) >= min_sim) or (
            not has_names and score[i, j] > 0
        ):
            pairs.append((int(i), int(j)))
    return pairs


def _leaf_counts(pred: dict, gold: dict, prefix: str, by_field: dict[str, Counts]) -> Counts:
    """Compare the scalar fields of two dicts (an item, a sub-item, sub_total or total)."""
    c = Counts()
    for k in set(pred) | set(gold):
        if k == "sub":
            continue
        name = f"{prefix}.{k}"
        fc = by_field.setdefault(name, Counts())
        if k in pred and k in gold and normalise(name, pred[k]) == normalise(name, gold[k]):
            c.tp += 1
            fc.tp += 1
        else:
            if k in pred:
                c.fp += 1
                fc.fp += 1
            if k in gold:
                c.fn += 1
                fc.fn += 1
    return c


def _count_all(obj: dict, prefix: str, kind: str, by_field: dict[str, Counts]) -> Counts:
    """Every leaf of an unpaired item (or group) as FP (kind="fp") or FN (kind="fn")."""
    c = Counts()
    for k, v in obj.items():
        if k == "sub":
            for s in v:
                c.add(_count_all(s, f"{prefix}.sub", kind, by_field))
            continue
        fc = by_field.setdefault(f"{prefix}.{k}", Counts())
        setattr(c, kind, getattr(c, kind) + 1)
        setattr(fc, kind, getattr(fc, kind) + 1)
    return c


def _items(pred: list, gold: list, prefix: str, min_sim: float, by_field) -> Counts:
    c = Counts()
    pairs = pair_items(pred, gold, min_sim, prefix)
    for i, j in pairs:
        c.add(_leaf_counts(pred[i], gold[j], prefix, by_field))
        c.add(_items(pred[i].get("sub", []), gold[j].get("sub", []), f"{prefix}.sub", min_sim,
                     by_field))  # fmt: skip
    paired_p, paired_g = {i for i, _ in pairs}, {j for _, j in pairs}
    for i, p in enumerate(pred):
        if i not in paired_p:
            c.add(_count_all(p, prefix, "fp", by_field))
    for j, g in enumerate(gold):
        if j not in paired_g:
            c.add(_count_all(g, prefix, "fn", by_field))
    return c


def score_receipt(pred: dict | None, gold: dict, min_sim: float = 0.5) -> ReceiptScore:
    """Score one canonical prediction (None = parse failure) against one canonical gold."""
    by_field: dict[str, Counts] = {}
    if pred is None:
        total = Counts()
        for group, value in gold.items():
            items = value if isinstance(value, list) else [value]
            for it in items:
                total.add(_count_all(it, group, "fn", by_field))
        return ReceiptScore(total, by_field, exact=False, ted=0.0, parsed=False)

    total = Counts()
    for group in set(pred) | set(gold):
        p, g = pred.get(group), gold.get(group)
        if group in ITEM_GROUPS:
            total.add(_items(p or [], g or [], group, min_sim, by_field))
        else:
            total.add(_leaf_counts(p or {}, g or {}, group, by_field))
    exact = total.fp == 0 and total.fn == 0
    return ReceiptScore(total, by_field, exact=exact, ted=ted_accuracy(pred, gold), parsed=True)


GROUPS = ("menu", "void_menu", "sub_total", "total", "extra", "sroie")


def aggregate(scores: list[ReceiptScore]) -> dict:
    """Corpus metrics: micro F1, F1 per group and per field, exact match, TED, parse rate."""
    total = Counts()
    by_field: dict[str, Counts] = {}
    for s in scores:
        total.add(s.counts)
        for k, c in s.by_field.items():
            by_field.setdefault(k, Counts()).add(c)
    by_group: dict[str, Counts] = {}
    for k, c in by_field.items():
        by_group.setdefault(k.split(".", 1)[0], Counts()).add(c)
    n = len(scores)
    support = Counter({k: c.tp + c.fn for k, c in by_field.items()})

    def row(c: Counts) -> dict:
        return {"f1": round(c.f1, 4), "precision": round(c.precision, 4),
                "recall": round(c.recall, 4), "tp": c.tp, "fp": c.fp, "fn": c.fn}  # fmt: skip

    return {
        "receipts": n,
        "micro": row(total),
        "by_group": {g: row(by_group[g]) for g in GROUPS if g in by_group},
        "by_field": {
            k: row(by_field[k]) | {"support": support[k]}
            for k in sorted(by_field, key=lambda k: -support[k])
        },  # fmt: skip
        "exact_match_rate": round(sum(s.exact for s in scores) / n, 4) if n else 0.0,
        "ted_accuracy": round(sum(s.ted for s in scores) / n, 4) if n else 0.0,
        "parse_failure_rate": round(sum(not s.parsed for s in scores) / n, 4) if n else 0.0,
    }


def placeholder_zeros(pred: dict | None, gold: dict) -> int:
    """Predicted zero-valued leaves whose field the receipt does not have at all.

    Diagnoses the zero-shot habit seen in C6 of filling every schema field with "0".
    A zero on a field the gold receipt does have (a free item priced "0") is not
    counted: that may be a real value.
    """
    from rvlm.data.schema import field_name, iter_leaves

    if pred is None:
        return 0
    gold_fields = {field_name(p) for p, _ in iter_leaves(gold)}
    n = 0
    for path, value in iter_leaves(pred):
        name = field_name(path)
        if name not in gold_fields and normalise(name, value) in ("amt:0", "cnt:0", "txt:0"):
            n += 1
    return n
