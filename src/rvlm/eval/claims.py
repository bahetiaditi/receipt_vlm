"""Apply the pre-registered decision rules (REFERENCE 9.3, config ``decision_rules``).

Each function returns a verdict ("supported", "falsified" or "inconclusive") with the
numbers it was based on. F1 values are fractions (0.887); the rules are in F1 points, so
gaps are compared as 100 x difference. Thresholds come only from the config, which a
test locks, so a verdict can never be produced against a moved threshold.
"""

from __future__ import annotations

from rvlm.config import DecisionRulesCfg


def _points(a: float, b: float) -> float:
    return round(100 * (a - b), 2)


def claim2a(b0_json_f1: float, b0_toon_f1: float, r: DecisionRulesCfg) -> dict:
    """A zero-shot TOON gap exists: B0-TOON at least 3 points below B0-JSON."""
    gap = _points(b0_json_f1, b0_toon_f1)
    if gap >= r.claim2a_min_zeroshot_gap:
        verdict = "supported"
    elif abs(gap) <= r.claim2a_no_gap_within:
        verdict = "falsified"
    else:
        verdict = "inconclusive"
    return {"claim": "2a", "verdict": verdict, "gap_points": gap,
            "supported_if_gap_at_least": r.claim2a_min_zeroshot_gap,
            "falsified_if_gap_within": r.claim2a_no_gap_within}  # fmt: skip


def claim2b(f_json_f1: float, f_toon_f1: float, json_tokens: float, toon_tokens: float,
            r: DecisionRulesCfg) -> dict:  # fmt: skip
    """Fine-tuning closes it: F-TOON within 1.5 points of F-JSON with >= 25% fewer output
    tokens. Falsified if more than 3 points below or under 15% token saving."""
    gap = _points(f_json_f1, f_toon_f1)
    saving = round(1 - toon_tokens / json_tokens, 4)
    if gap <= r.claim2b_max_gap and saving >= r.claim2b_min_token_saving:
        verdict = "supported"
    elif gap > r.claim2b_falsify_gap or saving < r.claim2b_falsify_saving:
        verdict = "falsified"
    else:
        verdict = "inconclusive"
    accuracy = ("met" if gap <= r.claim2b_max_gap else
                "failed" if gap > r.claim2b_falsify_gap else "between")  # fmt: skip
    tokens = ("met" if saving >= r.claim2b_min_token_saving else
              "failed" if saving < r.claim2b_falsify_saving else "between")  # fmt: skip
    return {"claim": "2b", "verdict": verdict, "gap_points": gap, "token_saving": saving,
            "accuracy_criterion": accuracy, "token_criterion": tokens}  # fmt: skip


def claim1(f_json_f1: float, b0_f1: float, b2_f1: float, lo_vs_b0: float, lo_vs_b2: float,
           r: DecisionRulesCfg) -> dict:  # fmt: skip
    """Fine-tuning beats zero-shot and OCR: F-JSON at least 5 points above B0-JSON and 3
    above B2, both paired 95% intervals excluding 0 (``lo_*`` = interval lower bounds,
    as fractions). Falsified if F-JSON is less than 2 points above B0-JSON."""
    gain_b0, gain_b2 = _points(f_json_f1, b0_f1), _points(f_json_f1, b2_f1)
    if (gain_b0 >= r.claim1_min_gain_vs_zeroshot and gain_b2 >= r.claim1_min_gain_vs_ocr
            and lo_vs_b0 > 0 and lo_vs_b2 > 0):  # fmt: skip
        verdict = "supported"
    elif gain_b0 < r.claim1_falsify_below:
        verdict = "falsified"
    else:
        verdict = "inconclusive"
    return {"claim": "1", "verdict": verdict, "gain_vs_b0_points": gain_b0,
            "gain_vs_b2_points": gain_b2, "ci_lo_vs_b0": lo_vs_b0,
            "ci_lo_vs_b2": lo_vs_b2}  # fmt: skip


def seed_spread(values: list[float]) -> dict:
    """Mean and range across seeds (REFERENCE 6.4: report mean and range, and do not
    claim a difference smaller than the seed range)."""
    return {"n": len(values), "mean": round(sum(values) / len(values), 4),
            "min": round(min(values), 4), "max": round(max(values), 4),
            "range_points": round(100 * (max(values) - min(values)), 2)}  # fmt: skip


def claim3(levels: list[dict], r: DecisionRulesCfg) -> dict:
    """Visual tokens can be cut: some level with at most 50% of R1's visual tokens keeps
    F-JSON within 2 points of R1; falsified if every such level loses more than 5.

    ``levels`` are dicts with ``name``, ``visual_tokens`` (mean per receipt) and ``f1``,
    the first being R1 (the highest resolution)."""
    r1 = levels[0]
    cheap = [lv for lv in levels[1:]
             if lv["visual_tokens"] <= r.claim3_token_fraction * r1["visual_tokens"]]  # fmt: skip
    losses = {lv["name"]: _points(r1["f1"], lv["f1"]) for lv in cheap}
    if not cheap:
        verdict = "inconclusive"
    elif min(losses.values()) <= r.claim3_max_loss:
        verdict = "supported"
    elif min(losses.values()) > r.claim3_falsify_loss:
        verdict = "falsified"
    else:
        verdict = "inconclusive"
    return {"claim": "3", "verdict": verdict, "r1": r1["name"],
            "levels_at_or_below_token_fraction": list(losses), "loss_points": losses}  # fmt: skip


def serving_level(levels: list[dict], max_loss_points: float) -> dict:
    """Rule fixed before C15 ran: serve at the level with the fewest visual tokens whose
    F-JSON F1 is within ``max_loss_points`` (claim 3's 2 points) of R1."""
    r1 = levels[0]
    ok = [lv for lv in levels if _points(r1["f1"], lv["f1"]) <= max_loss_points]
    return min(ok, key=lambda lv: lv["visual_tokens"])


def ablation_verdict(f1: float, baseline_f1: float, ci_lo: float, ci_hi: float,
                     seed_range_points: float) -> dict:  # fmt: skip
    """Reading rule for the C18 ablations, fixed before they run.

    An ablation differs from its baseline (F-JSON with the same seed, evaluated at the
    same resolution) only if both hold: the paired 95% interval of F1(ablation) -
    F1(baseline) excludes zero, and the gap is larger than the three-seed F-JSON range,
    i.e. bigger than what changing the seed alone produces (REFERENCE 6.4). Anything else
    is "no measurable difference".
    """
    diff = _points(f1, baseline_f1)
    if ci_lo > 0 and diff > seed_range_points:
        verdict = "better"
    elif ci_hi < 0 and -diff > seed_range_points:
        verdict = "worse"
    else:
        verdict = "no measurable difference"
    return {"verdict": verdict, "diff_points": diff, "ci": [ci_lo, ci_hi],
            "seed_range_points": seed_range_points}  # fmt: skip


def data_needed(curve: dict[int, float], full_f1: float, max_loss_points: float) -> int | None:
    """Smallest training-set size whose F1 is within ``max_loss_points`` of the model
    trained on all receipts (A5); None if no size gets there."""
    ok = [n for n, f in sorted(curve.items()) if _points(full_f1, f) <= max_loss_points]
    return ok[0] if ok else None


def claim4(recall: float, precision: float, r: DecisionRulesCfg) -> dict:
    """Rules catch wrong extractions: needs_review recall >= 50% at precision >= 70% for
    F-JSON on CORD test; falsified if precision is below 50%."""
    if recall >= r.claim4_min_recall and precision >= r.claim4_min_precision:
        verdict = "supported"
    elif precision < r.claim4_falsify_precision:
        verdict = "falsified"
    else:
        verdict = "inconclusive"
    return {"claim": "4", "verdict": verdict, "recall": recall, "precision": precision,
            "supported_if": f"recall >= {r.claim4_min_recall} and precision >= "
                            f"{r.claim4_min_precision}",
            "falsified_if": f"precision < {r.claim4_falsify_precision}"}  # fmt: skip
