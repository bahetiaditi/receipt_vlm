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
