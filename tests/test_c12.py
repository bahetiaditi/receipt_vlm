"""C12: the claim 2 verdicts follow the locked thresholds exactly."""

import pytest

from rvlm.config import load_config
from rvlm.eval.claims import claim2a, claim2b

R = load_config().decision_rules


@pytest.mark.parametrize("json_f1,toon_f1,verdict", [
    (0.80, 0.77, "supported"),     # 3.0 points: at the bar
    (0.80, 0.79, "falsified"),     # 1.0 point: no gap
    (0.80, 0.81, "falsified"),     # TOON slightly better: no gap either
    (0.80, 0.78, "inconclusive"),  # 2.0 points: between the columns
    (0.4777, 0.4578, "inconclusive"),  # C7.1 validation numbers
])  # fmt: skip
def test_claim2a(json_f1, toon_f1, verdict):
    assert claim2a(json_f1, toon_f1, R)["verdict"] == verdict


@pytest.mark.parametrize("fj,ft,jt,tt,verdict,acc,tok", [
    (0.90, 0.89, 100, 70, "supported", "met", "met"),
    (0.90, 0.89, 100, 104, "falsified", "met", "failed"),       # C5: TOON labels are longer
    (0.90, 0.86, 100, 70, "falsified", "failed", "met"),        # 4 points below
    (0.90, 0.88, 100, 80, "inconclusive", "between", "between"),
    (0.90, 0.91, 100, 75, "supported", "met", "met"),           # TOON better is within the gap
])  # fmt: skip
def test_claim2b(fj, ft, jt, tt, verdict, acc, tok):
    out = claim2b(fj, ft, jt, tt, R)
    assert (out["verdict"], out["accuracy_criterion"], out["token_criterion"]) == (
        verdict,
        acc,
        tok,
    )
