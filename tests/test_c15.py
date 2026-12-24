"""C15: claim 3 and the serving-resolution rule follow the locked thresholds."""

from rvlm.config import load_config
from rvlm.eval.claims import claim3, serving_level

CFG = load_config()
R = CFG.decision_rules


def lv(name, tokens, f1):
    return {"name": name, "visual_tokens": tokens, "f1": f1}


def test_claim3_supported_when_a_half_token_level_loses_at_most_two_points():
    levels = [lv("R1", 1000, 0.90), lv("R2", 800, 0.90), lv("R3", 500, 0.885),
              lv("R4", 300, 0.85)]  # fmt: skip
    out = claim3(levels, R)
    assert out["verdict"] == "supported"
    assert out["levels_at_or_below_token_fraction"] == ["R3", "R4"]  # R2 is above 50%
    assert out["loss_points"] == {"R3": 1.5, "R4": 5.0}


def test_claim3_falsified_and_inconclusive():
    assert claim3([lv("R1", 1000, 0.9), lv("R4", 400, 0.84)], R)["verdict"] == "falsified"
    assert claim3([lv("R1", 1000, 0.9), lv("R4", 400, 0.86)], R)["verdict"] == "inconclusive"
    assert claim3([lv("R1", 1000, 0.9), lv("R2", 900, 0.9)], R)["verdict"] == "inconclusive"


def test_serving_level_is_the_cheapest_within_the_loss_bar():
    levels = [lv("R1", 1000, 0.90), lv("R2", 800, 0.905), lv("R3", 500, 0.881),
              lv("R4", 300, 0.879)]  # fmt: skip
    assert serving_level(levels, R.claim3_max_loss)["name"] == "R3"
    assert serving_level(levels[:1], R.claim3_max_loss)["name"] == "R1"


def test_sweep_levels_descend_and_the_training_cap_is_one_of_them():
    v = CFG.vision
    assert v.sweep_levels == sorted(v.sweep_levels, reverse=True)
    assert v.max_pixels in v.sweep_levels
