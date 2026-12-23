from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rvlm.config import DEFAULT_CONFIG, MissingSettingError, load_config, require


def _raw() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))


def _write(tmp_path: Path, raw: dict) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def test_default_config_loads():
    cfg = load_config()
    assert cfg.model.base_id == "Qwen/Qwen3-VL-2B-Instruct"
    assert cfg.training.compute_dtype == "float16"  # T4 has no bf16
    assert cfg.training.grad_accum_steps == 8  # micro-batch 2 since C10


def test_unknown_key_is_rejected(tmp_path):
    raw = _raw()
    raw["training"]["lora_rank"] = 8  # typo for lora_r
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, raw))


def test_missing_key_is_rejected(tmp_path):
    raw = _raw()
    del raw["model"]["base_id"]
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, raw))


def test_batch_sizes_must_divide(tmp_path):
    raw = _raw()
    raw["training"]["micro_batch_size"] = 3
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, raw))


def test_sweep_levels_must_be_five_descending(tmp_path):
    raw = _raw()
    raw["vision"]["sweep_levels"] = [100, 200, 300, 400, 500]
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, raw))
    raw["vision"]["sweep_levels"] = [500, 400, 300, 200, 100]
    assert load_config(_write(tmp_path, raw)).vision.sweep_levels[0] == 500


def test_overlapping_decision_thresholds_are_rejected(tmp_path):
    raw = _raw()
    raw["decision_rules"]["claim3_falsify_loss"] = 1.0  # below claim3_max_loss = 2.0
    with pytest.raises(ValidationError, match="claim3"):
        load_config(_write(tmp_path, raw))


# Pre-registered thresholds from REFERENCE Section 9.3. If this test fails, a
# decision rule was changed; that must be a deliberate, logged decision made
# before any test-set run, never after seeing results.
PREREGISTERED = {
    "claim1_min_gain_vs_zeroshot": 5.0,
    "claim1_min_gain_vs_ocr": 3.0,
    "claim1_falsify_below": 2.0,
    "claim2a_min_zeroshot_gap": 3.0,
    "claim2a_no_gap_within": 1.0,
    "claim2b_max_gap": 1.5,
    "claim2b_min_token_saving": 0.25,
    "claim2b_falsify_gap": 3.0,
    "claim2b_falsify_saving": 0.15,
    "claim3_token_fraction": 0.50,
    "claim3_max_loss": 2.0,
    "claim3_falsify_loss": 5.0,
    "claim4_min_recall": 0.50,
    "claim4_min_precision": 0.70,
    "claim4_falsify_precision": 0.50,
}


def test_decision_rules_are_locked():
    assert load_config().decision_rules.model_dump() == PREREGISTERED


def test_unmeasured_settings_fail_loudly():
    cfg = load_config()
    with pytest.raises(MissingSettingError, match="C17"):
        require(cfg.rules.tolerance, "rules.tolerance", "C17")
    assert require(cfg.training.lora_r, "training.lora_r", "C1") == 16


def test_paths_resolve_inside_repo():
    cfg = load_config()
    results = cfg.resolve(cfg.paths.results_dir)
    assert results.parent == DEFAULT_CONFIG.parent.parent


def test_values_measured_in_c3_are_pinned():
    cfg = load_config()
    assert cfg.data.cord.revision == "7f0115a4b758a71d6473b8d085751692da2fef98"
    assert cfg.vision.max_pixels in cfg.vision.sweep_levels
    assert cfg.vision.spec().max_pixels == cfg.vision.max_pixels
    assert cfg.vision.spec(cfg.vision.default_max_pixels).max_pixels == 16777216


def test_toon_settings_pinned_from_c5():
    cfg = load_config()
    assert (cfg.formats.toon_delimiter, cfg.formats.toon_nonuniform) == ("comma", "pad")


def test_inference_budget_fits_the_context():
    cfg = load_config()
    inf = cfg.inference
    visual = cfg.vision.max_pixels // (32 * 32)
    assert visual + 600 + inf.max_new_tokens <= inf.max_model_len
