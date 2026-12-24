"""C18: ablation plans, nested training subsets, the reading rule, and the part runner."""

from __future__ import annotations

import json
import shutil

import pytest

from rvlm.config import load_config
from rvlm.eval.claims import ablation_verdict, data_needed
from rvlm.train import ablations
from rvlm.train.experiment import training_subset

CFG = load_config()
RESULTS = CFG.resolve(CFG.paths.results_dir)


class R:
    def __init__(self, rid):
        self.receipt_id = rid


def test_training_subsets_are_nested_fixed_and_order_free():
    recs = [R(f"cord_train_{i:04d}") for i in range(800)]
    ids = {n: [r.receipt_id for r in training_subset(recs, n)] for n in (100, 200, 400)}
    assert len(set(ids[100])) == 100 and ids[200][:100] == ids[100] and ids[400][:200] == ids[200]
    # not just the first files of the split
    assert sum(int(i[-4:]) < 100 for i in ids[100]) < 30
    assert [r.receipt_id for r in training_subset(list(reversed(recs)), 100)] == ids[100]
    assert len(training_subset(recs, None)) == 800 and len(training_subset(recs, 900)) == 800


def test_ablation_plans():
    a = {x.plan.tag: x for p in "ab" for x in ablations.ablations(CFG, p)}
    assert list(a) == ["a5_n100", "a5_n200", "a5_n400", "a4_fp16", "a1_r4"]
    assert all(x.plan.seed == 1 and x.plan.fmt == "json" for x in a.values())
    assert [a[f"a5_n{n}"].plan.n_train for n in (100, 200, 400)] == [100, 200, 400]
    assert a["a4_fp16"].plan.quantized is False and a["a4_fp16"].plan.max_pixels is None
    assert a["a1_r4"].plan.max_pixels == CFG.vision.serving_max_pixels == 441344
    assert a["a1_r4"].plan.quantized is True
    assert a["a1_r4"].baseline == ("c15", "f_json_r4")
    assert a["a4_fp16"].baseline == a["a5_n100"].baseline == ("c13", "f_json_s1")


def test_baselines_are_the_seed_1_model():
    s1 = json.loads((RESULTS / "c13" / "f_json_s1.json").read_text())
    r4 = json.loads((RESULTS / "c15" / "f_json_r4.json").read_text())
    assert s1["seed"] == 1 and s1["f1"] == 0.8954
    assert r4["max_pixels"] == 441344 and r4["f1"] == 0.8874
    assert ablations.seed_range_points(RESULTS) == 1.64


def test_reading_rule():
    # gap must exceed the seed range AND the interval must exclude zero
    assert ablation_verdict(0.87, 0.8954, -0.04, -0.01, 1.64)["verdict"] == "worse"
    assert ablation_verdict(0.885, 0.8954, -0.03, -0.001, 1.64)["verdict"] == (
        "no measurable difference"
    )  # 1.04 points: within seed noise
    assert ablation_verdict(0.87, 0.8954, -0.05, 0.002, 1.64)["verdict"] == (
        "no measurable difference"
    )  # interval includes zero
    v = ablation_verdict(0.92, 0.8954, 0.01, 0.04, 1.64)
    assert v["verdict"] == "better" and v["diff_points"] == 2.46


def test_data_needed():
    curve = {100: 0.80, 200: 0.86, 400: 0.88, 800: 0.8954}
    assert data_needed(curve, 0.8954, 2.0) == 400
    assert data_needed(curve, 0.8954, 4.0) == 200
    assert data_needed({100: 0.5, 800: 0.8954}, 0.8954, 0.0) == 800


@pytest.fixture()
def res(tmp_path):
    for d in ("c11", "c13", "c15"):
        shutil.copytree(RESULTS / d, tmp_path / d,
                        ignore=shutil.ignore_patterns("*.log"))  # fmt: skip
    return tmp_path


def fake_runner(fail_first_at_mb2=(), calls=None):
    calls = [] if calls is None else calls

    def run(cfg, plan, train, val, out_dir, adapter_root, log=print):
        mb = cfg.training.micro_batch_size
        calls.append((plan.tag, mb))
        if plan.tag in fail_first_at_mb2 and mb == 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.2 GiB")
        out_dir.mkdir(parents=True, exist_ok=True)
        src = ("c15", "f_json_r4") if plan.tag == "a1_r4" else ("c13", "f_json_s1")
        base = out_dir.parent / src[0]
        shutil.copy(base / f"preds_{src[1]}.jsonl", out_dir / f"preds_{plan.tag}.jsonl")
        shutil.copy(base / f"{src[1]}.json", out_dir / f"{plan.tag}.json")
        tl = {
            "train_s": 600.0,
            "peak_gib": 12.1,
            "n_train": plan.n_train or 800,
            "train_base": "fp16" if not plan.quantized else "4-bit NF4",
            "max_pixels": plan.max_pixels or 1247232,
            "eval_loss_by_epoch": [[3.0, 0.05]],
        }
        return {"train_log": tl, "summary": {}, "adapter_dir": ""}

    return run, calls


def test_run_part_b_retries_oom_at_micro_batch_1(res):
    run, calls = fake_runner(fail_first_at_mb2=("a4_fp16",))
    lines = []
    s = ablations.run_part(CFG, "b", [], [], res, res / "ad", log=lines.append, runner=run)
    assert calls == [("a4_fp16", 2), ("a4_fp16", 1), ("a1_r4", 2)]
    assert s["retried_at_micro_batch_1"] == ["a4_fp16"]
    assert [c["verdict"] for c in s["comparisons"]] == ["no measurable difference"] * 2
    assert (
        s["comparisons"][0]["diff_points"] == 0.0 and s["comparisons"][1]["baseline_f1"] == 0.8874
    )
    assert (res / "c18" / "summary_b.json").exists()
    ablations.report(s, log=lines.append)
    assert any("A4 a4_fp16" in ln for ln in lines)


def test_run_part_a_curve_and_other_errors_propagate(res):
    run, _ = fake_runner()
    s = ablations.run_part(CFG, "a", [], [], res, res / "ad", log=lambda *a: None, runner=run)
    assert s["a5"]["curve"] == {100: 0.8954, 200: 0.8954, 400: 0.8954, 800: 0.8954}
    assert s["a5"]["smallest_within_tolerance"] == 100

    def broken(*a, **k):
        raise ValueError("bad data")

    with pytest.raises(ValueError):
        ablations.run_part(CFG, "a", [], [], res, res / "ad", log=lambda *a: None, runner=broken)


# ---- the experiment runner honours the new Plan fields (tiny model) --------------------


def test_experiment_fp16_and_resolution_flags(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from rvlm.testing import tiny_vlm
    from rvlm.testing.synthetic import make_receipt
    from rvlm.train import experiment
    from rvlm.vision.tokens import VisionSpec

    proc = tiny_vlm.processor()
    seen = {}

    def load(cfg, quantized=True):
        seen["quantized"] = quantized
        return tiny_vlm.model(proc.tokenizer), proc, 0.0

    applied = {}
    real_apply = experiment.apply_lora

    def apply(model, t, quantized=True):
        applied["quantized"] = quantized
        return real_apply(model, t, quantized=False)  # tiny model is never 4-bit

    monkeypatch.setattr(experiment, "load_base", load)
    monkeypatch.setattr(experiment, "apply_lora", apply)
    monkeypatch.setattr(experiment, "gpu_count", lambda: 0)
    small = VisionSpec(16, 2, 32 * 32 * 4, 256 * 256)
    cfg = CFG.model_copy(update={
        "training": CFG.training.model_copy(update={"gradient_checkpointing": False}),
        "inference": CFG.inference.model_copy(update={"max_new_tokens": 6}),
        "vision": CFG.vision.model_copy(update={"max_pixels": small.max_pixels,
                                                "min_pixels": small.min_pixels}),
    })  # fmt: skip

    class Rec:
        def __init__(self, seed, split):
            r = make_receipt(seed)
            self.receipt_id, self.label, self._img = f"cord_{split}_{seed:04d}", r.label, r.image

        def image(self):
            return self._img

    plan = experiment.Plan("json", 1, "a_t", n_train=3, sanity_n=1, epochs=1, quantized=False,
                           max_pixels=128 * 128)  # fmt: skip
    out = experiment.run(cfg, plan, [Rec(s, "train") for s in range(6)],
                         [Rec(s, "validation") for s in range(10, 12)], tmp_path / "r",
                         tmp_path / "a", log=lambda *a: None, use_cpu=True)  # fmt: skip
    tl, s = out["train_log"], out["summary"]
    assert seen == {"quantized": False} and applied == {"quantized": False}
    assert tl["train_base"] == "fp16" and tl["max_pixels"] == 128 * 128 and tl["n_train"] == 3
    assert len(tl["train_ids_sha"]) == 16 and "fp16" in s["backend"]
