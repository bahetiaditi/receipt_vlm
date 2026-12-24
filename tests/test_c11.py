"""C11: one experiment end to end (train, save adapter, sanity, evaluate) on the tiny model."""

import json

import pytest

from rvlm.config import load_config
from rvlm.formats.codecs import JsonCodec
from rvlm.infer import vllm_server
from rvlm.infer.report import report_from_texts
from rvlm.testing.synthetic import make_receipt
from rvlm.vision.tokens import VisionSpec

CFG = load_config()


def test_micro_batch_is_the_c10_measurement():
    t = CFG.training
    assert (t.micro_batch_size, t.effective_batch_size // t.micro_batch_size) == (2, 8)


def test_lora_serving_flags():
    cmd = vllm_server.serve_command("/e/bin/vllm", "Qwen/Qwen3-VL-2B-Instruct", 8000, "half",
                                    4096, 0.85, lora={"f_json_s0": "/a/f_json_s0"},
                                    max_lora_rank=16)  # fmt: skip
    assert "--enable-lora" in cmd
    assert cmd[cmd.index("--max-lora-rank") + 1] == "16"
    assert cmd[cmd.index("--lora-modules") + 1] == "f_json_s0=/a/f_json_s0"
    assert "--enable-lora" not in vllm_server.serve_command("/e/bin/vllm", "m", 1, "half", 1, 0.5)


def test_report_from_texts_scores_like_the_runner():
    rs = [make_receipt(s) for s in range(3)]
    golds = {r.receipt_id: r.label for r in rs}
    texts = [JsonCodec().encode(r.label) for r in rs[:2]] + ["not json"]
    rep = report_from_texts([r.receipt_id for r in rs], texts, golds, JsonCodec(), 0.5,
                            output_tokens=[10, 20, 30])  # fmt: skip
    assert [p.score.exact for p in rep.predictions] == [True, True, False]
    assert rep.metrics["parse_failure_rate"] == round(1 / 3, 4)
    assert rep.metrics["mean_output_tokens"] == 20.0 and rep.generated == 3


# ---- the whole experiment on the tiny real-class model ---------------------------------


class Rec:
    def __init__(self, seed, split):
        r = make_receipt(seed)
        self.receipt_id = f"cord_{split}_{seed:04d}"
        self.label, self._img = r.label, r.image

    def image(self):
        return self._img


@pytest.fixture()
def tiny_cfg(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from rvlm.testing import tiny_vlm
    from rvlm.train import experiment

    proc = tiny_vlm.processor()
    monkeypatch.setattr(experiment, "load_base",
                        lambda cfg, **kw: (tiny_vlm.model(proc.tokenizer), proc, 0.0))  # fmt: skip
    small = VisionSpec(16, 2, 32 * 32 * 4, 256 * 256)
    vision = CFG.vision.model_copy(update={"max_pixels": small.max_pixels,
                                           "min_pixels": small.min_pixels})  # fmt: skip
    cfg = CFG.model_copy(update={
        "training": CFG.training.model_copy(update={"gradient_checkpointing": False}),
        "inference": CFG.inference.model_copy(update={"max_new_tokens": 6}),
        "vision": vision,
    })  # fmt: skip
    return cfg, experiment


def _run(cfg, experiment, tmp_path, use_cpu=True, **plan_kw):
    plan = experiment.Plan(fmt="json", seed=0, tag="f_json_t", n_train=4, sanity_n=2, epochs=1,
                           **plan_kw)  # fmt: skip
    train = [Rec(s, "train") for s in range(6)]
    val = [Rec(s, "validation") for s in range(10, 13)]
    return experiment.run(cfg, plan, train, val, tmp_path / "res", tmp_path / "adapters",
                          log=lambda *a: None, use_cpu=use_cpu)  # fmt: skip


def test_experiment_without_vllm_trains_saves_and_scores_in_process(tiny_cfg, tmp_path,
                                                                    monkeypatch):  # fmt: skip
    cfg, experiment = tiny_cfg
    monkeypatch.setattr(experiment, "gpu_count", lambda: 0)
    out = _run(cfg, experiment, tmp_path)
    s, tl = out["summary"], out["train_log"]
    assert s["receipts"] == 3 and "in process" in s["backend"] and s["seed"] == 0
    assert tl["n_train"] == 4 and tl["micro_batch"] == 2 and tl["accumulation"] == 8
    assert tl["eval_loss_by_epoch"] and tl["lora"]["vision_trainable"] == 0
    adapter = tmp_path / "adapters" / "f_json_t"
    assert (adapter / "adapter_model.safetensors").exists()
    conf = json.loads((adapter / "adapter_config.json").read_text())
    assert conf["r"] == cfg.training.lora_r and "language_model" in conf["target_modules"]
    assert (tmp_path / "res" / "preds_f_json_t.jsonl").exists()
    assert (tmp_path / "res" / "train_log_f_json_t.json").exists()


def test_experiment_uses_vllm_when_it_works_and_falls_back_when_not(tiny_cfg, tmp_path,
                                                                    monkeypatch):  # fmt: skip
    cfg, experiment = tiny_cfg
    monkeypatch.setattr(experiment, "gpu_count", lambda: 2)
    calls = []

    def fake_vllm(
        cfg_, plan, records, codec, prompt, adapter_dir, sha, out_dir, gpu, log, spec=None
    ):
        calls.append((plan.tag, gpu, (adapter_dir / "adapter_config.json").exists(), sha))
        golds = {r.receipt_id: r.label for r in records}
        texts = [codec.encode(r.label) for r in records]
        return report_from_texts([r.receipt_id for r in records], texts, golds, codec, 0.5)

    monkeypatch.setattr(experiment, "_vllm_eval", fake_vllm)
    out = _run(cfg, experiment, tmp_path / "a")
    assert calls and calls[0][:3] == ("f_json_t", "1", True) and len(calls[0][3]) == 16
    assert out["summary"]["f1"] == 1.0 and "vllm" in out["summary"]["backend"]
    assert out["train_log"]["sanity_4bit"]["same_receipts_f1_eval_backend"] == 1.0

    monkeypatch.setattr(experiment, "_vllm_eval", lambda *a, **k: None)
    out = _run(cfg, experiment, tmp_path / "b")
    assert "in process" in out["summary"]["backend"]
