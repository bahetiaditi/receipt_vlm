"""C10: training examples, label masking, LoRA targeting and one optimisation step.

Torch-dependent tests run where torch is installed (Kaggle, or a local training env);
they use a tiny random Qwen3-VL built from transformers' real classes.
"""

import json
import math

import pytest

from rvlm.config import load_config
from rvlm.formats.codecs import JsonCodec, ToonCodec
from rvlm.infer.prompts import load_prompt
from rvlm.testing.synthetic import make_receipt
from rvlm.vision.tokens import VisionSpec

CFG = load_config()
SMALL = VisionSpec(patch_size=16, merge_size=2, min_pixels=32 * 32 * 4, max_pixels=256 * 256)


class Rec:
    def __init__(self, seed):
        r = make_receipt(seed)
        self.receipt_id, self.label, self._img = r.receipt_id, r.label, r.image

    def image(self):
        return self._img


def test_training_prompts_are_one_line_and_name_their_format():
    for fmt in ("json", "toon"):
        text, _ = load_prompt(getattr(CFG.training, f"prompt_{fmt}"))
        assert "\n" not in text.strip() and fmt.upper() in text and len(text) < 80


def test_examples_resize_like_inference_and_encode_the_canonical_label():
    from rvlm.infer.backends import fit_image
    from rvlm.train.data import build_examples

    recs = [Rec(s) for s in range(3)]
    for codec in (JsonCodec(), ToonCodec("comma", "pad")):
        exs = build_examples(recs, codec, "P", SMALL)
        for ex, r in zip(exs, recs, strict=True):
            assert ex.image.size == fit_image(r.image(), SMALL).size
            assert codec.decode(ex.target).receipt == r.label


def test_lora_targets_only_language_model_projections():
    from rvlm.train.lora import target_regex

    rx = __import__("re").compile(target_regex(CFG.training.target_modules))
    assert rx.match("base_model.model.model.language_model.layers.3.self_attn.q_proj")
    assert rx.match("model.language_model.layers.0.mlp.down_proj")
    assert not rx.match("model.visual.blocks.0.attn.qkv")
    assert not rx.match("model.visual.blocks.0.attn.proj")
    assert not rx.match("model.visual.merger.linear_fc1")
    assert not rx.match("model.language_model.layers.0.self_attn.q_proj.lora_A")


# ---- with torch: the tiny real-class Qwen3-VL ----------------------------------------


@pytest.fixture(scope="module")
def tiny():
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from rvlm.testing import tiny_vlm

    proc = tiny_vlm.processor()
    return proc, tiny_vlm.model(proc.tokenizer)


def _examples(n=3, codec=None):
    from rvlm.train.data import build_examples

    return build_examples([Rec(s) for s in range(n)], codec or JsonCodec(), "Extract as JSON.",
                          SMALL)  # fmt: skip


def test_only_the_answer_and_end_of_turn_carry_labels(tiny):
    from rvlm.train.collate import END_OF_TURN, IGNORE, Collator, chat_prefix, labelled_text

    proc, _ = tiny
    exs = _examples(3)
    batch = Collator(proc)(exs)
    tok = proc.tokenizer
    for i, ex in enumerate(exs):
        assert labelled_text(tok, batch, i) == ex.target + END_OF_TURN
        labels, ids, mask = batch["labels"][i], batch["input_ids"][i], batch["attention_mask"][i]
        # Every labelled token is a real token equal to its input id ...
        assert bool(((labels == ids) | (labels == IGNORE)).all())
        assert bool((labels[mask == 0] == IGNORE).all())
        # ... no image placeholder or prompt token is labelled ...
        assert not bool((labels == proc.image_token_id).any())
        n_prefix = len(tok(chat_prefix(proc, ex.prompt), add_special_tokens=False)["input_ids"])
        assert bool((labels[:n_prefix] == IGNORE).all())
        # ... and padding is on the right, after the answer.
        assert int(mask[: int(mask.sum())].min()) == 1
    assert batch["pixel_values"].shape[0] > 0 and batch["image_grid_thw"].shape == (3, 3)


def test_prefix_is_the_inference_prompt(tiny):
    from rvlm.train.collate import chat_prefix

    proc, _ = tiny
    pre = chat_prefix(proc, "Extract as JSON.")
    assert pre.endswith("<|im_start|>assistant\n") and "<|image_pad|>" in pre


def test_a_tokenizer_that_merges_across_the_boundary_is_caught(tiny):
    from rvlm.train.collate import Collator

    proc, _ = tiny

    class Merging(Collator):
        def answer_ids(self, target):  # pretend the answer tokenizes differently alone
            return [7] + super().answer_ids(target)[1:]

    with pytest.raises(ValueError, match="prompt boundary"):
        Merging(proc)(_examples(1))


def test_lora_trains_only_language_model_and_one_step_lowers_the_loss(tiny):
    import torch

    from rvlm.train.collate import Collator
    from rvlm.train.lora import apply_lora

    proc, base = tiny
    t = CFG.training.model_copy(update={"gradient_checkpointing": False})
    model, report = apply_lora(base, t, quantized=False)
    assert report["vision_trainable"] == 0
    assert report["lora_modules"] == sorted(t.target_modules)
    assert 0 < report["trainable_share"] < 0.5
    batch = Collator(proc)(_examples(2))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    losses = []
    for _ in range(8):
        out = model(**batch)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(out.loss.item())
    assert all(math.isfinite(x) for x in losses) and losses[-1] < losses[0]
    frozen = [n for n, p in model.named_parameters() if ".visual." in n and p.requires_grad]
    assert frozen == []


def test_trainer_loop_and_generation_run_end_to_end(tiny, tmp_path):
    from rvlm.testing import tiny_vlm
    from rvlm.train.collate import Collator
    from rvlm.train.loop import generate, train, training_args
    from rvlm.train.lora import apply_lora

    proc, _ = tiny
    t = CFG.training.model_copy(update={"gradient_checkpointing": False})
    model, _ = apply_lora(tiny_vlm.model(proc.tokenizer, seed=1), t, quantized=False)
    exs = _examples(2)
    args = training_args(t, tmp_path, seed=0, max_steps=3, micro_batch=1, accumulation=1,
                         learning_rate=1e-3, logging_steps=1, fp16=False,
                         optim="adamw_torch", use_cpu=True)  # fmt: skip
    log = train(model, Collator(proc), exs, args)
    losses = [e["loss"] for e in log if "loss" in e]
    assert len(losses) == 3 and all(math.isfinite(x) for x in losses)
    texts = generate(model, proc, exs, max_new_tokens=5, batch_size=2)
    assert len(texts) == 2 and all(isinstance(x, str) for x in texts)
    assert json.dumps(args.to_dict()["warmup_steps"]) == json.dumps(t.warmup_ratio)
