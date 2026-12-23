"""LoRA on the language model only; the vision encoder and merger stay frozen.

Target modules are given as a regex anchored on ``language_model`` so that a projection
with the same short name in the vision tower can never be adapted by accident, and
``trainable_report`` checks the result rather than trusting the pattern.
"""

from __future__ import annotations

import re

from rvlm.config import TrainingCfg


def target_regex(modules: list[str]) -> str:
    names = "|".join(re.escape(m) for m in modules)
    return rf".*\.language_model\..*\.({names})$"


def lora_config(t: TrainingCfg):
    from peft import LoraConfig

    return LoraConfig(r=t.lora_r, lora_alpha=t.lora_alpha, lora_dropout=t.lora_dropout,
                      target_modules=target_regex(t.target_modules), bias="none",
                      task_type="CAUSAL_LM")  # fmt: skip


def trainable_report(model) -> dict:
    total = trainable = vision = 0
    for name, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            vision += p.numel() if ".visual." in name else 0
    lora_mods = sorted({n.split(".lora_A")[0].rsplit(".", 1)[-1] for n, _ in
                        model.named_parameters() if ".lora_A" in n})  # fmt: skip
    return {"trainable": trainable, "total": total, "trainable_share": round(trainable / total, 5),
            "vision_trainable": vision, "lora_modules": lora_mods}  # fmt: skip


def apply_lora(model, t: TrainingCfg, quantized: bool = True):
    """Return (peft model, report). Raises if anything in the vision tower would train."""
    from peft import get_peft_model, prepare_model_for_kbit_training

    gc_kwargs = {"use_reentrant": False}
    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=t.gradient_checkpointing,
            gradient_checkpointing_kwargs=gc_kwargs)  # fmt: skip
    elif t.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        model.enable_input_require_grads()
    model = get_peft_model(model, lora_config(t))
    report = trainable_report(model)
    if report["vision_trainable"]:
        raise RuntimeError(f"{report['vision_trainable']} vision parameters are trainable")
    if sorted(report["lora_modules"]) != sorted(t.target_modules):
        raise RuntimeError(f"LoRA landed on {report['lora_modules']}, wanted {t.target_modules}")
    return model, report
