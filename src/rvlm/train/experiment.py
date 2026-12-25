"""One fine-tuning experiment end to end: train an adapter, save it, evaluate it.

Used by C11 (F-JSON seed 0), C12 (F-TOON), C13 (more seeds) and the C18 ablations (fewer
training receipts, fp16 LoRA, training resolution), so every run is trained and scored
the same way:

1. Train QLoRA (4-bit NF4 base, LoRA on the language model) on the training split with
   the format's one-line instruction; validation loss after every epoch; a fixed number
   of epochs (no checkpoint picking on validation F1).
2. Save the PEFT adapter (a few tens of MB) and its SHA-256.
3. Sanity check: greedy generation with the trained 4-bit model in this process on the
   first validation receipts.
4. Evaluate all validation receipts through vLLM with the adapter on the fp16 base, the
   way the model will be served (OpenAI-compatible server on the second T4). If vLLM
   cannot load the adapter, fall back to in-process 4-bit generation for all receipts
   and say so in the results.

Comparing 3 and 4 on the same receipts shows what serving the adapter on the fp16 base
(instead of the NF4 base it was trained on) changes.
"""

from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from rvlm.config import Config
from rvlm.formats.codecs import codec_from_config
from rvlm.infer.prompts import load_prompt
from rvlm.infer.report import report_from_texts, save_run
from rvlm.train.collate import Collator
from rvlm.train.data import build_examples
from rvlm.train.loop import generate, train, training_args
from rvlm.train.lora import apply_lora


@dataclass
class Plan:
    fmt: str  # "json" or "toon"
    seed: int
    tag: str  # served adapter name and results name stem, e.g. "f_json_s0"
    n_train: int | None = None  # None = the whole training split (A5 uses fewer)
    sanity_n: int = 20
    epochs: float | None = None  # None = config max_epochs
    extra: dict = field(default_factory=dict)
    quantized: bool = True  # False = plain LoRA on the fp16 base (A4)
    max_pixels: int | None = None  # training and evaluation cap; None = vision.max_pixels (A1)
    dataset: str = "cord"  # "sroie": four-field labels, SroieJsonCodec, data.sroie prompt


def codec_and_prompt(cfg: Config, plan: Plan):
    """(codec, prompt name) for a plan: CORD by format, SROIE (C18.2) JSON only."""
    if plan.dataset == "sroie":
        from rvlm.formats.codecs import SroieJsonCodec

        if plan.fmt != "json":
            raise ValueError("SROIE runs are JSON only")
        return SroieJsonCodec(), cfg.data.sroie.prompt_train
    if plan.dataset != "cord":
        raise ValueError(f"unknown dataset {plan.dataset!r}")
    return codec_from_config(plan.fmt, cfg.formats), getattr(cfg.training, f"prompt_{plan.fmt}")


SUBSET_SEED = 0  # fixed, so A5's subsets are the same in every run and nested


def training_subset(records: list, n: int | None) -> list:
    """The first ``n`` receipts of one fixed shuffle of the training split.

    Taking a prefix of the same shuffle makes the A5 subsets nested (the 100 are inside
    the 200, which are inside the 400), so the learning curve measures adding data, not
    swapping it. The split's own order is by file and would bias a plain prefix."""
    if not n or n >= len(records):
        return list(records)
    import random

    order = sorted(records, key=lambda r: r.receipt_id)
    random.Random(SUBSET_SEED).shuffle(order)
    return order[:n]


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 0
    return sum(line.startswith("GPU ") for line in out.splitlines())


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def load_base(cfg: Config, quantized: bool = True):
    from rvlm.infer.load import load_model

    return load_model(cfg, quantized=quantized)


def _vllm_eval(cfg: Config, plan: Plan, records, codec, prompt, adapter_dir: Path,
               adapter_sha: str, out_dir: Path, gpu: str, log=print, spec=None):  # fmt: skip
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend
    from rvlm.infer.cache import PredictionCache
    from rvlm.infer.runner import run_condition

    inf = cfg.inference
    log_path = out_dir / f"vllm_server_{plan.tag}.log"
    t0 = time.perf_counter()
    proc = vllm_server.start(inf.vllm_env, cfg.model.base_id, inf.port, inf.dtype,
                             inf.max_model_len, inf.gpu_memory_utilization, gpu=gpu,
                             log_path=log_path, lora={plan.tag: str(adapter_dir)},
                             max_lora_rank=cfg.training.lora_r)  # fmt: skip
    try:
        backend = OpenAIServerBackend(f"http://127.0.0.1:{inf.port}", plan.tag,
                                      concurrency=inf.concurrency)  # fmt: skip
        ready = backend.wait_until_ready(timeout_s=1200) and proc.poll() is None
        log(f"vLLM with LoRA on GPU {gpu}: {'ready' if ready else 'FAILED'} after "
            f"{time.perf_counter() - t0:.0f} s")  # fmt: skip
        for line in vllm_server.log_facts(log_path):
            log("   log:", line)
        if not ready:
            return None
        rep = run_condition(records, backend, codec, prompt, spec or cfg.vision.spec(),
                            PredictionCache(cfg.resolve(inf.cache_file)),
                            f"{cfg.model.base_id}+{plan.tag}@{adapter_sha}", inf.max_new_tokens,
                            inf.chunk, cfg.eval.item_match_min_name_sim, log=log)  # fmt: skip
        if rep.metrics["parse_failure_rate"] == 1.0 and all(p.error for p in rep.predictions):
            log("every vLLM request failed:", rep.predictions[0].error)
            return None
        return rep
    finally:
        vllm_server.stop(proc)


def run(cfg: Config, plan: Plan, train_records, val_records, out_dir: Path, adapter_root: Path,
        log=print, use_cpu: bool = False) -> dict:  # fmt: skip
    """``use_cpu`` keeps everything on the CPU (tests with the tiny model on a GPU machine)."""
    import torch

    t = cfg.training
    out_dir.mkdir(parents=True, exist_ok=True)
    codec, prompt_name = codec_and_prompt(cfg, plan)
    prompt, prompt_hash = load_prompt(prompt_name)
    spec = cfg.vision.spec(plan.max_pixels)
    train_recs = training_subset(train_records, plan.n_train)
    train_ex = build_examples(train_recs, codec, prompt, spec)
    val_ex = build_examples(val_records, codec, prompt, spec)
    golds = {r.receipt_id: r.label for r in val_records}
    base = "4-bit NF4" if plan.quantized else "fp16"
    log(f"== {plan.tag}: {plan.fmt}, seed {plan.seed}, {len(train_ex)} train / {len(val_ex)} "
        f"val receipts, {base} base, max_pixels {spec.max_pixels}, prompt {prompt!r} "
        f"({prompt_hash})")  # fmt: skip

    model, processor, load_s = load_base(cfg, quantized=plan.quantized)
    model, lora_report = apply_lora(model, t, quantized=plan.quantized)
    collator = Collator(processor)
    cuda = torch.cuda.is_available() and not use_cpu
    args = training_args(t, adapter_root / "trainer" / plan.tag, seed=plan.seed,
                         epochs=plan.epochs, logging_steps=5, fp16=cuda,
                         optim=t.optimizer if cuda else "adamw_torch",
                         eval_each_epoch=True, use_cpu=use_cpu)  # fmt: skip
    steps = -(-len(train_ex) // (args.per_device_train_batch_size
                                  * args.gradient_accumulation_steps))  # fmt: skip
    log(f"micro-batch {args.per_device_train_batch_size} x accumulation "
        f"{args.gradient_accumulation_steps}; {steps} optimiser steps per epoch, "
        f"{args.num_train_epochs} epochs")  # fmt: skip
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    history = train(model, collator, train_ex, args, eval_examples=val_ex)
    train_s = time.perf_counter() - t0
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
    losses = [(e["step"], round(e["loss"], 4)) for e in history if "loss" in e]
    evals = [(round(e["epoch"], 2), round(e["eval_loss"], 4)) for e in history if "eval_loss" in e]
    log(f"trained in {train_s / 60:.1f} min, peak {peak} GiB; eval loss by epoch {evals}")

    adapter_dir = adapter_root / plan.tag
    model.save_pretrained(str(adapter_dir))
    adapter_file = adapter_dir / "adapter_model.safetensors"
    adapter_sha = file_sha(adapter_file)
    adapter_mb = round(adapter_file.stat().st_size / 2**20, 1)
    log(f"adapter saved: {adapter_dir} ({adapter_mb} MB, sha {adapter_sha})")

    # Sanity check with the trained model as it sits in memory (4-bit or fp16 base).
    n = min(plan.sanity_n, len(val_ex))
    counts: list = []
    t1 = time.perf_counter()
    texts = generate(model, processor, val_ex[:n], cfg.inference.max_new_tokens, batch_size=4,
                     counts=counts)  # fmt: skip
    sanity = report_from_texts([e.receipt_id for e in val_ex[:n]], texts, golds, codec,
                               cfg.eval.item_match_min_name_sim,
                               prompt_tokens=[c[0] for c in counts],
                               output_tokens=[c[1] for c in counts],
                               wall_s=time.perf_counter() - t1)  # fmt: skip
    log(f"{base} in-process sanity on {n} val receipts: F1 {sanity.metrics['micro']['f1']}, "
        f"parse failures {sanity.metrics['parse_failure_rate']} "
        f"({sanity.wall_s:.0f} s)")  # fmt: skip

    rep, backend_name = None, None
    if gpu_count() >= 2:
        rep = _vllm_eval(cfg, plan, val_records, codec, prompt, adapter_dir, adapter_sha, out_dir,
                         gpu="1", log=log, spec=spec)  # fmt: skip
        backend_name = f"vllm {cfg.inference.vllm_version} + LoRA on fp16 base"
    if rep is None:
        log(f"evaluating all validation receipts with the trained {base} model in process")
        counts = []
        t1 = time.perf_counter()
        texts = generate(model, processor, val_ex, cfg.inference.max_new_tokens, batch_size=4,
                         counts=counts)  # fmt: skip
        rep = report_from_texts([e.receipt_id for e in val_ex], texts, golds, codec,
                                cfg.eval.item_match_min_name_sim,
                                prompt_tokens=[c[0] for c in counts],
                                output_tokens=[c[1] for c in counts],
                                wall_s=time.perf_counter() - t1)  # fmt: skip
        backend_name = f"transformers {base} (in process; vLLM path unavailable)"

    meta = {"format": plan.fmt, "codec": codec.name, "prompt": prompt_name,
            "dataset": plan.dataset,
            "prompt_hash": prompt_hash, "split": "validation", "max_pixels": spec.max_pixels,
            "model": f"{cfg.model.base_id} + LoRA {plan.tag}", "adapter_sha": adapter_sha,
            "backend": backend_name, "decoder": "C7.1", "seed": plan.seed,
            "n_train": len(train_ex), "train_base": base} | plan.extra  # fmt: skip
    summary = save_run(rep, golds, out_dir, plan.tag, meta)
    same_ids = [p.receipt_id for p in sanity.predictions]
    full_f1 = {p.receipt_id: p.score.counts for p in rep.predictions}
    sub = [full_f1[i] for i in same_ids]
    tp, fp, fn = (sum(getattr(c, k) for c in sub) for k in ("tp", "fp", "fn"))
    sub_f1 = round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0
    train_log = {
        "tag": plan.tag, "format": plan.fmt, "seed": plan.seed, "n_train": len(train_ex),
        "train_base": base, "max_pixels": spec.max_pixels,
        "train_ids_sha": hashlib.sha256(",".join(r.receipt_id for r in train_recs)
                                        .encode()).hexdigest()[:16],
        "micro_batch": args.per_device_train_batch_size,
        "accumulation": args.gradient_accumulation_steps, "epochs": args.num_train_epochs,
        "steps_per_epoch": steps, "learning_rate": args.learning_rate,
        "base_load_s": round(load_s, 1), "train_s": round(train_s, 1), "peak_gib": peak,
        "losses": losses, "eval_loss_by_epoch": evals, "lora": lora_report,
        "adapter_sha": adapter_sha, "adapter_mb": adapter_mb,
        "sanity_4bit": {"n": n, "f1": sanity.metrics["micro"]["f1"],
                        "parse_failure_rate": sanity.metrics["parse_failure_rate"],
                        "same_receipts_f1_eval_backend": sub_f1},
        "eval_backend": backend_name, "eval_wall_s": rep.wall_s,
    }  # fmt: skip
    (out_dir / f"train_log_{plan.tag}.json").write_text(json.dumps(train_log, indent=1) + "\n")
    log(f"{plan.tag} on {len(val_ex)} val receipts ({backend_name}): F1 {summary['f1']}, "
        f"exact {summary['exact']}, parse failures {summary['parse_failure_rate']}, "
        f"{summary['mean_output_tokens']} output tokens; on the {n} sanity receipts the "
        f"eval backend scores {sub_f1} vs 4-bit {sanity.metrics['micro']['f1']}")  # fmt: skip

    del model
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return {"summary": summary, "train_log": train_log, "adapter_dir": str(adapter_dir)}
