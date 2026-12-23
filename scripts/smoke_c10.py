"""C10 (Kaggle, T4): overfit test for the QLoRA training pipeline, plus a micro-batch probe.

Pass criteria fixed before running (REFERENCE 6.3): on 10 training receipts, 100
optimisation steps (micro-batch 1, no accumulation) must bring the training loss below
0.05 with no NaN, and greedy generation must reproduce all 10 targets exactly (decoded
JSON equal to the canonical label). If it cannot memorise 10 receipts, the data pipeline
is broken and no real training run should start.

Also printed for review: the real Qwen3-VL chat prefix, the exact text that carries
labels for one receipt, the LoRA report (trainable share, nothing in the vision tower),
training speed and peak memory, and the largest micro-batch that fits on the longest
training receipts (REFERENCE 6.2 leaves it to this commit).

Run via notebooks/kaggle_driver.ipynb with SMOKE = "smoke_c10.py", NEED_VLLM = False,
NEED_OCR = False. Download /kaggle/working/results_c10.zip from the Output panel.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.eval.score import score_receipt
from rvlm.formats.codecs import JsonCodec
from rvlm.infer.prompts import load_prompt
from rvlm.train.collate import Collator, chat_prefix, labelled_text
from rvlm.train.data import build_examples
from rvlm.train.loop import generate, train, training_args
from rvlm.train.lora import apply_lora
from rvlm.vision.tokens import visual_tokens

N_RECEIPTS = 10
STEPS = 100
LOSS_BAR = 0.05
QUANTIZED = True  # 4-bit QLoRA, as in the real runs
PROBE = (1, 2, 4)


def load_base(cfg):
    from rvlm.infer.load import load_model

    model, processor, seconds = load_model(cfg)
    return model, processor, seconds


def pick(records: list, n: int) -> list:
    """n receipts spread evenly over the frozen train order (deterministic)."""
    step = len(records) // n
    return [records[i * step] for i in range(n)]


def probe_micro_batch(model, collator, examples, sizes) -> dict:
    import torch

    out: dict = {}
    if not torch.cuda.is_available():
        return {"skipped": "no CUDA"}
    for mb in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            batch = collator(examples[:mb]).to(model.device)
            model(**batch).loss.backward()
            out[mb] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        except torch.OutOfMemoryError:
            out[mb] = "OOM"
            break
        finally:
            model.zero_grad(set_to_none=True)
    return out


def main() -> int:
    # One T4: with two visible GPUs the Trainer would wrap the model in DataParallel.
    # Set before torch is first imported (rvlm.train imports torch only inside functions).
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    import torch

    cfg = load_config()
    t, c = cfg.training, cfg.data.cord
    cuda = torch.cuda.is_available()
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("train",))  # fmt: skip
    records = list(cord.iter_split("train", paths["train"]))
    chosen = pick(records, N_RECEIPTS)
    spec = cfg.vision.spec()
    prompt, h = load_prompt(t.prompt_json)
    codec = JsonCodec()
    examples = build_examples(chosen, codec, prompt, spec)
    out_dir = cfg.resolve(cfg.paths.results_dir) / "c10"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Overfit set: {[r.receipt_id for r in chosen]}")
    print(f"Prompt {t.prompt_json} ({h}): {prompt!r}")

    model, processor, load_s = load_base(cfg)
    collator = Collator(processor)
    prefix = chat_prefix(processor, prompt)
    sample = collator(examples[:1])
    n_lab = int((sample["labels"] != -100).sum())
    print(f"Base model loaded in {load_s:.0f} s")
    print(f"Chat prefix (real template): {prefix!r}")
    print(
        f"Labelled text for {examples[0].receipt_id} ({n_lab} of "
        f"{sample['input_ids'].shape[1]} tokens):\n{labelled_text(processor.tokenizer, sample)}"
    )

    model, report = apply_lora(model, t, quantized=QUANTIZED)
    print(f"LoRA: {json.dumps(report)}")

    args = training_args(
        t,
        out_dir / "trainer",
        seed=0,
        max_steps=STEPS,
        micro_batch=1,
        accumulation=1,
        logging_steps=5,
        fp16=cuda,
        optim=t.optimizer if cuda else "adamw_torch",
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    log = train(model, collator, examples, args)
    train_s = time.perf_counter() - t0
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None
    losses = [(e["step"], round(e["loss"], 4)) for e in log if "loss" in e]
    print(
        f"\nTrained {STEPS} steps in {train_s:.0f} s ({train_s / STEPS:.2f} s/step), "
        f"peak GPU memory {peak} GiB"
    )
    print("loss by step:", " ".join(f"{s}:{v}" for s, v in losses))
    finite = bool(losses) and all(math.isfinite(v) for _, v in losses)
    # Mean of the last three logged losses (steps 90-100); no logged loss = not passed.
    final = sum(v for _, v in losses[-3:]) / len(losses[-3:]) if losses else math.inf

    t1 = time.perf_counter()
    texts = generate(model, processor, examples, cfg.inference.max_new_tokens, batch_size=5)
    gen_s = time.perf_counter() - t1
    exact, rows = 0, []
    for ex, rec, text in zip(examples, chosen, texts, strict=True):
        dec = codec.decode(text)
        s = score_receipt(dec.receipt, rec.label, cfg.eval.item_match_min_name_sim)
        same = dec.receipt == rec.label
        exact += same
        rows.append(
            {
                "id": ex.receipt_id,
                "exact": same,
                "f1": round(s.counts.f1, 4),
                "error": dec.error,
                "text": text,
                "target": ex.target,
            }
        )
        if not same:
            at = next(
                (i for i, (a, b) in enumerate(zip(text, ex.target, strict=False)) if a != b),
                min(len(text), len(ex.target)),
            )
            print(
                f"MISMATCH {ex.receipt_id} F1 {s.counts.f1:.3f}: at char {at}: "
                f"got {text[max(0, at - 30) : at + 30]!r} want "
                f"{ex.target[max(0, at - 30) : at + 30]!r}"
            )
    print(f"Generation: {exact}/{len(examples)} targets reproduced exactly ({gen_s:.0f} s)")

    sized = sorted(records, key=lambda r: visual_tokens(*r.image_size(), spec), reverse=True)
    longest = build_examples(sized[: max(PROBE)], codec, prompt, spec)
    vt = [visual_tokens(*r.image_size(), spec) for r in sized[: max(PROBE)]]
    probe = probe_micro_batch(model, collator, longest, PROBE)
    print(
        f"Micro-batch probe on the {max(PROBE)} longest train receipts ({vt} visual tokens): "
        f"peak GiB by micro-batch {probe}"
    )

    ok = finite and final < LOSS_BAR and exact == len(examples)
    result = {
        "receipts": [r.receipt_id for r in chosen],
        "prompt": t.prompt_json,
        "prompt_hash": h,
        "chat_prefix": prefix,
        "labelled_tokens_sample": n_lab,
        "lora": report,
        "steps": STEPS,
        "learning_rate": t.learning_rate,
        "losses": losses,
        "final_loss": round(final, 4),
        "loss_bar": LOSS_BAR,
        "finite": finite,
        "train_s": round(train_s, 1),
        "peak_gib": peak,
        "load_s": round(load_s, 1),
        "exact": exact,
        "generation_s": round(gen_s, 1),
        "per_receipt": rows,
        "micro_batch_probe": probe,
        "probe_visual_tokens": vt,
        "passed": ok,
    }
    (out_dir / "overfit.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    shutil.rmtree(out_dir / "trainer", ignore_errors=True)
    print(
        f"final loss {final:.4f} (bar {LOSS_BAR}), finite {finite}, exact {exact}/{len(examples)}"
    )
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c10_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c10")
        archive = shutil.make_archive("/kaggle/working/results_c10", "zip", stage)
        print(f"ARCHIVE: {archive} (download from the Output panel)")
    print("C10 SMOKE PASSED" if ok else "C10 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
