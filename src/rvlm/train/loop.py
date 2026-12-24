"""The training loop (transformers ``Trainer``) and batched greedy generation.

The plain ``Trainer`` with our own collator is used instead of TRL's ``SFTTrainer``:
the collator already does what SFTTrainer would (chat formatting, assistant-only loss),
and keeping it in our code makes the masking testable and one dependency lighter.
"""

from __future__ import annotations

from pathlib import Path

from rvlm.config import TrainingCfg
from rvlm.train.collate import chat_prefix


def training_args(t: TrainingCfg, out_dir: Path, *, seed: int, max_steps: int = -1,
                  epochs: float | None = None, micro_batch: int | None = None,
                  accumulation: int | None = None, learning_rate: float | None = None,
                  warmup: float | None = None, scheduler: str | None = None,
                  logging_steps: int = 10, fp16: bool = True,
                  optim: str | None = None, eval_each_epoch: bool = False,
                  use_cpu: bool = False):  # fmt: skip
    from transformers import TrainingArguments

    micro = micro_batch or t.micro_batch_size
    return TrainingArguments(
        output_dir=str(out_dir),
        seed=seed, data_seed=seed,
        max_steps=max_steps,
        num_train_epochs=epochs if epochs is not None else t.max_epochs,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=accumulation or t.effective_batch_size // micro,
        learning_rate=learning_rate or t.learning_rate,
        lr_scheduler_type=scheduler or t.lr_scheduler,
        warmup_steps=t.warmup_ratio if warmup is None else warmup,  # float = share of steps
        optim=optim or t.optimizer,
        fp16=fp16,
        logging_steps=logging_steps,
        save_strategy="no",  # the adapter is saved once at the end (fixed epoch count)
        eval_strategy="epoch" if eval_each_epoch else "no",
        per_device_eval_batch_size=micro,
        prediction_loss_only=True,
        report_to="none",
        remove_unused_columns=False,  # the collator needs the Example objects
        dataloader_num_workers=0,
        use_cpu=use_cpu,  # tests: keep the tiny model off the GPUs (two T4s = DataParallel)
    )  # fmt: skip


def train(model, collator, examples, args, eval_examples=None) -> list[dict]:
    """Train and return the Trainer's log history (losses, and eval_loss per epoch when
    ``eval_examples`` are given and ``args`` evaluate each epoch)."""
    from transformers import Trainer

    trainer = Trainer(model=model, args=args, train_dataset=examples,
                      eval_dataset=eval_examples, data_collator=collator)  # fmt: skip
    trainer.train()
    return trainer.state.log_history


def generate(model, processor, examples, max_new_tokens: int, batch_size: int = 4,
             counts: list | None = None) -> list[str]:  # fmt: skip
    """Greedy answers for ``examples`` (their images and prompts), left-padded batches.
    If ``counts`` is a list, (prompt_tokens, output_tokens) per example is appended."""
    import torch

    tok = processor.tokenizer
    side = tok.padding_side
    tok.padding_side = "left"
    out: list[str] = []
    was_training = model.training
    model.eval()
    try:
        for i in range(0, len(examples), batch_size):
            chunk = examples[i : i + batch_size]
            inputs = processor(text=[chat_prefix(processor, ex.prompt) for ex in chunk],
                               images=[ex.image for ex in chunk], padding=True,
                               return_tensors="pt").to(model.device)  # fmt: skip
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            new = gen[:, inputs["input_ids"].shape[1] :]
            out += tok.batch_decode(new, skip_special_tokens=True)
            if counts is not None:
                pad = tok.pad_token_id
                for row_in, row_out in zip(inputs["attention_mask"], new, strict=True):
                    counts.append((int(row_in.sum()), int((row_out != pad).sum())))
    finally:
        tok.padding_side = side
        if was_training:
            model.train()
    return out
