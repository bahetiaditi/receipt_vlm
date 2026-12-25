"""The Hugging Face model card (README.md) for the published model.

Numbers are passed in from result files, never typed here, and are labelled as
validation numbers until the test evaluation (C19) replaces them. Two recipes are
described: "qlora" (the C14 release, seed 1 of three) and "lora_fp16" (the C18.1 release,
the A4 ablation of the same seed), with the QLoRA seed spread given for context.
"""

from __future__ import annotations

_LORA = (
    "LoRA rank 16, alpha 32,\ndropout 0.05 on the language model's q, k, v, o, gate, "
    "up and down projections; vision\nencoder and merger frozen. 3 epochs, effective "
    "batch 16, learning rate 2e-4 cosine, on a\nKaggle T4. Loss only on the answer tokens."
)


def model_card(*, repo: str, base_id: str, adapter_tag: str, adapter_sha: str,
               prompt: str, val: dict, seeds: dict, baselines: dict, merge_check: dict,
               github: str, recipe: str = "qlora",
               previous: dict | None = None) -> str:  # fmt: skip
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    if recipe == "qlora":
        tag, method = "qlora", "QLoRA"
        training = (f"QLoRA: 4-bit NF4 base with double quantisation and fp16 compute; {_LORA} "
                    f"This checkpoint is seed {seeds['deployed']}, the\nmedian of three seeds "
                    f"on validation; the adapter (weights SHA-256 prefix {adapter_sha},\nrun "
                    f"`{adapter_tag}`) is in `adapter/` and has been merged into the fp16 base "
                    "here.")  # fmt: skip
        spread = (f"Three seeds of this fine-tune score {pct(seeds['min'])} to "
                  f"{pct(seeds['max'])} F1 (mean\n{pct(seeds['mean'])}).")  # fmt: skip
    elif recipe == "lora_fp16":
        tag, method = "lora", "LoRA"
        training = (f"Plain LoRA on the fp16 base (no quantisation); {_LORA} This checkpoint is "
                    f"seed {seeds['deployed']}. The\nsame seed trained with QLoRA (4-bit NF4 "
                    f"base) scored {pct(previous['f1'])} on validation, so this\nrecipe was "
                    "chosen for release (the project's A4 ablation); the QLoRA release stays\n"
                    f"in this repo's history (revision {previous['hub_revision']}). The adapter "
                    f"(weights SHA-256 prefix\n{adapter_sha}, run `{adapter_tag}`) is in "
                    "`adapter/` and has been merged into the fp16 base here.")  # fmt: skip
        spread = (f"Three seeds of the QLoRA fine-tune score {pct(seeds['min'])} to "
                  f"{pct(seeds['max'])} F1 (mean\n{pct(seeds['mean'])}); this LoRA model "
                  "is one seed.")  # fmt: skip
    else:
        raise ValueError(f"unknown recipe {recipe!r}")
    rows = "\n".join(f"| {name} | {pct(s['f1'])} | {pct(s['exact'])} | "
                     f"{s['mean_output_tokens']} |" for name, s in baselines.items())  # fmt: skip
    return f"""---
license: apache-2.0
base_model: {base_id}
datasets:
- naver-clova-ix/cord-v2
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- receipts
- document-understanding
- {tag}
- qwen3-vl
---

# {repo.split("/")[-1]}

{base_id} fine-tuned with {method} to read a receipt photo and return its contents as one
JSON object (items with name, quantity, unit price, price and add-ons; subtotal, service,
tax; total, cash, change, card). Trained on the 800 training receipts of CORD v2.

Code, training logs and every evaluation: {github}

## Use

Send the receipt image with exactly this instruction:

```
{prompt}
```

Greedy decoding, up to 1,024 new tokens. Values are copied as printed ("28,000"), and
fields that are not printed are left out.

```python
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
model = Qwen3VLForConditionalGeneration.from_pretrained("{repo}", dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained("{repo}")
messages = [{{"role": "user", "content": [{{"type": "image", "image": "receipt.jpg"}},
                                          {{"type": "text", "text": "{prompt}"}}]}}]
inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

It also serves with vLLM (`vllm serve {repo}`) through the OpenAI-compatible API.

## Training

{training}

## Results (CORD v2 validation, 100 receipts; test results pending)

Field-level micro F1 with Hungarian matching of line items, exact match of the whole
receipt, and mean output tokens:

| System | F1 % | Exact % | Output tokens |
|---|---|---|---|
{rows}

{spread} The merged model scores {pct(merge_check["merged_f1"])} against
{pct(merge_check["adapter_f1"])} for the adapter served on the same base.

## Limits

Trained only on CORD (Indonesian receipts in Latin script). Add-ons printed under an item
are its weakest fields. Outputs should be checked with arithmetic rules before use; the
project's validation layer does that and routes doubtful receipts to review.

## Licence

Apache 2.0, as the base model. Training data: CORD v2, CC BY 4.0 (Clova AI).
"""
