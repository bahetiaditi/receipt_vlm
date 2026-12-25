---
license: apache-2.0
base_model: Qwen/Qwen3-VL-2B-Instruct
datasets:
- naver-clova-ix/cord-v2
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- receipts
- document-understanding
- lora
- qwen3-vl
---

# receipt-vlm-qwen3vl-2b

Qwen/Qwen3-VL-2B-Instruct fine-tuned with LoRA to read a receipt photo and return its contents as one
JSON object (items with name, quantity, unit price, price and add-ons; subtotal, service,
tax; total, cash, change, card). Trained on the 800 training receipts of CORD v2.

Code, training logs and every evaluation: https://github.com/bahetiaditi/receipt_vlm

## Use

Send the receipt image with exactly this instruction:

```
Extract the contents of this receipt as JSON.
```

Greedy decoding, up to 1,024 new tokens. Values are copied as printed ("28,000"), and
fields that are not printed are left out.

```python
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
model = Qwen3VLForConditionalGeneration.from_pretrained("Aditibaheti/receipt-vlm-qwen3vl-2b", dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained("Aditibaheti/receipt-vlm-qwen3vl-2b")
messages = [{"role": "user", "content": [{"type": "image", "image": "receipt.jpg"},
                                          {"type": "text", "text": "Extract the contents of this receipt as JSON."}]}]
inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

It also serves with vLLM (`vllm serve Aditibaheti/receipt-vlm-qwen3vl-2b`) through the OpenAI-compatible API.

## Training

Plain LoRA on the fp16 base (no quantisation); LoRA rank 16, alpha 32,
dropout 0.05 on the language model's q, k, v, o, gate, up and down projections; vision
encoder and merger frozen. 3 epochs, effective batch 16, learning rate 2e-4 cosine, on a
Kaggle T4. Loss only on the answer tokens. This checkpoint is seed 1. The
same seed trained with QLoRA (4-bit NF4 base) scored 89.5 on validation, so this
recipe was chosen for release (the project's A4 ablation); the QLoRA release stays
in this repo's history (revision 4a820b8e). The adapter (weights SHA-256 prefix
d84b9bc120ce28c6, run `a4_fp16`) is in `adapter/` and has been merged into the fp16 base here.

## Results (CORD v2 validation, 100 receipts; test results pending)

Field-level micro F1 with Hungarian matching of line items, exact match of the whole
receipt, and mean output tokens:

| System | F1 % | Exact % | Output tokens |
|---|---|---|---|
| Qwen3-VL-2B zero-shot | 47.8 | 0.0 | 377.7 |
| OCR (PaddleOCR) + Qwen3-VL-2B | 37.9 | 0.0 | 395.1 |
| Qwen3-VL-4B zero-shot | 74.6 | 8.0 | 194.4 |
| Previous release (QLoRA, seed 1) | 89.5 | 56.0 | 108.6 |
| This model | 91.8 | 61.0 | 108.7 |
| This model at the serving resolution (R4) | 88.1 | 50.0 | 108.7 |

Three seeds of the QLoRA fine-tune score 88.7 to 90.3 F1 (mean
89.5); this LoRA model is one seed. The merged model scores 91.8 against
91.8 for the adapter served on the same base.

## Limits

Trained only on CORD (Indonesian receipts in Latin script). Add-ons printed under an item
are its weakest fields. Outputs should be checked with arithmetic rules before use; the
project's validation layer does that and routes doubtful receipts to review.

## Licence

Apache 2.0, as the base model. Training data: CORD v2, CC BY 4.0 (Clova AI).
