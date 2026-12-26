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
- qlora
- qwen3-vl
---

# receipt-vlm-qwen3vl-2b

Qwen/Qwen3-VL-2B-Instruct fine-tuned with QLoRA to read a receipt photo and return its contents as one JSON object: items with name, quantity, unit price, price and add-ons; subtotal, service and tax; total, cash, change and card. Trained on the 800 training receipts of CORD v2.

- Code, evaluation, every result file and the write-up: https://github.com/bahetiaditi/receipt_vlm
- Live demo: https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo

## Use

Send the receipt image with exactly this instruction:

```
Extract the contents of this receipt as JSON.
```

Greedy decoding, up to 1,024 new tokens. Values are copied as printed ("28,000"), and fields that are not printed are left out. The model was evaluated and is served with images resized to at most 441,344 pixels (about 390 visual tokens); larger images were slightly more accurate on the test set.

```python
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Aditibaheti/receipt-vlm-qwen3vl-2b", dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained("Aditibaheti/receipt-vlm-qwen3vl-2b")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "receipt.jpg"},
            {"type": "text", "text": "Extract the contents of this receipt as JSON."},
        ],
    }
]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
print(processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

It also serves with vLLM (`vllm serve Aditibaheti/receipt-vlm-qwen3vl-2b`) through the OpenAI-compatible API.

## Training

QLoRA: 4-bit NF4 base with double quantisation and fp16 compute; LoRA rank 16, alpha 32, dropout 0.05 on the language model's q, k, v, o, gate, up and down projections; vision encoder and merger frozen. 3 epochs, effective batch 16, learning rate 2e-4 cosine, on a Kaggle T4; loss only on the answer tokens. This checkpoint is seed 1, the median of three seeds on validation; the adapter (weights SHA-256 prefix dcadcc413ae033ed) is in `adapter/` and has been merged into the fp16 base here.

## Results

CORD v2 test set, run once after every choice was made on validation. Field-level micro F1 with line items matched by name, exact match of the whole receipt, unparseable outputs and mean output tokens:

<!-- generated:results -->
| System (CORD v2 test, 100 receipts) | F1 | Exact match % | Unparseable % | Output tokens |
| --- | --- | --- | --- | --- |
| Qwen3-VL-2B zero-shot, JSON (B0) | 0.451 | 0.0 | 2.0 | 404 |
| Qwen3-VL-2B zero-shot, TOON | 0.515 | 2.0 | 35.0 | 241 |
| PaddleOCR text → Qwen3-VL-2B (B2) | 0.364 | 0.0 | 3.0 | 413 |
| Qwen3-VL-4B zero-shot (B1) | 0.712 | 5.0 | 0.0 | 209 |
| **Fine-tuned 2B, JSON (QLoRA; mean of 3 seeds, 0.852–0.876)** | **0.863** | 43.7 | 1.0 | 118 |
| Fine-tuned 2B, TOON (seed 0) | 0.833 | 36.0 | 5.0 | 120 |
| Served model (seed 1) at the serving resolution R4 (about 388 visual tokens) | 0.802 | 39.0 | 1.0 | 127 |

SROIE (second benchmark, 347 test receipts, four fields): fine-tuned 0.898 against 0.814 zero-shot, +8.4 [+7.0, +9.9] points.
<!-- /generated:results -->

The three seeds of this fine-tune differ by about 2.4 F1 points on test; this checkpoint (seed 1) is the "served model" row at the serving resolution and scores 0.852 at the training resolution.

## Limits

- Trained only on CORD (Indonesian receipts in Latin script); not evaluated on other languages or invoice layouts.
- The weakest fields are the add-ons printed under an item, and they suffer most at low resolution.
- The model can drop or invent fields without breaking any sum. Check outputs with arithmetic rules before use: the project's validation layer does that and routes doubtful receipts to review, catching 44% of wrong receipts at 96% precision on the test set.
- 100 test receipts give intervals several points wide.

## Licence

Apache 2.0, as the base model. Training data: CORD v2, CC BY 4.0 (Clova AI).
