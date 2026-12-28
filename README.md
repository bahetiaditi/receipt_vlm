# receipt_vlm

[![CI](https://github.com/bahetiaditi/receipt_vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/bahetiaditi/receipt_vlm/actions/workflows/ci.yml)

A 2B open vision-language model, fine-tuned with QLoRA on one free T4, that reads a receipt photo and returns it as validated JSON: served with vLLM on a serverless GPU behind a FastAPI service with monitoring, load tests and an accuracy gate in CI. It is for teams that process receipts or expense claims in volume and want structured data from photos on hardware they control.

```
receipt photo ──► fine-tuned Qwen3-VL-2B ──► JSON (items, subtotal, tax, total, cash, change)
                                                 │
                                    schema + arithmetic checks
                                     │                     │
                                 accepted            needs_review (with the failed checks)
```

<!-- generated:glance -->
- **Accuracy (CORD v2 test, 100 receipts, field-level F1):** 0.86 fine-tuned (mean of 3 seeds) against 0.45 for the same model zero-shot and 0.71 for the 4B model zero-shot. The deployed model, at the smaller serving resolution, scores 0.80.
- **Review routing:** arithmetic checks send 28 of 100 receipts to review, and 96% of those are wrong; they catch 44% of wrong receipts, so 34 of the 72 accepted receipts still have at least one wrong field.
- **GPU cost on a T4:** $0.06 per 1,000 receipts with 32 requests in flight, $0.71 with one at a time (GPU time only; human review of the flagged receipts costs more than either).
<!-- /generated:glance -->

## Demo

- **Live demo:** [huggingface.co/spaces/Aditibaheti/receipt-vlm-demo](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo). Upload a receipt photo (or pick an example) and get the validated JSON back.
- **Demo video:** available [here](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo/resolve/main/demo.mp4) (also in the Space's *Demo video* tab): two receipts through the API on the Modal GPU deployment, then live traffic with Locust and the Grafana dashboard.
- **Model:** [Aditibaheti/receipt-vlm-qwen3vl-2b](https://huggingface.co/Aditibaheti/receipt-vlm-qwen3vl-2b) (merged weights and the LoRA adapter).
- **Write-up:** [docs/WRITEUP.md](docs/WRITEUP.md), with every figure and four case studies.

## The question

Fine-tuning a vision model on receipts is a common tutorial. This project asks what a production team asks next, as four claims with pass and fail thresholds fixed before the test run:

1. **Does fine-tuning beat what you would otherwise run?** The same model zero-shot, a model twice its size, and an OCR + LLM pipeline.
2. **What should the model write?** [TOON](https://github.com/toon-format/toon) is promoted as a token-saving alternative to JSON; models write it badly because they never saw it in training. Does fine-tuning fix that, and does it save tokens?
3. **How much image detail is needed?** Visual tokens grow with resolution; what does cutting them cost?
4. **How do you catch wrong extractions?** Receipts check themselves (items add up to the subtotal, subtotal plus tax is the total). How many errors do those checks catch?

## Results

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

![Baselines](results/figures/fig1_baselines.png)

## The four claims

<!-- generated:claims -->
| Claim | Supported if (fixed before the test run) | Test result | Verdict |
| --- | --- | --- | --- |
| 1. QLoRA fine-tuning beats the same model zero-shot and an OCR + LLM pipeline | ≥ +5 points over zero-shot and ≥ +3 over OCR, intervals above 0 | +41.2 [+37.8, +44.4] over zero-shot, +49.9 [+45.5, +54.1] over OCR; +15.1 [+11.7, +18.1] over the 4B model | **supported** |
| 2a. Zero-shot, TOON is clearly worse than JSON | TOON ≥ 3 points below JSON | TOON +6.5 points *above* JSON, with 35% of its outputs unparseable | **inconclusive** |
| 2b. Fine-tuning closes TOON's gap | TOON within 1.5 points of JSON with ≥ 25% fewer output tokens | TOON -3.0 [-6.1, -0.2] points; +1.9% output tokens | **falsified** |
| 3. Visual tokens can be cut sharply at small accuracy cost | a level with ≤ 50% of R1's tokens within 2 points of R1 | R4 at 36% of the tokens: −4.1 points (R3 at 56%: +0.4 [-2.5, +3.8]; one seed) | **inconclusive** |
| 4. Deterministic checks catch most wrong extractions | recall ≥ 50% at precision ≥ 70% | recall 39% at precision 97% (served model: 44% at 96%) | **inconclusive** |

Differences in F1 points with paired 95% bootstrap intervals over receipts; fine-tuned JSON is averaged per receipt over its 3 seeds.
<!-- /generated:claims -->

One claim held, one failed, three landed between the bars. In plain words:

- **Fine-tuning is the decisive step.** The fine-tuned 2B model beats the 4B model zero-shot by 15 points. Part of the gain over zero-shot is learning the output convention: zero-shot, the model writes placeholder zeros for unprinted fields ([write-up](docs/WRITEUP.md#claim-1-fine-tuning-is-the-decisive-step)).
- **TOON did not pay off.** On receipts this short its labels are 3.6% longer than JSON. Zero-shot it scored higher than JSON, but a third of its outputs did not parse; fine-tuned, it was level with JSON on validation and 3.0 points lower on test.
- **Resolution.** R3, with 56% of R1's visual tokens, scored the same as R1 on test (one seed). The serving resolution R4 (36%) was chosen on validation, where it cost 1.3 points; on test it cost 4.1, mostly in the line items and hardest in the small-print add-ons.
- **The arithmetic checks are precise but miss most errors.** Most errors are a missed or extra field that breaks no sum.

## Serving

Each response carries `status` (`accepted`, `needs_review`, `failed`), the receipt, every check with its outcome, and `verified_by`, the arithmetic checks that ran and passed. An accepted receipt on which no arithmetic check could run (for example, only a total was read) is marked `unverified: true`: the routing rules stay as measured, but the caller can see that nothing was cross-checked.

<!-- generated:deployment -->
| Serving | Measured |
| --- | --- |
| vLLM fp16 on a Modal T4 (the API) | 0.21 receipts/s at 1 request in flight (p50 4.1 s); 2.40 at 32 (p50 11.2 s, p95 25.1 s); $0.062 per 1,000 receipts in GPU time at 32 in flight, $0.71 at 1 (GPU only); cold start 231 s; F1 on the 100 test receipts through the live API 0.819 (0.802 offline; the difference is one receipt recovered by the API's constrained retry) |
| transformers fp16 on Hugging Face ZeroGPU (the [demo](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo)) | the same outputs as vLLM on 20 of 20 test receipts; 10.8 s per receipt for a visitor (p50, including the wait for a GPU), model time 2.8 s |
| llama.cpp GGUF on 4 CPU cores (Kaggle), CORD validation | F16 0.886 F1, 3.45 GB, 52 s per receipt; Q8_0 0.880 F1, 1.83 GB, 45 s per receipt; Q4_K_M 0.858 F1, 1.11 GB, 39 s per receipt (plus a 0.82 GB vision projector) |
<!-- /generated:deployment -->

```mermaid
flowchart LR
    U["Client or Gradio demo"] --> A["FastAPI /v1/extract<br/>limits, EXIF fix, resize to R4"]
    A --> V["vLLM on Modal T4<br/>base model + JSON and TOON LoRA adapters"]
    V --> D["Decoder<br/>JSON or TOON to one canonical receipt"]
    D --> S["Schema check"]
    S --> R["Arithmetic checks<br/>sums, tax, change"]
    R --> O{"All routing checks pass?"}
    O -- yes --> AC["accepted"]
    O -- no --> NR["needs_review<br/>with the failed checks"]
    A -.-> M["/metrics<br/>Prometheus, Grafana"]
```

The same pipeline runs in the public demo with the model in-process (transformers on Hugging Face ZeroGPU), and the model is also exported to GGUF for llama.cpp on CPU.

## Releases

<!-- generated:release -->
| Release | Date | Golden-set F1 (50 CORD validation receipts) | Measured on |
| --- | --- | --- | --- |
| v1.0.0 | 2026-12-28 | 0.897 | space:Aditibaheti/receipt-vlm-demo |
<!-- /generated:release -->

CI (`.github/workflows/ci.yml`) runs on every push: a **replay test** first (the served model's committed outputs on 50 golden receipts go through the decoder, the checks and the scorer and must match the committed result receipt by receipt), then lint and the test suite. A version tag builds the API image to GitHub Container Registry. The accuracy gate (`scripts/eval_gate.py`) blocks a release whose golden-set F1 is more than 1 point below the last one.

## What went wrong, and limits

- **TOON lost.** On CORD's short receipts its labels are 3.6% longer than minified JSON, so the token saving failed before training; fine-tuned, it was also less accurate and slower to serve.
- **The validation checks catch 44% of wrong receipts.** Precise (96% of flagged receipts are wrong) but blind to omissions and invented fields.
- **The serving resolution cost more on test than on validation** (4.1 against 1.3 points). It was not changed afterwards: choosing it on test numbers would leak the test set.
- **Small test sets.** 100 CORD test receipts give intervals several points wide; every number in this repository states its sample size.
- **One dataset family.** Trained on CORD (Indonesian receipts); SROIE (Malaysian, scanned) was a second benchmark. A planned set of Indian receipts was cut for time.
- **Validation did a lot of selection work.** Fine-tuned conditions lost 1.1 to 8.5 points from validation to test (the served configuration the most), the zero-shot JSON and OCR baselines 1.6 to 3.4 (zero-shot TOON gained 5.7). No model, prompt or threshold was chosen on test, but test receipts were used in the early data statistics (image sizes, field coverage) and in the deployment parity checks.
- **Single seeds.** The resolution sweep and the ablations (plain LoRA, training at R4, data size) ran one seed each; their differences are often inside the seed spread of 2.4 points.
- **Plain LoRA against QLoRA.** Plain LoRA beat QLoRA by 2.2 points on validation at the training resolution and was level at the serving resolution; it missed the pre-set release check (at most 2 points lost from training to serving resolution; it lost 3.7), so the released model is QLoRA.
- **The data curve is confounded with training steps.** It was still rising at 800 receipts, but with epochs held fixed the smaller runs also had fewer optimiser steps.
- **No hosted-model baseline.** The cost figures are GPU time only; a comparison with a hosted vision API on the same receipts was not run.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-serve.txt
pip install -e . --no-deps
python -m pytest                      # synthetic fixtures; no data, no GPU
python scripts/ci_replay.py           # the replay test
python scripts/write_docs.py --check  # every table here matches results/
```

`python scripts/smoke_c32.py clone` does the same from a fresh clone of GitHub in a new virtualenv; its last run is in `results/c32/clean_clone.json`.

Training and evaluation ran on Kaggle T4s through `notebooks/kaggle_driver.ipynb` (`requirements-train.txt` is the GPU-side lock). Each commit has a `scripts/smoke_cNN.py` that exercised it against real data, models or services; `REFERENCE.md` is the full specification, the pre-registered rules and the build log. Deployment: `deploy/modal_app.py` (GPU), `space/` (the demo), `deploy/compose/` (Prometheus and Grafana), `loadtest/` (Locust).

## Repository

| Path | What |
| --- | --- |
| `src/rvlm/data` | CORD and SROIE loaders, the canonical receipt schema, frozen splits |
| `src/rvlm/formats` | lossless JSON and TOON codecs, token counting, the JSON Schema for constrained decoding |
| `src/rvlm/train` | collator with answer-only labels, QLoRA, the experiment runner, ablations |
| `src/rvlm/infer` | backends (vLLM, transformers, llama.cpp), prediction cache, runner |
| `src/rvlm/eval` | normaliser, item matching, F1, tree-edit distance, bootstrap, verdicts, golden set, figures, the generated tables in these docs |
| `src/rvlm/validate` | schema and arithmetic checks, review routing |
| `src/rvlm/serving` | FastAPI app, metrics, the Space page, the in-process backend |
| `src/rvlm/deploy` | merge and Hub publishing, GGUF, Modal launcher, load-test analysis |
| `results/` | every metric, prediction file and figure, committed per commit |

## Licence and data

Code MIT. The model inherits Qwen3-VL's Apache 2.0. CORD v2 (Clova AI) is CC BY 4.0; the golden-set labels and case-study photos in `results/` come from it. SROIE has no stated licence, so its images are never redistributed and no SROIE-trained model is published.
