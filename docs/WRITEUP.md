# Receipt photo to validated JSON with a fine-tuned 2B vision model

*Write-up of [receipt_vlm](https://github.com/bahetiaditi/receipt_vlm). Every number below comes from a committed result file; the tables are generated from them (`scripts/write_docs.py`). Live demo: [Hugging Face Space](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo) · demo video: [MP4](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo/resolve/main/demo.mp4) · model: [Hugging Face](https://huggingface.co/Aditibaheti/receipt-vlm-qwen3vl-2b).*

## 1. Summary

Qwen3-VL-2B, fine-tuned with QLoRA on 800 CORD v2 receipts on a single free Kaggle T4, reads receipt photos into a nested JSON object (items with quantities, unit prices and add-ons; subtotal, tax and service; total, cash and change) far better than the same model zero-shot, an OCR + LLM pipeline, or the 4B model of the same family zero-shot. Around it sits what a production system needs: a validation layer that routes doubtful receipts to human review, an API served with vLLM on a serverless GPU, monitoring, a load test with costs per 1,000 receipts, CI with a replay test and an accuracy gate, and a public demo.

Four claims were written down with pass and fail thresholds before the test set was used. One was supported, one falsified, and three were inconclusive. The falsified and inconclusive ones are as informative as the supported one, and the write-up treats them that way.

## 2. Task and data

**Input:** one photo of a printed receipt. **Output:** one JSON object in a canonical schema (CORD's groups `menu`, `sub_total` and `total`; values copied as printed; unprinted fields left out).

**Data:** CORD v2 (Clova AI, CC BY 4.0), 800 training, 100 validation and 100 test receipts, split as published and frozen with per-receipt fingerprints. Every decision (prompts, hyperparameters, checkpoints, resolution, decoding, the validation thresholds, which seed to deploy) was made on validation. Every reported number comes from one run on the test set; no model, prompt or threshold was chosen on it. Test receipts did enter the early data statistics (image sizes, field coverage) and the deployment parity checks. SROIE (347 scanned Malaysian receipts, four fields) was a second benchmark.

**Scoring:** field-level micro F1 after normalisation (amounts as signed integers, so "28,000", "28.000" and "Rp 28.000" agree; counts as integers; text case-folded), with line items paired by the Hungarian algorithm on name similarity; plus exact match of the whole receipt and tree-edit-distance accuracy. Comparisons are paired on the same receipts with 1,000-resample bootstrap intervals over receipts, because fields within a receipt are correlated. Fine-tuned JSON results average each receipt over three training seeds.

## 3. Method

- **Model:** Qwen/Qwen3-VL-2B-Instruct; images resized client-side to a pixel budget, which fixes the number of visual tokens exactly.
- **Training:** QLoRA (4-bit NF4 base, double quantisation, fp16 compute), LoRA rank 16 and alpha 32 on the language model's attention and MLP projections, vision encoder frozen; 3 epochs, effective batch 16, learning rate 2e-4 with cosine decay; loss on the answer tokens only. About 75 minutes and 10 GiB per run on a T4; three seeds for JSON, one for TOON.
- **Baselines:** the same 2B model zero-shot (prompt chosen on validation, at most three versions per format), Qwen3-VL-4B zero-shot, and PaddleOCR (PP-OCRv6) text fed to the 2B model.
- **Validation layer:** schema check, a total must exist, amounts must parse, and four arithmetic rules (count × unit price, items to subtotal, subtotal plus charges to total, cash minus total to change). Each rule's tolerance was set on the 800 correct training labels so that it fails on at most 5% of them; a rule that could not meet that is advisory and never routes a receipt.

## 4. Results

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

### Claim 1: fine-tuning is the decisive step

![Baselines](../results/figures/fig1_baselines.png)

Zero-shot, the 2B model invents its own schema, fills unprinted fields with placeholder zeros and writes about 400 tokens a receipt. Fine-tuned, it follows the schema, writes about 120 tokens and gains more than 40 F1 points.

<!-- generated:placeholders -->
Part of the gain is the output convention rather than reading: zero-shot, the 2B model writes 9.2 placeholder zeros per receipt for fields that are not printed (the OCR pipeline 10.3), and each one is a false positive. Not counting them, zero-shot JSON would score 0.569 instead of 0.451 and the OCR pipeline 0.471 instead of 0.364; fine-tuning still leads by 29 points.
<!-- /generated:placeholders -->

Giving the same 2B model OCR text instead of the image is worse than the image alone, although on validation the OCR text contained 92.5% of the gold values verbatim: for a model this small the text is not the bottleneck. A larger text model might use the OCR text better; that pipeline was planned and cut. The fine-tuned 2B model also beats the 4B model zero-shot by 15 points.

### Claim 2: TOON does not pay off for generating receipts

![Formats](../results/figures/fig3_formats.png)

TOON writes the keys of repeated items once, like a CSV header. On CORD the receipts are short (a median of two items), and TOON's quoting rules (numbers-as-strings and comma-grouped amounts must be quoted) cost more than the saved keys: TOON labels are 3.6% longer than minified JSON, measured on the training labels before any training. Zero-shot, TOON scored *higher* than JSON, not lower, but 35% of its outputs did not parse, so claim 2a is inconclusive. Fine-tuned, TOON wrote slightly more tokens than JSON and scored 3 to 4 points lower; its parse failures are a delimiter collision (an unquoted "24,000" inside a comma-delimited row). In the load test TOON also had the higher median latency at every concurrency. Claim 2b is falsified: for this task, JSON is the better output format.

### Claim 3: half the visual tokens are free, the last cut is not

![Resolution](../results/figures/fig2_resolution.png)

F1 is flat from R1 to R3 (56% of R1's visual tokens; one seed, so "flat" means a difference well inside the interval). R4 (36%) was chosen for serving on validation, where it cost 1.3 points; on test it cost 4.1, above the 2-point bar, so the claim is inconclusive. For the served seed, the loss is in the line items: their group F1 falls from 0.83 at the training resolution (R2) to 0.77 at R4, and the add-ons printed in small type under an item fall hardest (their fields from 0.43–0.52 to 0.21–0.37), while the totals block barely moves (0.89 to 0.88). The serving resolution was not changed after seeing the test numbers, since that would leak the test set.

### Claim 4: the checks are precise, not thorough

![Review routing](../results/figures/fig4_review.png)

Of the served model's 100 test receipts, 28 go to review and 27 of those are in fact wrong. But 61 receipts have at least one wrong field, so the checks catch 44% of them. Most errors are a missed or extra field, or a misread name, that breaks no sum. Precision is what makes the review queue worth a human's time; recall needs checks the arithmetic cannot provide.

### Case studies

Chosen by fixed rules from the committed outputs (`rvlm.eval.figures.select_cases`), not picked by eye.

![Clean](../results/figures/case1_clean.png)

![TOON win](../results/figures/case2_toon_win.png)

![Flagged total](../results/figures/case3_flagged_total.png)

The model read the two amounts on a "2 × 216,000 = 432,000" line the wrong way round (unit price 432,000, price 216,000), so the items no longer add up to the subtotal, and the receipt goes to review.

![Missed error](../results/figures/case4_missed_error.png)

The model turned six add-ons of one item into separate items. Every sum still holds (the add-ons cost 0), so no check fires and the receipt is accepted at F1 0.15. This is the failure mode behind claim 4's low recall.

### Ablations

<!-- generated:ablations -->
| Change (seed 1; CORD validation unless noted) | Effect on F1, points | Note |
| --- | --- | --- |
| Plain LoRA on the fp16 base instead of QLoRA (A4) | +2.2 [+0.9, +3.8] | but it loses 3.7 points at the serving resolution, so it was not released |
| Training at the serving resolution R4 (A1) | +1.0 [-0.4, +2.7] | no measurable difference |
| 100 / 200 / 400 training receipts instead of 800 (A5) | -21.1 / -11.5 / -4.7 | still rising at 800 |
| Schema-constrained decoding at R4 (CORD test) | +1.8 [-0.2, +5.6] | parse failures 1% → 0%; the API uses it only as a retry |
<!-- /generated:ablations -->

![Data curve](../results/figures/fig6_data.png)

Plain LoRA on the fp16 base trained a better adapter at the training resolution (+2.2 points on validation, one seed each). Merged and served at R4 it lost 3.7 points on validation, against 0.8 for QLoRA, which failed the pre-set release check, so the released model stayed QLoRA; at R4 the two were level. On test, QLoRA itself lost 5.0 points from R2 to R4, so whether plain LoRA is the more resolution-sensitive recipe is not settled by one seed. The data curve was still rising at 800 receipts, but epochs were held fixed, so the smaller runs also had fewer optimiser steps (the 100-receipt run had 21); more labelled receipts is the likeliest improvement, not a proven one.

## 5. Production

<!-- generated:deployment -->
| Serving | Measured |
| --- | --- |
| vLLM fp16 on a Modal T4 (the API) | 0.21 receipts/s at 1 request in flight (p50 4.1 s); 2.40 at 32 (p50 11.2 s, p95 25.1 s); $0.062 per 1,000 receipts in GPU time at 32 in flight, $0.71 at 1 (GPU only); cold start 231 s; F1 on the 100 test receipts through the live API 0.819 (0.802 offline; the difference is one receipt recovered by the API's constrained retry) |
| transformers fp16 on Hugging Face ZeroGPU (the [demo](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo)) | the same outputs as vLLM on 20 of 20 test receipts; 10.8 s per receipt for a visitor (p50, including the wait for a GPU), model time 2.8 s |
| llama.cpp GGUF on 4 CPU cores (Kaggle), CORD validation | F16 0.886 F1, 3.45 GB, 52 s per receipt; Q8_0 0.880 F1, 1.83 GB, 45 s per receipt; Q4_K_M 0.858 F1, 1.11 GB, 39 s per receipt (plus a 0.82 GB vision projector) |
<!-- /generated:deployment -->

![Load test](../results/figures/fig5_load.png)

- **API:** FastAPI with size, type and pixel limits (oversized bodies refused before parsing, uploads kept in memory); EXIF rotation; the same resize as evaluation; JSON or TOON; on a JSON parse failure one retry with schema-constrained decoding; the validation layer; Prometheus metrics (latency, tokens, parse failures, retries, rule failures, review rate). Images stay in memory; logs keep only their hash.
- **GPU:** vLLM 0.35 on a Modal T4, the base model with both LoRA adapters, scaling to zero when idle; a supervisor stops the container if vLLM or the API exits, so a dead model is not hidden behind a live API. A live check through the API on the 100 test receipts came out 1.6 points *above* the offline run, over its pre-registered ±1.0 band: one receipt the offline run could not parse was recovered by the API's constrained retry; without it, the two agree exactly. The rule is recorded as failed, with that explanation.
- **Load test:** Locust, 1 to 32 concurrent requests, each scenario for JSON and TOON. Batching makes a receipt 11 times cheaper at 32 requests in flight while median latency rises 2.7 times.
- **Monitoring:** Prometheus and Grafana (dashboard committed as JSON), recorded during the load test in the demo video.
- **Public demo:** a Gradio page on Hugging Face ZeroGPU running the same pipeline with the model in-process; on 20 test receipts it returned exactly what the vLLM deployment returned.
- **CPU:** GGUF export for llama.cpp; Q8_0 stays within 0.6 points of the unquantized file at 1.83 GB, but takes about 45 s a receipt on 4 CPU cores.
- **CI and releases:** a replay test of the served model's committed outputs on 50 golden receipts (a deliberately broken rule fails it), lint and tests on every push; version tags build the API image; an accuracy gate blocks a release more than 1 F1 point below the last.

<!-- generated:release -->
| Release | Date | Golden-set F1 (50 CORD validation receipts) | Measured on |
| --- | --- | --- | --- |
| v1.0.0 | 2026-12-28 | 0.897 | space:Aditibaheti/receipt-vlm-demo |
<!-- /generated:release -->

## 6. Changes from the plan

- **The Indian receipt set was cut** for time; SROIE became the second benchmark.
- **The always-on demo moved from CPU to ZeroGPU.** Hugging Face no longer offers free CPU hardware for new Gradio and Docker Spaces, so the llama.cpp demo was measured on Kaggle CPUs instead of hosted, and the CPU load test and TOON on CPU were dropped.
- **The C25 live-parity rule failed upwards** (above), and is reported as failed.
- **Hand checks of 30 receipts per condition** were replaced by the per-field breakdown, for time.

## 7. What I would do next

1. Label more receipts: the data curve is still rising.
2. Train plain LoRA at the serving resolution (A4 and A1 together), since plain LoRA trained the better adapter but did not survive the resolution change.
3. Add checks that see omissions: item counts against a printed total quantity, and a second, cheaper reading of the totals block. Until then, accepted receipts with no arithmetic evidence are marked `unverified` in the response.
4. Compare against a hosted vision API on the same 100 test receipts, for accuracy and cost per 1,000 receipts, and evaluate with placeholder zeros counted separately.
5. Run the resolution sweep and the ablations with three seeds.
6. Serve R3 instead of R4 if a fresh labelled set confirms the test result; it costs 58% more visual tokens than R4.
