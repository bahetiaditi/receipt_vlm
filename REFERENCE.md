# REFERENCE — Receipt VLM (Project 4)

Exported from the live reference doc; regenerate this file whenever the doc changes. Last export: 2026-12-27 (C27.1).

Dec 18, 2026 @aditi

## 0. How to use this document

This is the single source of truth for Project 4. Sections 1–3 hold the thesis and the task contract; read them once before writing code. Sections 4–10 are the technical specification, Section 12 is the commit plan, worked through in order, and Sections 13–15 are for shipping and interviewing. Amend this document after every commit, including when something did not work.

There is no deadline. Phases are ordered by dependency; a phase is done when its exit criterion is met.

**Repository name:** `receipt_vlm`, Python package `rvlm`. Short, says what it is, and reads well as a resume link.

### 0.1 Working method: four places, one package

**Decision: all logic lives in one tested Python package in git from commit 1. Kaggle, Modal and the Hugging Face Space only install that package at a pinned commit and run it.** This is Project 3’s method, extended to deployment.

| Where | What runs there | Why |
| --- | --- | --- |
| MacBook Air | Code, unit tests, the API with a mock model backend, docker-compose for the monitoring stack | Fast iteration; tests use synthetic fixtures so a clean clone passes without data or a GPU |
| Kaggle (T4, 30 GPU hours/week) | Zero-shot baselines, training, evaluation sweeps | Free GPU; driver notebooks clone the repo at a pinned SHA and run `scripts/` |
| Modal (serverless GPU) | vLLM serving, load tests, the demo video; stopped afterwards | Per-second billing, scales to zero, $30/month free credit |
| Hugging Face Space (free ZeroGPU; CPU Spaces paid since July 2026) | Permanent public demo: llama.cpp serving a quantized model behind a Gradio page | Free, always reachable; anyone can try a receipt |

How they connect:

1. Every commit is a logical unit with `pytest` passing on the Mac. Tests use **synthetic fixtures generated in code**: tiny rendered receipt images with known labels, so a clean clone tests with no data downloaded.
2. GPU work runs on Kaggle through a driver notebook that clones the repo, checks out the pinned commit, installs the pinned lock, runs `pip install -e`, executes `scripts/smoke_cNN.py`, and prints output you paste back. **Internet: On** and the T4 accelerator must be set in notebook settings.
3. Heavy artifacts (LoRA adapters, merged weights, GGUF files, prediction caches) go to **Hugging Face Hub** with version tags, not git. Only small results (metrics JSON, figures, tables) go into git.
4. Deployment code (Dockerfiles, Modal app, Space app, Grafana dashboards) lives in the same repo, so the deployed system is traceable to a commit.

Per-commit delivery stays as in Projects 2 and 3: changed files as a zip with repo-relative paths, the full command set, you run tests and smoke and paste output back, and this document is amended after every commit.

## 1. Thesis

### 1.1 The one-sentence version

This project fine-tunes a 2B open vision-language model with QLoRA on one free T4 to turn receipt photos into structured data. It tests whether fine-tuning lets the model write a token-efficient format (TOON) as accurately as JSON, measures how far visual tokens can be cut, and ships the result as a validated, monitored, load-tested service on both GPU and CPU.

### 1.2 Why the obvious version is not worth building

“Fine-tune Qwen-VL on CORD” is a common tutorial: train an adapter, report one accuracy number, stop. It shows you can run a training script. It does not show judgement about **what the model should output, what it costs to run, or what happens when it is wrong in production**, which is what a Gen AI Scientist is hired for.

### 1.3 What this project adds

- **An output-format experiment.** Token-saving formats like TOON are promoted for LLM *input*. For *generation*, an independent benchmark found plain JSON more accurate, and TOON never appears in pretraining data. Nobody has tested whether fine-tuning closes that gap.
- **A visual-token budget study.** Qwen VL models turn image resolution into a variable number of visual tokens. The project measures the accuracy cost of cutting them.
- **Honest baselines.** A strong zero-shot model and a conventional OCR-plus-LLM pipeline, so the fine-tuning gain is measured against what a company would actually run.
- **Production failure handling.** Arithmetic and schema checks that catch wrong extractions and route them to human review, measured like a classifier.
- **End-to-end deployment.** GPU serving with vLLM, CPU serving with llama.cpp, an API, a monitoring dashboard, CI with an accuracy gate, and load tests.

### 1.4 The four claims this project will make

1. **QLoRA fine-tuning of a 2B VLM beats the same model zero-shot and an OCR-plus-LLM pipeline** on field-level F1. *(Measured: B0, B2 vs F-JSON, Section 7.)*
2. **Fine-tuning closes TOON’s generation gap:** a TOON-trained adapter matches the JSON-trained adapter’s accuracy with substantially fewer output tokens, while zero-shot TOON is clearly worse than zero-shot JSON. C5 update: on CORD, TOON labels are 3.6% longer than minified JSON, so the token half of this claim failed before any training; the accuracy half is still tested, with one F-TOON seed. *(Measured: B0-TOON, F-TOON vs F-JSON.)*
3. **Visual tokens can be cut sharply at small accuracy cost**, so serving cost depends more on resolution than on model size. *(Measured: resolution sweep R1–R5.)*
4. **Cheap deterministic checks catch most wrong extractions.** Business-rule validation flags incorrect receipts with useful precision and recall. *(Measured: flag precision and recall against ground truth.)*

Every claim has a pre-registered pass and fail threshold in Section 9.3, fixed before any test-set run. Any claim can fail, and a failed claim is reported as a finding.

## 2. Prior work and the gap

**Receipt parsing is a solved-looking benchmark; what is open is output format, cost, and production behaviour.** The table lists what exists and what this project adds.

| Work | What it did | Gap this project fills |
| --- | --- | --- |
| Donut (Kim et al., ECCV 2022, arXiv 2111.15664; confirm before citing) | OCR-free document transformer; introduced tree-edit-distance accuracy on CORD | We use its metric and compare a modern general VLM fine-tuned with PEFT, plus deployment |
| [Qwen3-VL technical report](https://arxiv.org/abs/2511.21631) (Nov 2025) | Dense 2B/4B/8B/32B and MoE VLMs with dynamic image resolution | Our base model; we measure what its resolution setting costs and buys |
| [TOON format](https://github.com/toon-format/toon) | Compact JSON encoding: YAML-style nesting plus CSV-style tables for uniform arrays; benchmarks focus on LLMs *reading* it | We test models *writing* it after fine-tuning |
| [Matveev, TOON vs JSON generation benchmark](https://arxiv.org/abs/2603.03306) (Feb 2026) | Plain JSON had the best one-shot and final accuracy; constrained JSON used the fewest tokens; TOON used in-context learning only | Its untested case: TOON learned through fine-tuning rather than one example |
| [Kutschka & Geiger, Notation Matters](https://arxiv.org/abs/2605.29676) (May 2026) | Token-optimised formats (TOON, TRON) inside agentic tool loops | Different setting (tool calls); we cover vision-to-structure extraction |
| Fine-tuning tutorials (Hugging Face, Unsloth, Roboflow) | Train a Qwen-VL adapter on CORD or similar, report accuracy | No format study, no cost study, no validation layer, no deployment |

Also relevant: “Let Me Speak Freely?” (Tam et al., 2024), on how format restrictions affect LLM accuracy (title from memory; confirm before citing). It motivates measuring constrained decoding separately rather than assuming it is free.

## 3. Task contract

**One receipt image in, one canonical receipt object out; every system is scored on the same canonical object, whatever format it wrote.** This contract is fixed before any model runs, like Project 2’s agency contract and Project 3’s faithfulness contract.

### 3.1 Input

- One RGB receipt image (photo or scan), EXIF-rotated, resized so its pixel count is at most the run’s `max_pixels` (Section 5.3).
- A fixed instruction: extract the receipt into the given format. The prompt is versioned in `configs/prompts/` and hashed into every result.

### 3.2 Output: the canonical receipt object

The canonical object follows the CORD v2 label hierarchy. C3 derives the exact field list from the data; the expected shape:

```json
{
  "menu": [
    {"nm": "ICED LATTE", "cnt": "2", "unitprice": "28,000", "price": "56,000"}
  ],
  "sub_total": {"subtotal_price": "56,000", "tax_price": "5,600"},
  "total": {"total_price": "61,600", "cashprice": "100,000", "changeprice": "38,400"}
}
```

Rules that keep scoring fair:

- Values are strings exactly as printed. Normalisation happens only in the scorer (3.3), never in the targets.
- Absent fields are omitted from the canonical object. Each format’s encoder decides how to write that (Section 5).
- SROIE uses its own flat schema: `company`, `date`, `address`, `total`.

### 3.3 Scoring

A prediction is parsed with its format’s decoder, converted to the canonical object, then scored.

- **Field-level F1 (headline):** each leaf is a (path, value) pair, with menu items matched to ground truth by Hungarian assignment on name similarity. Micro-averaged over all fields; also reported per field group (menu, sub\_total, total).
- **Normalised tree-edit-distance accuracy:** Donut’s CORD metric, so numbers compare with published work.
- **Normalisation before matching:** amounts compare as signed whole-unit integers (“28,000”, “28.000” and “Rp 28.000” agree; “-2,727” and “2,727” do not; trailing decimals are dropped); counts compare as integers (“1 x” equals “1”); all other fields compare as text after trimming, collapsing whitespace and case-folding. A value that does not parse as its type, including a label holding several amounts, falls back to the text rule. Line items pair with gold items only if their normalised names reach a difflib similarity of 0.5 (\`eval.item\_match\_min\_name\_sim\`). A value that matches only under looser rules counts as wrong. Fixed in C4 in `rvlm.eval.normalise` and unit-tested.
- **Unparseable output** scores 0 on every field for that receipt and is counted separately as a parse failure. Decoder policy since C7.1, the same for every condition: a list or group written as “” or null counts as absent (the rule already used for empty values), and a stray top-level scalar key such as menutype\_cnt is kept in an “extra” group and scored as a wrong field, never moved into the group it probably belongs to. Output with no real receipt group is still a parse failure, and gold labels stay strict.

### 3.4 Named failure modes

1. **Parse failure:** output cannot be decoded in its format.
2. **Schema violation:** decodes, but has unknown keys or wrong nesting.
3. **Missed field:** a ground-truth field is absent.
4. **Hallucinated field:** a predicted field that the receipt does not contain.
5. **Misread value:** right field, wrong characters (an OCR-type error).
6. **Item merge or split:** two line items read as one, or one as two.
7. **Arithmetic inconsistency:** fields decode but the numbers do not add up (Section 8.3).

## 4. Datasets

**CORD v2 is the main benchmark, SROIE a second simpler one, and the out-of-distribution check (scanned Malaysian receipts in English). The planned set of about 50 self-collected Indian receipts was cut on 2026-12-25 for time.** CORD figures below were measured in C3.1; SROIE’s are from its dataset card until its loader is built.

| Dataset | Receipts (train / val / test) | Labels | Source | Role |
| --- | --- | --- | --- | --- |
| CORD v2 | 800 / 100 / 100 | Nested: line items, subtotals, payment; about 30 field types | Indonesian shops and restaurants; Hugging Face `naver-clova-ix/cord-v2` | Main training and evaluation set |
| SROIE (ICDAR 2019, Task 3) | 626 / — / 347 | Flat: company, date, address, total | Mostly Malaysian receipts; source: the Kaggle mirror urbikn/sroie-datasetv2 (chosen 2026-12-25), the original ICDAR 2019 data regrouped. No licence is stated, so it is used for evaluation and one fine-tune only: images are never redistributed and no SROIE-trained model is published (C18.2) | Second benchmark; tests a different schema with the same pipeline |
| Indian OOD set | — / — / \~50 | CORD schema, hand-labelled | Your own receipts (grocery, restaurant, pharmacy, fuel) | Generalisation to unseen layouts, currency (₹) and mixed scripts; never trained on |

### 4.1 Splits and how they are used

- **CORD:** train for fitting; validation for every decision (prompt, hyperparameters, resolution, which adapter to deploy); test touched once, in Phase 5.
- **SROIE:** no official validation split, so its loader (C18) carves 10% of train (fixed seed) as validation.
- **Indian set:** test only. Used once, after all decisions are frozen.
- Every split’s receipt IDs are committed to git before any model run.

### 4.2 CORD v2 as measured (C3.1, `results/c03/eda.json`)

Dataset revision `7f0115a4b758a71d6473b8d085751692da2fef98`, 800 / 100 / 100 receipts, 2.3 GB of parquet. All 1,000 labels canonicalise; splits are frozen in `splits/cord.json` (format 2, fingerprints over image bytes and raw labels).

| Fact | Value | What it decides |
| --- | --- | --- |
| Fields present (share of receipts) | menu.price 99.7%, menu.nm 99.5%, total.total\_price 97.2%, menu.cnt 91.0%, subtotal 66.2%, cash 64.8%, change 62.0%, tax 44.5%, menu.unitprice 35.6%, menuqty\_cnt 28.3%, sub-item names 15.6%, card 15.1%, service 12.3%; 16 more fields under 8% | Per-field F1 groups (C4); rare fields will have noisy scores |
| Line items per receipt | median 2, p90 5, max 22; 2,577 items in total | Output length and the TOON saving, which grows with item count (C5) |
| Receipts with sub-items | 157 (15.7%), covering 224 items | TOON table layout breaks on these (C5) |
| Receipts whose items share one key set, no sub-items | 791 (79.1%) | Share that fits TOON’s table layout as-is |
| Fields missing on some items within a receipt | unitprice 176, cnt 67, discountprice 63 | Option A (pad) vs B (list) in C5 |
| Amount formats | 7,319 amounts: mostly comma thousands, then dot; about 250 with both separators; 251 with dropped decimals; 102 negative; 16 with no digits | Normaliser rules (C4) |
| Printed quantities | “1 x”, “2 x” style is common | Count normalisation (C4) |
| Image size | median 1296×864 (1.12 MP); p10 0.50 MP; p90 9.4 MP; max 12.2 MP | Resolution sweep (C15) |
| Visual tokens, uncapped | median 1,080; p90 9,216; max 11,844 | Why a pixel cap is required |
| Sweep levels R1–R5 (max\_pixels) | 2,097,152 / 1,247,232 / 741,376 / 441,344 / 262,144, about 2,048 / 1,218 / 724 / 431 / 256 tokens; median tokens 1,080 / 1,080 / 672 / 400 / 247 | C15; R2 is the provisional training cap |
| Labels repaired by canonicalisation | single item stored as dict 431, sub-item dict 132, one sub\_total stored as a list, 15 duplicate list values collapsed, 54 differing list values joined | Known label noise (4.3) |

### 4.3 Label noise and the gold-rule audit

**CORD’s own labels break the arithmetic rules often enough that rules must be tuned before they can flag model errors.** Fail rates among receipts where a rule applies:

| Rule | Exact | 0.1% tolerance | 2% tolerance | Verdict for C17 |
| --- | --- | --- | --- | --- |
| cash − total = change | 4.5% | 4.3% | 4.3% | Under the 5% bar |
| subtotal + charges − discount = total | 9.7% | 2.9% | 2.3% | Under the bar with a small tolerance: most failures are rounding to the nearest 100 |
| count × unit price = price | 6.9% | 6.6% | 6.6% | Over the bar; tolerance does not help; needs investigation (unit price after discount is one candidate) |
| items sum to subtotal | 10.3% | 9.7% | 9.4% | Over the bar; likely unlabelled discounts or tax-inclusive item prices |

The 54 differing list values are mostly `sub_total.etc` holding several printed amounts, two-step values (subtotal before and after discount, total before and after rounding) and a few clear labelling errors (a quantity of “TRIPPLE CHEESE”). They are kept as joined strings, so targets stay faithful to the labels; the amount parser should treat a value holding several space-separated amounts as unparseable (C4), so it stops producing nonsense totals in the rule audit.

With C4’s stricter amount parser (several amounts in one label no longer parse) the rates are, exact / 0.1%: cash − total = change 4.1 / 3.9%, total rule 9.3 / 2.5%, count × unit price 6.9 / 6.6%, items to subtotal 10.2 / 9.6% (\`results/c04/scorer\_checks.json\`). These figures exist so that C17 sets rule tolerances from training-split evidence and the claim 4 numbers are not inflated by rules that fire on correct receipts.

### 4.4 Building the Indian OOD set

1. Photograph about 50 receipts with a phone, mixed lighting and angles, at least 4 shop types.
2. Redact card digits, phone numbers and loyalty IDs before the images leave your phone. Store only redacted images.
3. Pre-label with a **different, larger model** than the one being evaluated (a hosted model through Project 2’s provider layer), then correct every field by hand. Pre-labelling with the model under test would bias the labels toward its errors.
4. Commit labels and a short labelling guide; publish images only if you are comfortable doing so.

About 3–4 hours of work, and the strongest interview story in the project: “it worked on CORD; here is what happened on receipts from my own city.”

## 5. Output formats and token accounting

**The model writes either minified JSON or TOON; both decode losslessly to the same canonical object, and every token count uses Qwen's own tokenizer.** Counting with a different tokenizer (for example `tiktoken`) would measure the wrong thing.

### 5.1 The two formats

The same receipt in each format:

```json
{"menu":[{"nm":"ICED LATTE","cnt":"2","unitprice":"28,000","price":"56,000"},{"nm":"CROISSANT","cnt":"1","unitprice":"22,000","price":"22,000"}],"sub_total":{"subtotal_price":"78,000"},"total":{"total_price":"78,000"}}
```

```text
menu[2|]{nm|cnt|unitprice|price}:
  ICED LATTE|2|28,000|56,000
  CROISSANT|1|22,000|22,000
sub_total:
  subtotal_price: 78,000
total:
  total_price: 78,000
```

JSON repeats every key on every line item; TOON writes the keys once as a table header. The saving grows with the number of line items, which is why receipts suit TOON. The TOON above is illustrative. C5 uses the official Python implementation, toon-format 1.2.0 (spec v4.4, by the format’s author), rather than our own encoder. Under the spec, any string that looks like a number is quoted so it decodes back as a string: counts such as “2” and dot-thousands prices such as “110.000” are written with quotes, and with the comma delimiter so are comma prices. That quoting is part of the fair comparison, not something to optimise away. Reference: the current [TOON spec](https://github.com/toon-format/toon) and its reference encoder.

### 5.2 Format design decisions (settled in C5, on train data only)

- **Delimiter.** CORD prices contain commas, so a comma-delimited TOON table must quote them, which costs tokens. C5 measures comma, tab and pipe delimiters and picks the cheapest that round-trips.
- **Non-uniform items.** TOON's table layout needs every row to have the same keys. Items with missing fields or nested sub-items break it. Option A: pad missing fields with empty cells, and the decoder drops empties. Option B: fall back to TOON's list layout for those receipts. C5 reports the share of receipts each option covers and picks one.
- **JSON variant.** Minified, keys exactly as in CORD. Pretty-printed JSON is not used; it inflates the baseline and would flatter TOON.
- **Round-trip test.** Every training target is encoded, decoded and compared with the canonical object. Any mismatch fails the build.

### 5.3 Visual tokens

Qwen VL models split the image into patches and merge them, so the number of visual tokens grows with pixel count. The processor's `min_pixels` and `max_pixels` settings bound it. Measured in C2: Qwen3-VL-2B uses patch size 16 and merge size 2, so one visual token covers 32×32 pixels. The default bounds are 65,536 to 16,777,216 pixels (64 to 16,384 tokens). With those defaults a 450×420 receipt costs 182 tokens, a 1000×750 scan 713, and a 4032×3024 phone photo 11,844; capping at 1,048,576 pixels brings the photo to 972. `rvlm.vision.tokens` matched the real processor on all 18 checked sizes and caps.

The resolution sweep (Section 7.2) uses five `max_pixels` levels, chosen in C3 from the image size distribution, spanning roughly 8× in visual tokens.

### 5.4 Cost accounting per receipt

Every prediction records: visual tokens, prompt text tokens, output tokens, time to first token, total latency, and the backend (Kaggle T4, Modal GPU, or CPU). Cost per 1,000 receipts is computed from measured throughput and the provider's per-second price, never estimated by hand.

### 5.5 Constrained decoding

vLLM can force output to match a JSON schema at serving time. That guarantees parseable JSON but can change accuracy, so it is measured as its own condition (F-JSON-CD), not assumed free. TOON has no equivalent grammar in common serving stacks; that trade-off (fewer tokens vs guaranteed validity) is reported, and a TOON grammar is listed as future work.

## 6. Model and training

**Qwen3-VL-2B-Instruct, QLoRA on the language model only, vision encoder frozen, trained in fp16 on one Kaggle T4.** Qwen3-VL-4B-Instruct is the zero-shot bigger-model reference and the optional step up if budget remains.

### 6.1 Why this model

- Small enough for QLoRA on a 16 GB T4, and for a quantized CPU build.
- Supported in vLLM and, since late October 2025, in llama.cpp as GGUF, so both deployment paths exist ([Unsloth’s Qwen3-VL guide](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune/qwen3-vl-how-to-run-and-fine-tune)).
- Dynamic image resolution, which makes the visual-token study possible.

### 6.2 Training configuration (defaults in `config.yaml`)

| Setting | Default | Why |
| --- | --- | --- |
| Quantization | 4-bit NF4, double quantization | Standard QLoRA; fits base weights in about 1.5 GB |
| Compute dtype | fp16 | The T4 has no bf16 support |
| LoRA targets | q, k, v, o, gate, up, down projections in the language model | Most of the adaptation is learning the output format and field mapping, which lives in the language model |
| Frozen | Vision encoder and vision-language merger | Saves memory; ablation A3 tests unfreezing the merger |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | Common starting point; ablation A2 tests rank 8 and 64 |
| Loss | Assistant tokens only | Prompt and image tokens are masked out |
| Optimizer | Paged AdamW 8-bit, learning rate 2e-4, cosine, 3% warmup | Memory-light |
| Batch | Micro-batch 1–2, gradient accumulation to an effective 16 | Fits T4 memory; C10 measures the largest micro-batch |
| Epochs | Up to 3, best checkpoint by validation F1 | 800 receipts is small; overfitting is the main risk |
| Memory | Gradient checkpointing on | Needed at higher resolutions |

Libraries: `transformers`, `peft`, `bitsandbytes` and the plain transformers Trainer with our own collator (chosen in C10 over TRL’s `SFTTrainer`, because the collator already does the chat formatting and assistant-only loss, and keeping it in our code makes the masking testable). Fine-tuned models get a one-line instruction (configs/prompts/train\_json\_v1.txt, train\_toon\_v1.txt) instead of the long zero-shot prompt: the schema is learned from the targets, and the saved prompt tokens are saved on every request. Unsloth is the fallback if memory or speed is a problem; the plain stack comes first because every step is visible and explainable in an interview.

### 6.3 Checks before any real training run

- **Overfit test (C10):** 10 receipts, 100 steps. Training loss must approach zero and the model must reproduce those 10 targets exactly. If it cannot, the data pipeline is broken.
- **Label masking test:** a unit test asserts that only assistant tokens carry labels.
- **fp16 stability:** watch for NaN loss and overflow warnings. The fallback is a short paid run on a bf16-capable GPU on Modal, recorded in the build log.

### 6.4 Seeds

F-JSON is trained with 3 seeds and F-TOON with 1 (decided after C5). Results report the mean and the range across seeds, so a format difference smaller than seed noise is not claimed.

### 6.5 From adapter to deployable weights

1. **Merge.** Load the base model in fp16 (not 4-bit), merge the LoRA weights, and save. Merging into a 4-bit base loses precision.
2. **Post-merge check.** Validation F1 of the merged model must be within 0.5 points of the adapter-on-4-bit model. A larger gap is investigated and logged.
3. **GGUF for CPU.** Convert the merged model with llama.cpp’s converter (language model plus a separate vision projector file), then quantize to Q8\_0 and Q4\_K\_M. Validation F1 is measured for each quantization level; the CPU demo uses the smallest one within 2 points of fp16. Measured in C24 (validation, R4, Kaggle CPU): F16 GGUF 0.886, Q8\_0 0.880 (−0.6 points), Q4\_K\_M 0.858 (−2.9 points), so Q8\_0. The C24 script applied a stricter 1.0-point bar than this plan’s 2 points; both bars choose Q8\_0.
4. **Publish** adapters, merged weights and GGUF files to Hugging Face Hub with version tags and a model card.

## 7. Experimental conditions and ablations

**Nine conditions answer the four claims; ablations are ranked Must, Should and Could so the GPU budget cuts from the bottom.** C11 measures the real cost of one training run and this section is re-planned around it.

### 7.1 Main conditions (CORD)

| ID | System | Format | Answers claim | Priority |
| --- | --- | --- | --- | --- |
| B0-JSON | Qwen3-VL-2B zero-shot, schema plus one example in the prompt | JSON | 1, 2 | Must |
| B0-TOON | Same, with a TOON format description plus one example | TOON | 2 | Must |
| B1 | Qwen3-VL-4B zero-shot | JSON | 1 (bigger-model reference) | Should |
| B2 | PaddleOCR text in reading order, then Qwen3-VL-2B in text-only mode | JSON | 1 (the pipeline companies run today, same model size) | Must |
| B2-L | PaddleOCR, then a large hosted LLM through Project 2’s provider layer | JSON | 1 (ceiling for the OCR route) | Could |
| F-JSON | QLoRA adapter trained on JSON targets, 3 seeds | JSON | 1, 2, 3 | Must |
| F-TOON | QLoRA adapter trained on TOON targets, 1 seed (cut from 3 after C5), same data and budget | TOON | 2, 3 | Must |
| F-JSON-CD | F-JSON with schema-constrained decoding in vLLM | JSON | 2 (validity vs accuracy) | Must |
| F-SROIE | F-JSON retrained on SROIE with the release recipe (QLoRA, seed 1); F-TOON on SROIE only if TOON saves at least 15% of label tokens there (claim 2b’s bar) | Both | 1, 2 on a second schema | Should |

Everything except the format is held fixed between F-JSON and F-TOON: images, receipts, steps, learning rate, rank, seed set. That is what makes the format comparison clean.

### 7.2 Resolution sweep (claim 3)

Five `max_pixels` levels, R1 (highest) to R5 (lowest), spanning about 8× in visual tokens. Run at inference time on B0-JSON, F-JSON and F-TOON over CORD validation, then once on test at the chosen levels. Output: F1 against visual tokens and against latency, one curve per system.

### 7.3 Ablations

| ID | Change | Isolates | Priority |
| --- | --- | --- | --- |
| A1 | Train at the low resolution chosen in 7.2 instead of training high and inferring low | Whether the model can learn to read small images if trained on them | Should |
| A4 | Plain LoRA in fp16 instead of QLoRA | What 4-bit quantization costs in accuracy, and saves in memory and time | Must |
| A5 | Learning curve: train on 100, 200, 400 and 800 receipts | How much labelled data a company would need | Must |
| A2 | LoRA rank 8 and 64 | Sensitivity to adapter capacity | Could |
| A3 | Also train the vision-language merger | Whether adapting the vision side helps | Could |

**Cut rule:** if the budget runs short, drop Could items first, then Should, bottom up. Must items are never dropped; if they do not fit, the project waits for next week’s Kaggle quota rather than cutting them. After C5 showed TOON costs 3.6% more tokens than JSON on CORD, F-TOON was cut to one seed and the two freed training runs went to A4 and A5, which are now Must.

## 8. Production system

**One FastAPI service validates every extraction and talks to either backend through the same OpenAI-compatible client: vLLM on a Modal GPU for the recorded demo and load tests, llama.cpp on CPU measured on Kaggle (C24). The permanent public demo runs the same pipeline on a free Hugging Face ZeroGPU Space with transformers, since free CPU Spaces need a paid plan from July 2026 (C27).** Prometheus metrics and a Grafana dashboard cover both.

### 8.1 Architecture

```mermaid
flowchart LR
    U["Client or Gradio demo"] --> A["FastAPI /v1/extract<br/>limits, EXIF fix, resize to max_pixels"]
    A --> B{"Backend<br/>(OpenAI-compatible)"}
    B -- GPU --> V["vLLM on Modal<br/>base + JSON and TOON adapters"]
    B -- CPU --> L["llama.cpp on CPU (C24, not hosted)<br/>GGUF + vision projector"]
    V --> D["Decoder<br/>JSON or TOON to canonical"]
    L --> D
    D --> S["Schema check<br/>Pydantic"]
    S --> R["Business rules<br/>sums, tax, change"]
    R --> O{"All pass?"}
    O -- yes --> AC["accepted"]
    O -- no --> NR["needs_review<br/>with failed checks"]
    A -.-> M["/metrics<br/>Prometheus to Grafana"]
```

The two backends both expose an OpenAI-compatible chat endpoint, so the API needs one client class with a configurable base URL. A `MockBackend` replays recorded model outputs, so the whole service runs and is tested on the Mac with no model.

### 8.2 API contract

- `POST /v1/extract`: multipart image (JPEG or PNG, at most 20 MB; 5 MB until C23, which rejected 12 of 100 CORD test photos), optional `format` (`json` or `toon`, default from config). TOON is refused unless a TOON model is configured; optional constrained (JSON only). Wrong type or unreadable image: 415; too large in bytes or pixels: 413.
- Response: `status` (`accepted`, `needs_review` or `failed`), the canonical `receipt`, a list of `checks` with pass or fail and reason, `model_version`, and `usage` (visual tokens, output tokens, latency in ms).
- `GET /healthz` (process up), `GET /readyz` (backend reachable and model loaded), `GET /metrics` (Prometheus).
- **Retry policy:** on a parse failure, one retry. JSON retries with constrained decoding; TOON retries in JSON. A second failure returns `failed`. Retries are counted in metrics.

### 8.3 Validation and business rules

All rules are pure Python with a configurable tolerance for rounding:

1. Each line item: count × unit price = price, when all three are present.
2. Sum of line-item prices = subtotal.
3. Subtotal + tax + service − discount = total.
4. Cash paid − total = change.
5. Schema: known keys only, correct nesting, numeric fields parse as numbers.

**Measured like a classifier (claim 4).** Ground truth: a receipt is “wrong” if any field is wrong. We report the flag rate, precision (flagged receipts that really are wrong) and recall (wrong receipts that get flagged). Real receipts have discounts and rounding that break naive rules, so C3 first measures how often the **gold labels** themselves fail each rule. A rule that fails on more than 5% of gold labels is loosened or dropped, and that is logged.

### 8.4 Serving backends

|  | GPU path | CPU path |
| --- | --- | --- |
| Engine | vLLM, OpenAI-compatible server | llama.cpp `llama-server`, OpenAI-compatible |
| Weights | Base model plus both LoRA adapters, selected per request by model name (merged models as fallback if vLLM’s LoRA support for Qwen3-VL falls short) | Merged model as GGUF (Q8\_0, chosen in C24; Section 6.5) plus vision projector |
| Host | Modal, scales to zero, per-second billing | Hugging Face Space on ZeroGPU, free (the free CPU tier became paid in July 2026; C27) |
| Lifetime | Up for the load tests and demo video, then stopped | Permanent public demo |
| Extra | Schema-constrained decoding available | Slow; the UI states expected wait time |

The GPU type on Modal (T4 or L4) is chosen in C21 by cost per 1,000 receipts, measured, not assumed. Free Spaces may sleep when idle; C22 checks the current free-tier behaviour and the demo page says if a cold start is expected.

### 8.5 Observability and dashboard

The API exports Prometheus metrics: request count by status, end-to-end and model latency histograms, visual and output token histograms, parse failures, retries, rule failures by rule, `needs_review` rate, and the model version. vLLM exports its own metrics (queue length, cache use, throughput), scraped alongside.

The Grafana dashboard is committed as JSON and provisioned automatically, with panels for p50 and p95 latency, throughput, review rate over time, rule failures by rule, tokens per receipt by format, and errors. One alert rule as an example: review rate above a threshold for an hour.

- **During the GPU phase:** `docker compose up` on the Mac runs Prometheus and Grafana, scraping the Modal endpoint (protected by a token). The load test and the dashboard are recorded together for the video.
- **Permanent demo:** the Space has a small built-in stats tab (recent latency, review rate, request count) so anyone can see live behaviour without a monitoring stack. Hosting the full Grafana dashboard permanently (for example on Grafana Cloud’s free tier) is an open decision; check current free-tier limits first.

### 8.6 CI/CD and model registry

- **Every push:** lint, unit tests on synthetic fixtures, the API with `MockBackend`, and a **replay test**: committed model outputs from the last evaluation are run through decoder, schema and rules. Parser or rule regressions fail the build with no GPU needed.
- **Every tag:** build and push Docker images to GitHub Container Registry, and deploy the Space app.
- **Accuracy gate:** a manually triggered workflow runs a 50-receipt golden set (from CORD validation) against a deployed endpoint. A release is blocked if F1 falls more than 1 point below the last release, whose score is stored in `results/releases.json`.
- **Model registry:** Hugging Face Hub repos for adapters, merged weights and GGUF files, tagged by version; every API response carries the version it was served with.

### 8.7 Load testing

Locust scenarios against the GPU endpoint at 1, 4, 16 and 32 concurrent users, and against the CPU endpoint at 1 and 2. Reported per scenario: throughput (receipts per second), p50 and p95 latency, error rate and cost per 1,000 receipts. Each scenario runs once with the JSON adapter and once with TOON, which tests whether fewer output tokens become real latency savings (claim 2’s practical side); the effect should be largest on CPU, where decoding is slowest. Update (C27): no CPU endpoint is hosted, since CPU Spaces need a paid plan from July 2026, so the CPU scenarios and TOON on CPU are dropped (Aditi, 2026-12-26); CPU speed is C24’s Kaggle measurement (about 45 s per receipt for Q8\_0 on 4 vCPUs). On the GPU, TOON was slower than JSON at every concurrency (C26).

### 8.8 Privacy and safety

Receipts carry personal data (names, card digits, phone numbers). Images are processed in memory and never stored; logs keep only a hash of the image. The GPU endpoint needs an API key; the public demo is rate-limited per IP and rejects files over the size limit or of the wrong type.

## 9. Evaluation protocol

**The headline number is field-level F1 on the 100 CORD test receipts, compared between conditions on the same receipts with paired bootstrap intervals.** Every threshold below is committed before any test-set run, so the analysis is effectively pre-registered, as in Projects 2 and 3.

### 9.1 Evaluation samples

| Sample | Size | Used for |
| --- | --- | --- |
| CORD validation | 100 receipts | Every decision: prompts, hyperparameters, checkpoints, resolution, format settings, which adapter to deploy |
| Golden set | 50 of the CORD validation receipts | CI accuracy gate and deployment smoke checks |
| CORD test | 100 receipts | Reported numbers; each condition run once |
| SROIE test | 347 receipts | Second-benchmark numbers; run once |
| Indian OOD set | \~50 receipts | Generalisation numbers and case studies; run once, after everything is frozen |

### 9.2 Metrics

- **Accuracy:** field-level F1 (headline), per-group F1, normalised tree-edit-distance accuracy, exact-match rate per receipt.
- **Format reliability:** parse-failure rate, schema-violation rate, retry rate.
- **Cost:** visual tokens, output tokens, latency (time to first token and total), cost per 1,000 receipts per backend.
- **Validation layer:** flag rate, precision and recall of `needs_review` against “receipt has any wrong field”.
- **Failure taxonomy:** counts of each failure mode in Section 3.4 for the main conditions, hand-checked on 30 receipts per condition.

### 9.3 Pre-registered decision rules

| Claim | Supported if | Falsified if |
| --- | --- | --- |
| 1. Fine-tuning beats zero-shot and OCR | F-JSON F1 ≥ B0-JSON + 5 points and ≥ B2 + 3 points, with paired 95% intervals excluding 0 | F-JSON − B0-JSON < 2 points |
| 2a. A zero-shot TOON gap exists | B0-TOON F1 ≥ 3 points below B0-JSON | B0-TOON within 1 point of B0-JSON (then there is no gap to close, and 2b is reported descriptively) |
| 2b. Fine-tuning closes it | F-TOON within 1.5 points of F-JSON and ≥ 25% fewer output tokens | F-TOON > 3 points below F-JSON, or < 15% token saving |
| 3. Visual tokens can be cut | A level with ≤ 50% of R1’s visual tokens keeps F-JSON within 2 points of R1 | Every level at ≤ 50% of R1’s tokens costs > 5 points |
| 4. Rules catch wrong extractions | `needs_review` recall ≥ 50% at precision ≥ 70% for F-JSON on CORD test | Precision < 50% |

Results between the two columns are reported as inconclusive, with the numbers. Claim 2b’s token criterion was measured on the labels in C5 and failed (−3.6%, falsified below +15%); its accuracy criterion is reported from a single F-TOON seed, so without a seed range.

### 9.4 Statistics

- 95% bootstrap intervals with 1,000 resamples **over receipts**, not fields, because fields within a receipt are correlated.
- Paired comparisons on the same receipts. For fine-tuned conditions, per-receipt scores are averaged over the 3 seeds before bootstrapping, and the seed range is reported alongside.
- 100 test receipts give wide intervals; every number states its sample size, and the writeup says so plainly.
- Each test set is used once for the final run. Any re-run after a bug fix is logged in the build log with the reason.

### 9.5 Verdicts on the test set (C21)

Claim 1 is supported and claim 2b falsified; 2a, 3 and 4 are inconclusive. Test set: CORD 100 receipts, SROIE 347. Differences in F1 points, paired 95% bootstrap intervals over receipts; F-JSON is per-receipt averaged over its 3 seeds (9.4).

| Claim | Verdict | Evidence (test) |
| --- | --- | --- |
| 1. Fine-tuning beats zero-shot and OCR | Supported | F-JSON 0.863 (seeds 0.852–0.876); vs B0-JSON +41.2 \[+37.8, +44.4\]; vs B2 +49.9 \[+45.5, +54.1\]; vs the 4B model +15.1 \[+11.7, +18.1\] |
| 2a. A zero-shot TOON gap exists | Inconclusive | B0-JSON minus B0-TOON −6.5: TOON scored higher zero-shot, with 35% parse failures; neither column of the rule applies |
| 2b. Fine-tuning closes it | Falsified | F-TOON minus F-JSON −3.0 \[−6.1, −0.2\]; output-token saving −1.9% (bar +25%, falsified below +15%) |
| 3. Visual tokens can be cut | Inconclusive | cheapest level at ≤ 50% of R1’s tokens: R4, −4.1 points at 36% of the tokens (R1 0.843, R4 0.802; bar 2, falsified above 5); one seed. R3 (56% of the tokens) lost nothing on test but is above the 50% line |
| 4. Rules catch wrong extractions | Inconclusive | recall 39% at precision 97% (mean of 3 seeds; bar 50% at 70%); the served model at R4: 44% at 96% |

Also measured: constrained minus free decoding at R4 +1.8 \[−0.2, +5.6\]; SROIE, F-SROIE minus zero-shot +8.4 \[+7.0, +9.9\] (0.898 against 0.814). The R4 loss sits in the add-on sub-items: their F1 falls from about 0.45 at R2 to 0.21–0.37 at R4, so the cheapest resolution loses the smallest print. The serving resolution stays R4, chosen on validation; changing it on test numbers would leak the test set. Source: results/c21/verdicts.json, recomputed by scripts/smoke\_c21.py from the committed test runs.

## 10. Stack, compute and cost

**Training and evaluation fit in Kaggle’s free 30 GPU hours a week; the only spend is Modal beyond its $30 monthly credit and a few hosted-LLM calls.** C2 and C11 measure real numbers and replace the estimates here.

### 10.1 Dependencies

| Package | Purpose |
| --- | --- |
| `transformers`, `peft`, `bitsandbytes`, `trl`, `accelerate` | Model loading, QLoRA, supervised fine-tuning |
| `qwen-vl-utils` (if needed by the processor) | Image preprocessing for Qwen VL |
| `datasets`, `pillow` | Data loading and image handling |
| `paddleocr` | OCR baseline B2: PaddleOCR 3.8.0 with paddlepaddle 3.3.1 on CPU, PP-OCRv6 medium detection and recognition, in its own virtualenv (checked on PyPI 2026-12-21) |
| TOON reference encoder (Python port chosen in C5) | TOON encode and decode |
| `vllm` | GPU serving, constrained decoding, batched evaluation |
| `llama.cpp` (binary or `llama-cpp-python`) | GGUF conversion, CPU serving |
| `fastapi`, `uvicorn`, `pydantic`, `httpx` | API, schema, backend client |
| `prometheus-client` | Metrics |
| `gradio` | Demo UI on the Space |
| `modal` | GPU deployment |
| `locust` | Load testing |
| `scipy`, `numpy` | Bootstrap and Hungarian matching |
| `pytest`, `ruff` | Tests and lint |

All versions pinned in C1. Qwen3-VL needs a recent `transformers`; the Kaggle image’s preinstalled versions are overridden by the pinned locks, as in Project 3. The GPU-side lock (\`requirements-train.txt\`) deliberately leaves out torch and its CUDA packages, so the image’s own CUDA build of torch is used. vLLM 0.35.0 pins torch 2.14 and transformers below 5.26, so on Kaggle it lives in its own virtualenv and serves over HTTP (C6). Serving dependencies (`vllm`, `llama.cpp`) live in separate Docker images so the training environment stays light.

### 10.2 Compute budget

- **Kaggle:** measured in C2: Python 3.13.16, torch 2.11.0+cu130, 2× Tesla T4 (15.6 GB each, compute capability 7.5), 4 CPUs, 33.7 GB RAM, 20.9 GB free disk; 30 GPU hours a week. Every long job checkpoints and resumes. torch reports bf16 as supported on the T4, but compute capability 7.5 has no native bf16, so training stays in fp16.
  - **Model footprint (C2):** Qwen3-VL-2B in 4-bit peaks at 1.60 GB after loading and 1.66 GB after one generation, leaving most of the T4 free for training activations. Loading took 51 s including the 4.26 GB first download.
  - **Generation speed (C2):** one greedy `transformers` generation of 109 tokens took 17.6 s (about 6 tokens per second, first call, warm-up included). At that rate one evaluation pass over 100 receipts would take over an hour, so evaluation runs through vLLM (C6), and the 4-bit model is used for training memory, not for evaluation speed. Measured in C6: vLLM in fp16 reaches about 112 output tokens per second across concurrent requests on one T4, roughly 5 minutes per 100 validation receipts at the R2 pixel cap; its separate environment takes about 9 GB of the 20.9 GB working disk.
- **Training cost:** unknown until C11 times one F-JSON run. The 7 Must training runs (F-JSON × 3, F-TOON × 3, plus the overfit test) are scheduled first; Should and Could runs fill later weeks.
- **Evaluation:** batched with vLLM on the T4 where possible, which is much faster than generating one receipt at a time with `transformers`. Predictions are cached by (model version, prompt hash, image hash, max\_pixels), so nothing is generated twice.
- **Modal:** the Starter plan includes $30 a month of compute credit with per-second billing ([Modal pricing](https://modal.com/pricing)). The GPU phase (deploy, load test, video) targets that credit; check current GPU prices on the pricing page before C21.
- **Hosted LLM:** pre-labelling the Indian set and the optional B2-L baseline go through Project 2’s provider layer on DeepInfra; a few hundred calls.
- **Hugging Face:** free account for the Space and model repos.

## 11. Repository structure

The package under `src/rvlm/` holds all logic; `notebooks/` holds only Kaggle drivers; `deploy/` holds everything needed to run the service; `configs/` holds every tunable value.

```
receipt_vlm/
├── README.md                  # thesis first, results table, demo link, architecture
├── REFERENCE.md               # this document, exported from the doc
├── MODEL_CARD.md              # intended use, data, metrics, limits, privacy
├── pyproject.toml
├── requirements.txt           # pinned, training and eval
├── configs/
│   ├── config.yaml            # paths, splits, training, sweep levels, thresholds
│   ├── prompts/               # versioned prompts, hashed into results
│   └── rules.yaml             # business-rule tolerances
├── src/rvlm/
│   ├── data/                  # CORD, SROIE, Indian set loaders; canonical schema; splits
│   ├── formats/               # JSON and TOON codecs, round-trip, token counting
│   ├── baselines/             # zero-shot, OCR pipeline
│   ├── train/                 # collator, label masking, QLoRA trainer, merge, GGUF export
│   ├── infer/                 # batched inference, prediction cache, backends
│   ├── eval/                  # normaliser, matcher, F1, TED, bootstrap, tables, plots
│   ├── validate/              # Pydantic schema, business rules, review routing
│   ├── serving/               # FastAPI app, OpenAI-compatible client, MockBackend, metrics
│   └── llm/                   # hosted-LLM provider + cache, ported from Project 2
├── deploy/
│   ├── docker/                # api, vllm, llamacpp Dockerfiles
│   ├── compose/               # docker-compose: api + backend + prometheus + grafana
│   ├── grafana/               # dashboard JSON and provisioning
│   ├── modal_app.py           # GPU deployment
│   └── space/                 # Hugging Face Space app (Gradio, transformers on ZeroGPU)
├── loadtest/                  # Locust scenarios
├── .github/workflows/         # ci.yml, release.yml, eval-gate.yml
├── notebooks/                 # Kaggle drivers only
├── scripts/                   # smoke_cNN.py per commit
├── tests/                     # synthetic fixtures; replayed model outputs
├── annotations/               # Indian set labels, labelling guide, failure-mode hand checks
└── results/                   # metrics JSON, figures, releases.json
```

Synthetic fixtures are receipt images rendered in code (text drawn onto a blank image) with their labels. They are ugly, but they let every commit’s tests run on a clean clone, including the serving path through `MockBackend`.

## 12. Commit plan

**31 commits in 8 phases, each a logical unit with passing tests; GPU and deployment commits also have a smoke run whose output you paste back.** Phases 0–5 are the research; Phase 6 is the production build; every phase exit is a shippable checkpoint.

### Phase 0 — Foundations

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C1 | Scaffold: package, pinned requirements, `config.yaml`, README thesis, synthetic receipt fixture generator | Clean-venv install; `pytest` green | Local |
| C2 | Kaggle driver; load Qwen3-VL-2B in 4-bit on the T4; one inference; tokens-per-image curve; memory and session limits | Inference returns text; numbers written into Sections 5.3 and 10.2 | Kaggle |

**Exit:** the package installs on Kaggle at a pinned commit and the model runs.

### Phase 1 — Data, scoring and formats

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C3 | CORD v2 loader, canonical schema, frozen splits; EDA: field frequencies, sub-items, image sizes, number formats, how often gold labels fail each business rule | Split sizes and EDA numbers written into Section 4; split IDs committed | Local |
| C4 | Normaliser, item matcher, field F1, tree-edit-distance accuracy | Hand-built cases (missing, hallucinated, misread, merged items) score as expected; perfect prediction scores 1.0 | Local |
| C5 | JSON and TOON codecs; delimiter and non-uniform-item decisions; token statistics per format on train | Every train target round-trips exactly; token saving per receipt recorded | Local |

**Exit:** a fixed scorer and two lossless formats, with the expected token saving known before any model runs.

### Phase 2 — Baselines

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C6 | Batched inference harness (vLLM on T4), prediction cache, resumable runs | Second identical run makes zero model calls | Kaggle |
| C7 | B0-JSON and B0-TOON; prompt iteration on validation only | Validation F1, parse rate and tokens recorded; prompts frozen and hashed | Kaggle |
| C8 | B2: PaddleOCR then text-only Qwen3-VL-2B | Validation F1 recorded; OCR text cached | Kaggle |
| C9 | B1: Qwen3-VL-4B zero-shot (Should) | Validation F1 recorded | Kaggle |

**Exit:** the numbers fine-tuning has to beat.

### Phase 3 — Training

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C10 | Collator, label masking, QLoRA trainer; overfit test on 10 receipts | Label-mask unit test; the 10 targets reproduced exactly | Kaggle |
| C11 | F-JSON, seed 0; timing; budget re-plan of Section 7 | Validation F1; GPU hours per run written into Section 10.2 | Kaggle |
| C12 | F-TOON, seed 0 | Validation F1 and output tokens vs F-JSON | Kaggle |
| C13 | Seeds 1 and 2 for F-JSON (F-TOON stays at one seed after C5) | Seed range reported | Kaggle |
| C14 | Merge into fp16 base, post-merge check, push to Hugging Face Hub | Merged F1 within 0.5 points of adapter | Kaggle |

**Exit:** two trained, versioned models with validation numbers.

### Phase 4 — Efficiency, decoding and validation

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C15 | Resolution sweep R1–R5 on validation | F1 vs visual tokens curve; serving resolution chosen | Kaggle |
| C16 | F-JSON-CD: schema-constrained decoding | Parse rate and F1 vs F-JSON | Kaggle |
| C17 | Validation layer: schema, business rules, review routing; tolerances set from training labels, checked on validation labels and predictions | Rules pass ≥ 95% of gold labels; flag precision and recall on validation | Local |
| C18 | Ablations A1, A4, A5 (C18; A2, A3 not run); switching the release to the A4 model tried and rejected by the serving check (C18.1); SROIE loader and F-SROIE | Each ablation’s table; cut items logged | Kaggle |

**Exit:** every setting frozen on validation.

### Phase 5 — Evaluation (test sets used once)

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C19 | Freeze configs; run all conditions on CORD and SROIE test | All predictions cached and committed as replay fixtures | Kaggle |
| C20 | Cut on 2026-12-25 for time (SROIE is the out-of-distribution check instead). Was: Indian OOD set: port Project 2’s LLM provider and cache for pre-labelling; collect, redact, pre-label, hand-correct, run (collection can start any time earlier) | Labels committed; F1 and case studies | Local + Kaggle |
| C21 | Bootstrap intervals, decision rules from 9.3, failure taxonomy hand checks | Every claim marked supported, falsified or inconclusive | Local |

**Exit:** the numbers exist, whatever they say.

### Phase 6 — Production

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C22 | FastAPI service, OpenAI-compatible client, `MockBackend`, retry policy, Prometheus metrics | API tests pass with the mock; `/metrics` exposes every metric in 8.5 | Local |
| C23 | Docker images; docker-compose with Prometheus and Grafana; dashboard JSON | `docker compose up` shows live panels from mock traffic | Local |
| C24 | GGUF conversion and quantization; llama.cpp backend | F1 per quant level; same outputs through the API as through the harness on 20 receipts | Kaggle + Local |
| C25 | Modal deployment: vLLM with both adapters, API in front | Golden-set F1 through the live endpoint matches C19 within 1 point | Modal |
| C26 | Locust load tests; record dashboard and demo video; stop the GPU app | Throughput, p50/p95 and cost per 1,000 receipts per scenario; video saved | Modal + Local |
| C27 | Hugging Face Space on ZeroGPU: Gradio + transformers, stats and about tabs, parity check against the vLLM deployment (planned CPU Space and CPU load test dropped: CPU Spaces need a paid plan since July 2026) | Public URL works from a fresh browser; CPU latency recorded | HF Space |
| C28 | GitHub Actions: CI with replay test, release to GHCR and Space, eval gate; `releases.json` | A deliberately broken rule fails CI; the gate blocks a worse model | GitHub |

**Exit:** a public demo anyone can try, plus recorded GPU numbers.

### Phase 7 — Shipping

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C29 | Figures and case studies: a clean receipt, a TOON win, a flagged wrong total, an Indian receipt failure | Each figure readable alone, with a caption | Local |
| C30 | Writeup, model card, README with results table, demo link and video | A new reader can state the four claims | Local |
| C31 | Cleanup; clean-clone reproduction on synthetic fixtures | `pytest` green from a fresh clone | Local |

## 13. Risks

| Risk | Mitigation |
| --- | --- |
| The zero-shot base model is already strong, so fine-tuning gains are small | Claim 1’s thresholds are pre-registered; a small gain is reported honestly. The story shifts to cost: a fine-tuned 2B model matching a 4B model or an OCR pipeline at lower cost |
| fp16 training on the T4 is unstable (NaN loss) | Watch for overflow from the first steps; fall back to a short bf16 run on a Modal GPU and log it |
| Kaggle quota runs out mid-plan | Must, Should, Could priorities (Section 7.3); checkpoints resume across sessions; wait for the weekly reset rather than cut Must items |
| Receipt items are too non-uniform for TOON’s table layout | C5 measures coverage before training; option A (pad empties) keeps the table; if the saving is small, that is itself a finding |
| vLLM’s LoRA support does not cover Qwen3-VL as needed | Serve two merged models instead of two adapters |
| Converting the fine-tuned model to GGUF fails or loses accuracy | Measure F1 per quant level; fall back to Q8\_0, or to `transformers` on CPU with a clear latency warning |
| CPU inference on the free Space is too slow to be usable | Lowest resolution that passes claim 3, smallest acceptable quant, TOON output; the UI states the expected wait |
| Business rules fire on correct receipts (discounts, rounding) | Gold-label audit in C3 and per-check tolerances set on the 800 training labels in C17 and checked on validation labels; rules that misfire on gold labels are loosened or dropped |
| 100 CORD test receipts give wide intervals | Paired bootstrap; SROIE’s 347 receipts as a second check; sample sizes stated everywhere |
| Modal costs exceed the free credit | GPU phase is short and planned; load tests have fixed durations; the app is stopped right after the video |
| Personal data in the Indian set | Redact before images leave the phone; publish images only by choice |
| Scope creep | Out of scope: Kubernetes, multi-page invoices, handwriting, a TOON decoding grammar, a labelling UI. Listed as future work |

## 14. Resume bullets and interview narrative

### 14.1 Resume bullets

Draft now, fill numbers only when measured. **Every bracketed placeholder is currently false and must not appear on a resume until it exists.**

1. Fine-tuned Qwen3-VL-2B with QLoRA on a single T4 to extract structured data from receipt images, improving field-level F1 on CORD from \[X\] (zero-shot) and \[Y\] (OCR + LLM pipeline) to \[Z\].
2. Measured before training that TOON, a format promoted for saving tokens, costs 3.6% more output tokens than minified JSON on CORD receipts (break-even at about four line items), then checked whether fine-tuning lets the model write it as accurately as JSON \[result\], and showed that cutting visual tokens by \[X%\] cost \[Y\] F1 points.
3. Deployed the model end to end: FastAPI with schema and arithmetic validation routing \[X%\] of wrong extractions to human review, vLLM on serverless GPU (\[X\] receipts/s, p95 \[Y\] s), a public llama.cpp CPU demo, Prometheus/Grafana monitoring, and CI with an accuracy gate.

### 14.2 Interview narrative

**“Walk me through the project.”** Companies process receipts and invoices at scale and pay per token. I fine-tuned a small open vision model to read receipts into structured data, then asked three questions tutorials skip: what format should it write, how much image detail does it need, and how do you catch it when it is wrong. Then I deployed it on GPU and CPU with monitoring. \[Results.\]

**“Why not just use GPT or Gemini?”** For a company processing millions of documents, cost, latency, data privacy and vendor lock-in matter. A fine-tuned 2B model runs on hardware you control. I measured the cost per 1,000 receipts rather than asserting it.

**“Why QLoRA?”** It fits training on a free 16 GB GPU by storing base weights in 4-bit while training small adapters in higher precision. I also measured what the quantization cost against plain LoRA. \[A4 numbers.\]

**“What is TOON and why test it?”** It writes the keys of repeated items once, like a CSV header, so receipts with many line items need fewer output tokens. Prior benchmarks found models generate it less accurately than JSON because they never saw it in training. Fine-tuning is exactly the fix for that, so I tested it. \[Result.\]

**“How do you know when the model is wrong in production?”** Receipts check themselves: items add up to a subtotal, subtotal plus tax is the total. Those rules route suspicious extractions to review, and I measured their precision and recall like a classifier.

**“How did you deploy it?”** Same API, two backends: vLLM on a serverless GPU for throughput, llama.cpp on a free CPU for an always-on demo. Monitoring tracks latency, tokens and review rate; CI blocks a release if accuracy drops on a golden set.

**“How does this connect to your other work?”** Meghnad turns call audio into structured insights; this turns images into structured data. Projects 2 and 3 never trust an LLM’s output without an outside check, and this project applies the same idea with arithmetic validation.

**“What failed?”** \[Fill from C21: the weakest claim, the worst Indian-receipt failure, and anything that broke during deployment.\]

## 15. Reading list

**Read closely before Phase 1:**

- [Token-Oriented Object Notation vs JSON: A Benchmark of Plain and Constrained Decoding Generation](https://arxiv.org/abs/2603.03306) — Matveev, Feb 2026. The result this project tries to overturn with fine-tuning.
- [TOON specification and benchmarks](https://github.com/toon-format/toon) — know the table syntax, delimiters, and when the format falls back.
- [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631) — architecture, image resolution handling, model sizes.

**Read for implementation (titles from memory; confirm details before citing):**

- Dettmers et al., 2023, “QLoRA: Efficient Finetuning of Quantized LLMs” — NF4, double quantization, paged optimizers.
- Hu et al., 2021, “LoRA: Low-Rank Adaptation of Large Language Models”.
- Kim et al., 2022, “OCR-free Document Understanding Transformer” (Donut) — the CORD metric.
- Park et al., 2019, “CORD: A Consolidated Receipt Dataset for Post-OCR Parsing”.
- Huang et al., 2019, ICDAR 2019 Competition on Scanned Receipt OCR and Information Extraction (SROIE).
- Kwon et al., 2023, “Efficient Memory Management for Large Language Model Serving with PagedAttention” (vLLM).
- [Unsloth’s Qwen3-VL run and fine-tune guide](https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune/qwen3-vl-how-to-run-and-fine-tune) — practical settings and GGUF notes.

**Read for positioning (skim):**

- [Notation Matters: A Benchmark Study of Token-Optimized Formats in Agentic AI Systems](https://arxiv.org/abs/2605.29676) — Kutschka & Geiger, May 2026.
- Tam et al., 2024, “Let Me Speak Freely?” on format restrictions and LLM accuracy (title from memory; confirm).
- [vLLM LoRA adapters documentation](https://docs.vllm.ai/en/stable/features/lora/) — serving and dynamically loading adapters.

## 16. Progress tracker, open decisions and build log

| Phase | Commits | Status | Exit criterion |
| --- | --- | --- | --- |
| 0 — Foundations | C1–C2 | Done | Package installs on Kaggle; model runs on the T4 |
| 1 — Data, scoring and formats | C3–C5 | Done | Fixed scorer; lossless JSON and TOON; expected token saving known |
| 2 — Baselines | C6–C9 | Done | Zero-shot and OCR numbers on validation |
| 3 — Training | C10–C14 | Done | Two trained, merged, versioned models |
| 4 — Efficiency, decoding and validation | C15–C18 | Done | Every setting frozen on validation |
| 5 — Evaluation | C19–C21 | Done | Decision rules applied on test sets |
| 6 — Production | C22–C28 | Not started | Public CPU demo; recorded GPU load test and video; CI live |
| 7 — Shipping | C29–C31 | Not started | Writeup, model card, README, clean-clone reproduction |

**Open decisions** (settle each at the commit named):

- [ ] TOON delimiter and non-uniform-item handling (C5)
- [x] Final `max_pixels` for training and serving: decided in C15, train at R2 (1,247,232 pixels) and serve at R4 (441,344 pixels
- [ ] Which adapter the CPU demo serves: JSON or TOON (after C21)
- [ ] Modal GPU type, T4 or L4, by measured cost per 1,000 receipts (C25)
- [ ] Permanent hosted Grafana dashboard (for example Grafana Cloud free tier) or the Space’s stats tab only (C27)
- [ ] Whether to publish the Indian receipt images or only their labels (C20)
- [ ] SROIE source and licence: Kaggle mirror urbikn/sroie-datasetv2 (2026-12-25), no stated licence, research use only; CORD is CC BY 4.0, confirmed in C3
- [ ] When to start Project 4 relative to Projects 2 and 3, which are still in progress

**Build log** (newest first):

| Date | Commit | What happened |
| --- | --- | --- |
| 2026-12-27 | C27.1 (code; redeploy pending) | The demo video on the Space, and a Demo section in the README. Aditi decided (2026-12-27) that the Hugging Face pages show the demo and the video only: no separate static results page, and no explanation of the CPU plan there (it stays recorded in this document, C27). The about tab drops the CPU and GGUF paragraph; its numbers now come from C19 and C26 only, and a test checks it mentions neither CPU, llama.cpp, GGUF nor a paid plan. scripts/make\_demo\_video.py turns the 462 MB screen recording into data/c27/demo.mp4: H.264 at CRF 26 (preset veryfast), at most 1920 px wide, 30 frames per second, no sound, index at the start so a browser plays it while downloading; ffmpeg from imageio-ffmpeg 0.7.0 (added to requirements-space.txt; its macOS arm64 wheel bundles ffmpeg 7.1), falling back to Apple’s hardware encoder at 2 Mbit/s if libx264 is missing; it refuses a result over 100 MB. smoke\_c27 copies the MP4 into the Space as demo.mp4 when present, and the app shows it in a Demo video tab; the Space README says so. README.md: status brought up to C27 and a Demo section linking the live Space and the video file (huggingface.co/spaces/Aditibaheti/receipt-vlm-demo/resolve/main/demo.mp4). The recording stays outside git. 848 tests pass, 13 skipped; the conversion ran in the sandbox on the low-resolution copy (236 s of video, 1.8 MB at 640 × 400). |
| 2026-12-26 | C27 (e5a52bd; Space live) | Public demo on a Hugging Face ZeroGPU Space. Plan change: since July 2026 Hugging Face requires a paid plan (PRO, $9 a month) for new Gradio and Docker Spaces on CPU hardware (its Spaces overview: free accounts keep static Spaces and up to 2 Gradio Spaces on ZeroGPU; ZeroGPU needs an account older than 30 days and gives each visitor a daily GPU allowance, 2 minutes unauthenticated, 5 signed in). Aditi chose ZeroGPU for the live demo (in C27.1 she settled that the Hugging Face pages show the demo and the video only, without the CPU explanation, which stays here). ZeroGPU lends a GPU to one Python call at a time and supports only the Gradio SDK, so neither llama.cpp nor vLLM fits: the Space runs the released merged model (Hub revision 4a820b8e) with transformers in fp16, one request at a time. Dropped with it: the CPU load test of 8.7 and TOON on the CPU (Aditi, before this commit; on the GPU TOON wrote the same tokens and was slower, C26). The C24 GGUF stays measured, not hosted. Code: rvlm.serving.local.TransformersBackend (loaded on the CPU, then moved with .to(device) at import time, as ZeroGPU asks); Backends gains a local backend with no constrained decoding, so the Space never retries a JSON parse failure with constrained decoding and refuses constrained requests (400). rvlm.serving.space: the Gradio page (photo in; status, items, totals, checks with which ones route, full response; examples from CORD test under CC BY 4.0; queue of 1, at most 16 waiting; upload cache cleared of files older than an hour; image\_mode=None so Gradio passes the uploaded file untouched, since with its default it re-encodes some photos), a stats tab (counts and latency in memory only) and an about tab whose every number is read from results/c19, c24 and c26 and which states the change. space/app.py wraps the handler in spaces.GPU(duration=30); space/requirements.txt pins torch 2.11.0 (ZeroGPU supports 2.8 to 2.13) and transformers 5.27.1 as in training; gradio 6.34.0 from the README’s sdk\_version (it now accepts pillow 13, so C2’s conflict is gone). scripts/smoke\_c27.py (Mac): builds the Space folder (app, requirements, src/rvlm, configs, C17 rule settings, three CORD test photos, about.md, README with frontmatter), creates the Space (Gradio SDK, zero-a10g hardware, public) and uploads it, waits until RUNNING (prints build or run logs otherwise), then sends the first 20 CORD test photos through the Space’s API with gradio\_client. Rule fixed before running: the Space’s field F1 on those 20 is within 2.0 points of the vLLM deployment’s answers to the same photos in C25 (both scored again with the same scorer and labels; 2.0 rather than C25’s 1.0 because 20 receipts, not 100, and a different engine and GPU). Answers are cached, so a run stopped by the daily allowance resumes. requirements-space.txt: gradio 6.34.0, gradio\_client 2.7.2 (resolve with every other lock). 845 tests pass, 13 skipped; the built Space ran end to end in the sandbox with Gradio and its API, only the model and ZeroGPU replaced by fakes; TransformersBackend generated with a tiny Qwen3-VL on the CPU. First deploy (Mac, 846 tests passed): the Space built in 62 s, then stopped at start: Qwen3-VL’s processor loads a video processor that needs torchvision, which space/requirements.txt lacked (the sandbox’s torch environment had it, so the tiny-model test could not see it). Fixed: torchvision 0.26.0, torch 2.11’s pair, with a test that the two stay paired. Also changed before the second deploy: only the model call is wrapped in spaces.GPU, and the stats are counted outside it, because ZeroGPU may run the wrapped call in a worker process, where the counts would be lost. Second deploy passed: built in 65 s, running at 95 s on zero-a10g (ZeroGPU), https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo. Parity on the first 20 CORD test receipts: Space F1 0.7908, vLLM (C25) 0.7908, difference 0.00 points (rule: within 2.0); all 20 receipts identical to the vLLM deployment’s, so transformers fp16 on ZeroGPU and vLLM fp16 on a T4 gave the same greedy outputs here; 15 accepted, 5 needs\_review, as in C25. Latency per receipt seen by a client, including the queue and the GPU being attached: p50 10.8 s, max 25.6 s; model time p50 2.8 s (C25 on the T4: 5.6 s under load). |
| 2026-12-26 | C26 (50f84d2; run on Modal; GPU app stopped) | Load tests against the live Modal endpoint, monitoring, the demo video, stopping the GPU app. loadtest/locustfile.py (Locust 2.48.0, requirements-load.txt; standard library and Locust only, because Locust patches sockets with gevent): closed loop, each simulated user sends a receipt, waits for the answer and sends the next, so N users means N receipts in flight; every request is appended to a JSON-lines log (start, end, HTTP code, status, retry, output tokens, model time). rvlm.deploy.loadtest: the REFERENCE 8.7 scenarios (1, 4, 16 and 32 users, each once as JSON and once as TOON, alternating at each concurrency so drift hits both alike), 120 s each with the first 20 s dropped; latency (p50/p95/p99, nearest rank) over requests that started in the window, which Locust lets finish; throughput = HTTP-200 answers that finished in the window / its length; error rate; output tokens; cost per 1,000 receipts = 1,000 / throughput × Modal’s per-second T4 price (modal.com/pricing, read 2026-12-26: $0.000150/s), also with an assumed 2 cores and 12 GiB for the host (the container requests no CPU or memory, so Modal bills what it uses, which the client cannot see; the Modal bill checks it). The 100 CORD test photos are turned upright and resized to R4 on the Mac before sending (JPEG q95; the API’s own resize is then a no-op), so the test measures the server, not a home upload. No pass/fail threshold on the numbers: they are measurements. Expectation written before the run: TOON is not faster than JSON, because the trained model writes TOON 3.8% longer (C12). Checks: every scenario answered at least 5 requests in its window; no request refused for the key. Monitoring: deploy/compose/docker-compose.modal.yml runs Prometheus and Grafana only (same images, dashboard and datasource as the C23 stack), scraping https://&#60;endpoint>/metrics every 5 s; since every scrape is a request, the stack keeps the GPU container awake and runs only during the load test and recording; monitor down first saves every dashboard query over the last 90 minutes from Prometheus to results/c26/prometheus\_snapshot.json (data for the C29 figures). scripts/smoke\_c26.py: monitor up\|down\|snapshot, measure, demo (one CORD test receipt, chosen from C25’s results: an exact, auto-accepted one with the most items, or with --pick review the first routed to review; prints items, totals, checks with which ones route, review reasons, tokens, latency and the score against the hand label), video (steady traffic, 8 users, one request in four as TOON, with Locust’s web UI), stop (modal app stop receipt-vlm, then polls modal app list until it says stopped and checks /healthz no longer answers 200; written to results/c26/stopped.json). Deviations from REFERENCE 8.5: /metrics is not behind the key (it carries counts and latencies only, no receipt data); vLLM’s own metrics stay on the container’s internal port and are not scraped. The video file stays out of git (\*.mov, \*.mp4 ignored). 834 tests pass, 12 skipped; the measure path ran end to end in the sandbox against the API in replay mode with real Locust, including a wrong key making the check fail. Run (2026-12-26, T4, one container): cold start 231 s; all 8 scenarios passed both checks, no errors (every request HTTP 200, accepted or needs\_review). Throughput / p50 / p95 / GPU-only cost per 1,000 receipts: JSON 1 user 0.21 r/s, 4.1 s, 9.1 s, $0.71; 4 users 0.79, 4.7, 10.0, $0.19; 16 users 1.84, 7.4, 16.1, $0.082; 32 users 2.40, 11.2, 25.1, $0.0625. TOON 1 user 0.20, 4.5, 8.8, $0.75; 4 users 0.60, 5.5, 10.0, $0.25; 16 users 1.66, 8.2, 18.9, $0.090; 32 users 2.14, 13.0, 28.5, $0.070. Batching cuts the cost per receipt 11-fold from 1 to 32 users while p50 latency rises 2.7-fold. With the assumed host (2 cores, 12 GiB) the 32-user cost is $0.085 per 1,000 for JSON. As expected before the run, TOON was not faster: p50 10 to 17% higher and throughput 5 to 24% lower than JSON at every concurrency. Its mean output tokens per request were 10 to 20% higher, but that figure sums both calls when a TOON parse failure falls back to JSON (1, 2, 5 and 11 fallbacks, 3 to 5% of TOON requests, the C12 delimiter collision); on requests without a fallback (post hoc) TOON wrote 122.3 tokens against JSON’s 121.2 at 32 users, matching C12’s +3.8% on labels, yet was still 9 to 15% slower in p50 (12.8 s against 11.2 s at 32 users). That remaining gap is not explained by tokens and was not investigated. Claim 2’s practical side: TOON’s syntax saves no latency here; it costs some. Review rate under load 15 to 30%, similar to C25’s 27%. Demo (recorded): cord\_test\_0075 accepted in 8.6 s, an exact match to the hand label (21 of 21 fields), every applicable check passing; cord\_test\_0000 routed to review by the schema check (an unexpected key, total\_discount\_price, under sub\_total), 8 fields right, 3 wrong or extra, 3 missed. The video (about 4 minutes: the two demo requests, Locust’s charts, the Grafana dashboard over the whole load test plus live traffic, the Modal app page, the results table) is kept outside git. monitor down saved 21 series to results/c26/prometheus\_snapshot.json. modal app stop: state stopped at 09:52 UTC, /healthz 404 afterwards. Estimated cost of the load test $0.34; the Modal app page showed $0.49 for this deployment (C25 and C26) during the recording. On the Mac the full test run first ended in a too-many-open-files crash after every test had passed: pytest.importorskip imported Locust, which gevent-patches the whole pytest process; fixed before the commit by checking for Locust without importing it. |
| 2026-12-26 | C25 (run on Modal; rule FAILED upwards, all of it the API’s retry; 28aa133) | Modal GPU deployment. deploy/modal\_app.py: one T4 container (at most one, none kept warm, stops after 5 idle minutes; per-second billing), image = debian slim Python 3.12 with vLLM 0.35.0 in its own uv virtualenv (as on Kaggle) and the API’s two locks, configs, src and the C17 rule settings (as the C23 Docker image). rvlm.deploy.modal\_launch runs inside it: the JSON adapter (F-JSON seed 1, the release) from the Hub repo’s adapter/ folder at revision 4a820b8e and the TOON adapter (F-TOON seed 0) from the rvlm-adapters volume, each checked against the hash in its training log; vLLM serves the base model pinned to revision 89644892 (the one C5 counted tokens with) with both adapters as LoRA modules and the Kaggle evaluation’s flags (fp16, max\_model\_len 4096, gpu-memory-utilization 0.85), so the endpoint serves exactly the C19 conditions; the API starts on port 8080 only once vLLM answers. /v1/extract needs X-API-Key (key made on the Mac, passed at deploy time). Smoke (Mac): upload the TOON adapter, deploy, wait for the cold start, check a request without the key is refused, then the 100 CORD test receipts through the live API (JSON, free decoding, R4, 8 at a time). Rule fixed before running: on test receipts whose photos carry no EXIF rotation, live F1 within 1.0 point of C19 f\_json\_s1\_r4 on the same receipts (C19: 0.8023 on all 100). Also reported: identical receipts, retries, paired bootstrap, latency; 20 receipts as TOON (every one must come back with a receipt); one constrained request. The deployment stays deployed for C26 and costs nothing idle. Also: /results/c24/\*.log ignored and the committed llama-server log removed. 818 tests pass, 12 skipped; a dry run of the whole smoke with Modal, the dataset and HTTP replaced passed, including a case where three wrong receipts fail the rule. Run (2026-12-26): image built and deployed in 107 s, cold start 251 s, request without the key refused (401), all 100 HTTP 200, no EXIF-rotated test photo. Live F1 0.8186 vs C19 0.8023: +1.63 points, outside the 1.0-point rule, so the rule FAILED, upwards (paired bootstrap +1.6 \[0.0, +5.2\]). 97 of 100 receipts identical to C19; the API retried one JSON parse failure with constrained decoding (REFERENCE 8.2), which the C19 harness does not do, and C19 had exactly one unparseable receipt. Statuses 73 accepted, 27 needs\_review. Latency at 8 in flight: p50 8.8 s, p95 21.3 s, model p50 5.6 s; 100 receipts in 157 s. TOON, 20 receipts: all answered, F1 0.785 (C19 at R2 on the same receipts 0.827; TOON was trained at R2 and is served at R4). Constrained request accepted. scripts/analyse\_c25.py (post hoc, local) splits the gap between the retry and the other differences; the rule’s verdict stays failed. Analysis (post hoc): the whole +1.63 comes from one receipt, cord\_test\_0085, which C19 could not parse (0 of 39 fields) and the API’s constrained retry recovered (37 of 39, F1 0.95); the two other differing receipts (0005, 0039) differ in wording but score exactly as in C19. Scored without the retry, the live endpoint gives 0.8023, the C19 number exactly: the deployment serves the C19 model unchanged, and the retry policy is worth +1.6 F1 points on the test set (one receipt in 100, so a single-case finding). |
| 2026-12-25 | C24 (b713370) + C24.1: llama.cpp built from the pinned commit, since Homebrew has no macOS 14 bottles; clean\_gguf.py frees \~10 GB (3afdfc0). C24.2: converter reads a symlinked view of the release whose tokenizer\_config.json drops transformers 5’s list-form extra\_special\_tokens (the pinned converter’s transformers 4.57.6 failed on it); the projector gets its own --outfile (with a file name the converter does not add mmproj-, so C24 would have overwritten the F16 model); whole chain checked on a tiny Qwen3-VL saved by transformers 5.27 (8fa02a0; on the Mac both conversions worked, F16 3.4 GB + projector 819 MB, Q8\_0 1.7 GB, then Q4\_K\_M died with SIGILL). C24.3: on Apple Silicon the CPU flags come from sysctl (armv8.2-a+fp16+dotprod, +i8mm/+bf16 where present) instead of -mcpu=native probing; llama.cpp’s test-quantize-fns runs in setup; CoreGraphics linked so macOS hands llama-server a Metal device (it listed an unnamed 0 MiB device); outputs written as .part and renamed; device recorded per run (15232f9; Metal then worked, MTL0 Apple M1, but the self-test still died with SIGILL even at armv8.2-a+fp16+dotprod; lldb: unallocated encoding 0x1e01c840 in quantize\_row\_q2\_K\_ref, plain C in ggml-base, so AppleClang 15.0.0 (CLT 15.0, macOS 14.2) miscompiled it). C24.4: on Apple Silicon the official release build of the same commit (tag b13712, llama-b13712-bin-macos-arm64.tar.gz, sha256 pinned; checked: libggml-cpu uses sdot but no i8mm/bf16/SME, libggml-base has nothing undecodable); CoreGraphics loaded at server start via DYLD\_INSERT\_LIBRARIES since that build does not link it; Linux keeps the local build + test-quantize-fns (not committed: the Mac quantized all files with it, F16 3.45 / Q8\_0 1.83 / Q4\_K\_M 1.11 / mmproj 0.82 GB, then froze out of memory loading F16 with the C23 Docker stack still up). C24.5: the smoke stops if Docker containers run, checks free memory (vm\_stat) before each model against weights + KV cache (ctx now 2048) + 0.6 GB overhead + 0.8 GB headroom, and runs the models smallest first; fallback fixed before any GGUF was scored: if F16 does not fit, the reference is Q8\_0 (llama.cpp lists it near lossless), recorded in the summary. On the Mac (everything else quit, run from Terminal) it stopped safely: 4.47 GB free at start, 3.11 GB once the receipts were loaded, 3.56 GB needed for Q4\_K\_M. Aditi chose a Kaggle CPU session (30 GB RAM, F16 fits, same x86 CPU backend as the Space): on Kaggle the smoke runs setup itself (venv via uv, since Kaggle has no ensurepip; uv index strategy unsafe-best-match for PyTorch’s CPU index), installs the serving packages and zips results/c24 (6dc5707). Results on Kaggle CPU (bc17e3c; 243 min): 100 CORD validation receipts at R4, F1 F16 GGUF 0.8862 (exact 0.54, 51.6 s/receipt), Q8\_0 0.8803 (exact 0.54, 45.1 s), Q4\_K\_M 0.8577 (exact 0.48, 38.6 s); vLLM fp16 0.8854 on the same receipts. Loss vs F16: Q8\_0 0.59, Q4\_K\_M 2.85 points, so the Space ships Q8\_0 (1.83 GB + 0.82 GB projector). API vs harness 20/20 identical; constrained request accepted; no validation photo carries an EXIF rotation. Finding: on 4 x86 vCPUs a receipt takes about 45 s with Q8\_0, so the Space demo will be slow; C27 measures it on the Space’s own CPU. | GGUF and the llama.cpp backend, on the Mac. rvlm.deploy.gguf: llama.cpp’s converter pinned to commit 0376b39 (2026-12-25; it supports Qwen3VLForConditionalGeneration and the Qwen3-VL projector) in its own virtualenv (scripts/setup\_gguf\_env.sh; it pins torch 2.11 and transformers 4.57.6), binaries from Homebrew. The release, checked to be the C14 Hub revision 4a820b8e, becomes a language-model GGUF at F16 and a vision projector at F16; the language model is quantized to Q8\_0 and Q4\_K\_M, the projector kept at F16. llama-server runs on Metal with one slot (so outputs do not depend on batching) and the GGUF file name as its model alias. Each quantization is scored on the 100 CORD validation receipts at R4 through the evaluation harness, against vLLM fp16 at R4 on the same receipts (C16, 0.885); validation only, since the test set was used once. Rule fixed before running: the Space ships the smallest quantization within 1.0 F1 point of F16 GGUF. Then the API, pointed at llama-server, must return the same receipt as the harness on 20 validation receipts, and one constrained request must come back readable through llama.cpp’s JSON Schema grammar. Photos with an EXIF rotation are excluded from that comparison and counted: the API turns them upright, as a phone photo needs, while training and the harness used the stored pixels. Dashboard polish from the C23 screenshot: one neutral colour for stat and bar panels, whole-number counts. 801 tests pass, 12 skipped; a dry run of the whole script with Homebrew, Hugging Face and llama-server replaced passed. |
| 2026-12-25 | C23 (7a637e9) | The local stack. deploy/docker/api.Dockerfile: python:3.12-slim-bookworm, the exact base and serving locks, configs, src and the one result the API needs (results/c17/rule\_settings.json); runs from /app/src on PYTHONPATH so configs resolve, as a non-root user, with a health check. Both locks resolve to wheels on linux arm64 and x86-64, so nothing compiles on a Mac. deploy/compose/docker-compose.yml: the API on the replay backend, a load generator (same image, python -m rvlm.serving.loadgen, about 2 requests per second, fixed shuffled order), Prometheus v3.4.1 scraping the API every 5 s and Grafana 12.0.2 with the datasource and dashboard provisioned. The replay set (scripts/make\_replay\_set.py, git-ignored) holds the 100 CORD test photos and the served model’s real outputs for them, so the dashboard shows real check failures and review routing with no GPU. The dashboard (11 panels: requests, review share, p95 latency, parse failures, backend errors, model version; requests per second by status; latency p50, p95, p99 and model p95; visual and output tokens; failed checks by check; retries by kind) is generated by rvlm.serving.dashboard; tests check the committed JSON equals the generated one, that its queries read exactly the metric families the API exports, and that panels do not overlap. rvlm.serving.client posts multipart with the standard library. Upload limit raised to 20 MB in configs/serving.yaml (5 MB rejected 12 of 100 test photos). The smoke builds and starts the stack, waits for traffic, then checks Prometheus scrapes the API and holds every metric family, every dashboard query runs, Grafana’s datasource is healthy and the dashboard is loaded; it leaves the stack running for a screenshot. 795 tests pass, 12 skipped; Docker itself could not run in the sandbox. Mac run passed on the first try: image built in 102 s (dependencies 46 s), API healthy in 16 s; after 90 s of traffic Prometheus had scraped 181 requests and every metric family, all 14 dashboard queries ran with data, Grafana’s datasource was healthy and the 11-panel dashboard loaded. The screenshot showed 26% of replayed requests sent to review and p95 latency about 0.7 s for decoding and resizing full-size photos with no model; it also showed Grafana’s default thresholds painting the request count red and fractional counts from increase(), fixed in C24. |
| 2026-12-25 | C22 (dc78427) | The API. rvlm.serving: FastAPI app with POST /v1/extract, /healthz, /readyz and /metrics; settings in configs/serving.yaml, apart from config.yaml so deployment changes never touch the configuration the test run froze by hash, each overridable by an RVLM\_\<NAME> environment variable for Docker, Modal and the Space. A request checks size and type, decodes the image with its EXIF rotation, refuses images over 40 million pixels before decoding them, resizes exactly as in evaluation at the serving resolution (R4), calls the backend through the same OpenAI-compatible client the evaluation used, decodes JSON or TOON to the canonical receipt and, on a parse failure, retries once: JSON with constrained decoding, TOON in JSON. Then it runs the C17 checks with the settings measured on gold labels and answers accepted, needs\_review (with review\_reasons and every check’s outcome) or failed. Responses carry the model version (served model, adapter tag and weight hash), the image’s SHA-256 and usage (visual, prompt and output tokens; model and end-to-end ms). Images stay in memory; logs keep only the hash. An API key is required when RVLM\_API\_KEY is set. The blocking backend call runs off the event loop, so requests overlap. Prometheus metrics, one registry per app: requests by status and format, end-to-end and model latency, visual and output tokens, parse failures, retries by kind, rule failures by check, backend errors, and the model version. ReplayBackend answers from recorded model outputs keyed by the upload’s SHA-256, so the whole service runs with no model. Dependencies in a separate lock, requirements-serve.txt (fastapi 0.168.4, uvicorn 0.58.0, prometheus-client 0.27.0, python-multipart 0.0.37). The smoke starts the server as its own process, replays the served model’s real CORD test outputs (seed 1, R4) and posts all 100 test images over HTTP; pass: every status equals the offline pipeline’s for the same output, /metrics counts agree, one constrained retry per parse failure, every 8.5 metric exposed. 787 tests pass, 12 skipped with the serving packages (tests of the API skip without them); a sandbox run with stand-in images agreed on 100 of 100 (72 accepted, 27 needs\_review, 1 failed) at 5 ms per request. Mac run passed (787 tests): with the real CORD test photos the API agreed with the offline pipeline on 100 of 100 (63 accepted, 24 needs\_review, 1 failed, 12 rejected), /metrics counted the same, one constrained retry for the one parse failure, every metric present; API overhead without a model p50 49 ms, p95 87 ms (decoding and resizing full-size photos). Finding: the 5 MB upload limit rejected 12 of 100 real CORD test photos, so it is too tight for phone photos; C23 raises it, since the API resizes every image to R4 anyway. |
| 2026-12-25 | C21 (eb1c7f4, code and results) | Claim verdicts on the test set, local, no GPU. rvlm.eval.verdicts reads only committed files (results/c19, the C17 rule settings, the C15 prompt overhead) and applies config decision\_rules: paired bootstraps over receipts, F-JSON with per-receipt counts averaged over its three seeds, visual tokens as server prompt tokens minus the 19 text tokens of the prompt. claims.claim4 added (recall ≥ 50% at precision ≥ 70%, falsified below 50% precision); rvlm.validate.layer.route\_rows routes saved predictions and reproduces C17’s validation numbers exactly. The smoke refuses to run if configs/config.yaml differs from the hash the test run recorded. Results in 9.5: claim 1 supported (+41.2 over B0-JSON, +49.9 over B2, +15.1 over the 4B model), 2a inconclusive (TOON scored 6.5 points higher zero-shot, with 35% parse failures), 2b falsified (F-TOON −3.0 and 1.9% more tokens), 3 inconclusive (R4 −4.1 points at 36% of R1’s tokens), 4 inconclusive (recall 39% at precision 97%). SROIE fine-tuning +8.4 \[+7.0, +9.9\]; constrained decoding at R4 +1.8 \[−0.2, +5.6\]. Weakest fields: add-on sub-items (name, price, count around 0.44–0.50 at R2, 0.21–0.37 at R4) and item numbers (0.53). The planned hand checks of 30 receipts per condition are replaced by this per-field breakdown, for time. 772 tests pass, 12 skipped. |
| 2026-12-25 | C19 (9e9ff74; results e8048e7) | The test run: every condition once on CORD test (100) and SROIE test (347), nothing tuned. rvlm.eval.testrun lists 17 conditions, each naming the validation run it repeats: B0-JSON, B0-TOON, B1 (4B), B2 (OCR text), F-JSON seeds 0–2, F-TOON seed 0, F-JSON seed 1 at R1, R3, R4, R5 (R2 is seed 1 itself), F-JSON seed 1 constrained at R4, A4 and A1 if their adapters are attached (reported, no claim), B0-SROIE and F-SROIE. Before any GPU work the script checks that each condition’s prompt name and hash, resolution and codec equal its validation run’s, that each adapter is found by the weight hash in its training log, and that the CORD and SROIE test receipts match the frozen splits fingerprint by fingerprint; any difference stops the run. It records config hash, splits hashes, prompt hashes and adapters in results/c19/frozen.json. Servers: Qwen3-VL-4B on GPU 0 for B1, then Qwen3-VL-2B on GPU 1 with all adapters loaded, which also serves the zero-shot and OCR conditions under the base name; PaddleOCR runs on CORD test on the CPU meanwhile, and B2 runs last. A failed condition is recorded and the rest continue. The script prints validation against test F1 per condition and makes no verdicts: claims are decided in C21, on the Mac, from these files. Scope: the Indian set (C20) is cut, so C21 follows C19. 766 tests pass, 12 skipped (777 with torch); a dry run of the whole script with servers, OCR and data faked passed, as did a check that a missing required adapter stops it before any GPU work. Kaggle run passed in 73 min; A4 and A1 were not attached, so 15 conditions ran. Test F1 (validation in brackets), CORD: B0-JSON 0.451 (0.478), B0-TOON 0.515 (0.458) with 35% parse failures, B1 4B 0.712 (0.746), B2 OCR 0.364 (0.379); F-JSON seeds 0/1/2 0.876 / 0.852 / 0.861 (0.887 / 0.895 / 0.903); F-TOON 0.833 (0.889); seed 1 by resolution R1 0.843, R2 0.852, R3 0.847, R4 0.802, R5 0.774; constrained at R4 0.820 (free 0.802). SROIE: B0-SROIE 0.814 (0.837), F-SROIE 0.898 (0.889). Fine-tuned models lose 1–4 points from validation to test while the zero-shot baselines move less, the expected cost of choosing on validation. Early reading, verdicts in C21: claim 1 holds by a wide margin (+40 points over B0, +14 over the 4B); F-TOON trails F-JSON by 4 points; at R4 the served model loses 4.1 points from R1 on test, against 1.3 on validation, so the serving resolution chosen on validation may fail the 2-point claim 3 tolerance on test. The serving choice is not revisited on test numbers, which would leak the test set. |
| 2026-12-25 | C18.2 (9572cc7; results f6d77d6) | C18.1b (6b586ea) first: config deploy back to QLoRA seed 1, the rejected switch recorded in results/c18\_1. Then SROIE. rvlm.data.sroie finds the Kaggle mirror (urbikn/sroie-datasetv2) under /kaggle/input by folder name and assumes no layout: it pairs each image with the same-stem text file that parses as the Task 3 key JSON (raw newlines and trailing commas tolerated; OCR box files skipped), takes the split from a train or test folder on the path, and reports unmatched images and orphan key files. Labels use the project’s dict-group shape {“sroie”: {company, date, address, total}}, so scoring, TED, run reports and the bootstrap are unchanged; SroieJsonCodec reads and writes the flat four-field object and ignores other keys, as the SROIE task does. Scoring: text fields compared case- and space-insensitively, totals in cents (“RM 9.0” equals “9.00”). Validation is 10% of train, seed 0, after sorting by id; splits/sroie.json is frozen with per-receipt fingerprints and refuses to change silently. Prompts: zeroshot\_sroie\_json\_v1 (four fields described, one example) and train\_sroie\_json\_v1 (one line). Plan gains dataset; experiment.codec\_and\_prompt picks the SROIE codec and prompt. The smoke prints the discovery, freezes the splits, measures label tokens JSON against TOON (rule fixed before running: F-SROIE-TOON only if TOON saves at least 15%), runs B0-SROIE (2B zero-shot, vLLM, R2) and F-SROIE (QLoRA seed 1) on SROIE validation, and compares them receipt by receipt. Pass: at least 600 train+validation and 300 test receipts found, both runs scored. 760 tests pass, 12 skipped (771 with torch); a dry run on a fake 1,017-receipt dataset passed. Kaggle run passed (80 min). Discovery: the mirror is SROIE2019/{train,test}/{img,box,entities}; 626 train and 347 test receipts, every image paired, no orphans; 1 train label lacks address and 1 lacks total; validation carve 63, train 563. Images: median 920 × 1,696 px, 1,175 visual tokens at R2. Label tokens: JSON 76.5, TOON 78.1, so TOON costs 2.2% more on these flat four-field labels and F-SROIE-TOON is not trained (bar 15%). SROIE validation (63 receipts): B0-SROIE (2B zero-shot) F1 0.837, exact 48%, no parse failures; F-SROIE (QLoRA seed 1, 563 receipts, 64 min, peak 8.4 GiB, adapter sha ad0cb9e92b459869) F1 0.889, exact 59%, no parse failures; F-SROIE − B0 +5.2 points \[+1.6, +9.1\]. By field, zero-shot → fine-tuned: date 0.98 → 1.00, total 0.97 → 0.97, company 0.71 → 0.84, address 0.68 → 0.75. Finding: on SROIE’s four fields the zero-shot 2B is already strong (0.84, against 0.48 on CORD’s nested schema), so fine-tuning buys 5 points here against 42 on CORD; the remaining errors are company and address strings, where exact matching penalises any character. |
| 2026-12-25 | C18.1 (f45c7c9; C18.1b reverts the release) | Release switched to the A4 model. Decision (Aditi, 2026-12-25): seed 1 trained as plain LoRA on the fp16 base beat the QLoRA seed-1 release on validation by 2.23 points \[+0.9, +3.8\], beyond the seed range, so it becomes the deployed model; the QLoRA claims keep their three seeds and the test run reports both. Config deploy: adapter a4\_fp16, sha d84b9bc120ce28c6, adapter\_run c18, recipe lora\_fp16. New rvlm.deploy.release (serve\_and\_score for one merged server and several resolutions, identical\_outputs, serving\_check, publish); the model card describes either recipe and names the previous release’s Hub revision (4a820b8e). The smoke finds the adapter by hash in the C18 part b output, merges it into the fp16 base, serves the merged model at R2 and R4, and publishes only if two checks fixed before running pass: R2 F1 within 0.5 points of the adapter’s own run (0.9177), and R4 within 2 points of R2 (so R4 stays the serving level). It also compares R4 with the previous release as served (C16 free R4, 0.885). 753 tests pass, 12 skipped (764 with torch); a dry run of the whole script with the GPU parts replaced passed. Scope decisions the same day: the Indian set (C20) is cut for time; SROIE comes from the Kaggle mirror urbikn/sroie-datasetv2 and is built in C18.2 (loader, zero-shot, F-SROIE). Kaggle run: the adapter was found by hash in the C18 part b output and merged (196 layers, 4.27 GB); the merge check passed (merged R2 F1 0.9177 equal to the adapter, identical outputs on 100/100); the serving check failed: R2 0.918 to R4 0.881, a 3.67-point loss against the 2-point limit. At R4 the fp16-LoRA model scored 0.881 against the current release’s 0.885 as served (C16 free R4), −0.44 points \[−3.2, +2.4\]. Nothing was published. Finding: the A4 gain holds at the training resolution only; QLoRA seed 1 lost 0.8 points from R2 to R4, the fp16-LoRA model 3.7, so at the serving resolution the 4-bit recipe is as good. Decision (Aditi, 2026-12-25): keep the QLoRA seed-1 release. C18.1b reverts config deploy to f\_json\_s1 (adapter\_run c13, recipe qlora) with the attempt recorded, and commits results/c18\_1; the release module and the two-recipe model card stay for later releases. |
| 2026-12-25 | C18 (5bc971d; results 93ceb26, 1078b43) | Ablations A5, A4 and A1, each F-JSON seed 1 (the deployed seed) with one change, run in two Kaggle sessions. Part a, A5: training on 100, 200 and 400 of the 800 receipts, nested subsets of one fixed shuffle (seed 0), same recipe (3 epochs, effective batch 16), evaluated at R2. Part b, A4: plain LoRA on the fp16 base instead of QLoRA on the 4-bit base, at R2, with peak memory and training time against QLoRA (9.9 GiB, 76 min); if micro-batch 2 runs out of memory it retries once at micro-batch 1 × 16 accumulation, same effective batch. Part b, A1: trained and evaluated at R4 (441,344 px) instead of trained at R2 and served at R4. Baselines, receipt by receipt: C13 seed 1 at R2 (0.8954) for A4 and A5; the seed-1 model at R4 from C15 (0.8874) for A1. Reading rule fixed before running (rvlm.eval.claims.ablation\_verdict): a difference counts only if the paired 95% interval excludes zero and the gap exceeds the three-seed range (1.64 points); otherwise no measurable difference. A5 also reports the smallest training set within 2 points of the 800-receipt model (the claim 3 tolerance). Validation only; the deployed model does not change. Runner changes: Plan gains quantized and max\_pixels; training subsets come from rvlm.train.experiment.training\_subset; train logs record the base, resolution and a hash of the training ids. A4 and A5 are Must in the ablation table (Aditi’s decision of 2026-12-19). Not in C18: A2 and A3 (Could), and the SROIE loader and F-SROIE, which still lack a verified source and licence (C3); proposed cut, Aditi to decide. 749 tests pass, 11 skipped (759 with torch); dry runs with a fake trainer passed, including the out-of-memory retry. Kaggle runs passed; no run needed the retry. A5: F1 0.685 with 100 receipts (exact 17%, parse failures 11%), 0.781 with 200, 0.848 with 400, against 0.895 with 800; all three are worse by the rule (−21.1, −11.5, −4.7 points, intervals below zero). No smaller set comes within 2 points of the full model, and the curve is still rising at 800, so more labelled receipts would likely still help. A4: plain LoRA on the fp16 base scored 0.918 against QLoRA’s 0.895, +2.23 points \[+0.9, +3.8\], beyond the 1.64-point seed range, so better by the rule; exact match 61% against 56%. It trained faster (67 against 76 min) and peaked at 10.8 GiB against 9.9, so on a 2B model the 4-bit base saves under 1 GiB on a T4 and costs about 2 points. One caveat on the cause: both adapters are served on the fp16 base by vLLM, so the QLoRA adapter is evaluated on weights it was not trained against; the measured gap is QLoRA as deployed, not quantization alone. One seed only. A1: training at R4 scored 0.898 against 0.887 for the R2-trained model served at R4, +1.03 points \[−0.4, +2.7\]: no measurable difference by the rule. Training at R4 took 34 min instead of 76 and peaked at 7.4 GiB, so training at the serving resolution halves training time at no measured cost. Validation only; the deployed model is unchanged. |
| 2026-12-25 | C17 (3b127f7, code and results) | Validation layer (rvlm.validate.layer), run locally with no GPU. Eight checks per extracted receipt, each pass, fail or not applicable: parse; schema (rvlm.formats.json\_schema, so invented keys and stray top-level fields fail); has\_total; amount\_format (every amount field parses to one amount); count × unit price = price per item; items sum to the subtotal; subtotal + tax + service − discount = total; cash − total = change. Items-to-subtotal gains three variants written from the C3 failure examples before any C17 run: item discounts printed separately, add-ons priced outside their item, and item prices that include tax while the printed subtotal is net. Which checks may route a receipt to review is measured from correct labels only: on the 800 CORD training labels, each check takes the smallest tolerance in rules.audit\_tolerances at which it fails at most 5% of the labels it applies to (rules.max\_gold\_failure\_rate). A check that never gets there is advisory: reported, never routing. parse and schema are always active. The chosen settings are saved to results/c17/rule\_settings.json (config rules.settings\_file replaces the old rules.tolerance), which the API (C22) loads. The smoke then checks, with criteria fixed before running: every active check passes at least 95% of the 100 validation labels; and on the saved validation predictions (C13 seed 1 at R2, C16 free and constrained at R4; free R4 is primary), routing is useful if flag precision (wrong given review) beats the base wrong rate, where wrong means not an exact match. It also reports flag recall, exact match and F1 of auto-accepted against reviewed receipts, and what each check catches. 742 tests pass, 10 skipped. A dry run on pseudo-labels (exact-match predictions standing in for gold) gave flag precision 0.81 against a 0.45 base rate at 21% review; real numbers come from the Mac run. Mac run passed (742 tests, 10 skipped). Settings from the 800 training labels: has\_total and amount\_format fail 2.6% and 2.0% of correct labels and are active; items to subtotal is active at exact match (3.7%; the new variants brought it under the bar from about 10%); subtotal + charges = total is active at 0.1% tolerance (10.0% exact, 2.7% at 0.1%: rounding to the nearest 100); cash − total = change is active at exact match (4.0%); count × unit price stays above the bar at every tolerance (5.9% at best) and is advisory. Held-out validation labels: every active check passes at least 96.4% (criterion met); 9% of correct receipts would still be sent to review. Routing, wrong meaning not an exact match: served configuration (free decoding, R4) sends 18% to review with precision 0.83 against a 0.45 base rate (criterion met) and recall 0.33; auto-accepted receipts are 63% exact (55% overall) with F1 0.928 against 0.770 for reviewed ones. Seed 1 at R2: 11% review, precision 0.91, recall 0.23. Constrained decoding at R4: 15% review, precision 0.80, recall 0.27, since its outputs never fail the schema check. Making count × unit price route as well would raise free-R4 recall to 0.38 at 20% review; it stays advisory by the rule fixed before running. Finding: recall is capped near a third because most wrong outputs miss or add a field without breaking any sum or the schema; the checks catch structural and arithmetic errors with high precision, not omissions. |
| 2026-12-25 | C16 (8b31157; results f1a7e9c) | F-JSON-CD, schema-constrained decoding. rvlm.formats.json\_schema builds the receipt JSON Schema from the canonical field lists: known keys only, string values, no empty strings, non-empty lists and groups, properties in canonical order. vLLM 0.35 accepts it as an OpenAI-style response\_format (json\_schema, strict) and enforces it with xgrammar, so a constrained answer can only be a parseable receipt. A small conforms checker covers exactly the schema features used, so tests and the smoke check labels and outputs without a jsonschema dependency; all 200 synthetic labels and the prompt example conform, and eight shapes the decoder used to repair (numbers, empty strings, stray keys, “sub”: “”) are rejected. Config: vision.serving\_max\_pixels 441,344 (R4, from C15). The smoke serves the published merged model and scores free and constrained decoding at R4 and R2 on the 100 validation receipts, reports F1, exact match, parse failures, schema violations of free outputs, output tokens and seconds per receipt, and the paired bootstrap CD − free. It also checks that every validation gold label conforms (otherwise CD would make some correct answers impossible). Rule fixed before running: serve with CD if, at R4, it loses at most 0.5 F1 points and takes at most 1.2 times as long per receipt. 731 tests pass, 10 skipped; dry run passed. Kaggle run passed (740 tests, 1 skipped). All 100 validation gold labels conform to the schema. At R4: free F1 0.885 (parse failures 1%), constrained 0.880 (none), the same 55% exact and 109 output tokens; constrained decoding ran slightly faster (0.59 against 0.65 s per receipt). At R2: free 0.894, constrained 0.896. CD − free: −0.006 at R4, paired 95% interval \[−0.022, +0.006\]; +0.002 at R2 \[−0.002, +0.007\]. Decision by the rule fixed before running: CD costs 0.58 points at R4, just over the 0.5-point bar, so the service decodes freely by default; the threshold is not moved after the fact. The difference is within noise in both directions (the interval includes zero, and repeated runs differ by about 0.5 points). Finding: free decoding invented keys on 5 receipts at R4 and 6 at R2, for example totalqty\_cnt, offline\_promo\_price, rounding\_price and giftprice, or total fields written under sub\_total; the decoder keeps them and they score as false positives. Constrained decoding removes these and the one unparseable output at no speed cost. Since the free default can still emit unknown keys, the validation layer (C17) must reject or flag them, and the API can offer constrained decoding as an option. |
| 2026-12-24 | C15 (fdb98d3; results a6a05a6) | Resolution sweep, inference only. B0-JSON (base 2B, zero-shot prompt, vLLM on GPU 0), F-JSON (the published merged model, vLLM on GPU 1) and, if its adapter is attached as a Kaggle dataset, F-TOON (base + f\_toon\_s0 LoRA on GPU 0, found by hash 17cd73cecb793fcb) are scored on the 100 validation receipts at the five max\_pixels levels R1 to R5, with images resized on the client as the processor would. The fine-tuned models were trained at R2, so the other levels also show how a model trained at one resolution reads another. Per system and level the smoke records F1, exact match, parse failures, mean visual tokens (computed from the image sizes), mean prompt tokens and seconds per receipt. rvlm.eval.claims gains claim3 (some level with at most 50% of R1’s visual tokens keeps F-JSON within 2 points of R1; falsified if every such level loses more than 5) and serving\_level. Rule fixed before running: serve at the level with the fewest visual tokens whose F-JSON F1 is within 2 points of R1. 726 tests pass, 10 skipped; dry run passed. Kaggle run passed (735 tests, 1 skipped; 56 minutes; F-TOON included). Mean visual tokens per receipt at R1 to R5: 1,135 / 944 / 626 / 395 / 246 (receipts smaller than a cap keep their size, so the means sit below the caps). F-JSON F1 at R1 to R5: 0.901 / 0.893 / 0.896 / 0.887 / 0.849; F-TOON 0.895 / 0.889 / 0.894 / 0.877 / 0.783; B0-JSON 0.479 / 0.476 / 0.473 / 0.444 / 0.426. Seconds per receipt for F-JSON (16 concurrent requests on one T4): 1.51 / 1.20 / 0.84 / 0.62 / 0.52. Claim 3 (validation preview) is supported: R4 uses 35% of R1’s visual tokens and loses 1.33 points; R5 uses 22% and loses 5.16. Serving level by the fixed rule: R4, max\_pixels 441,344, about 395 visual tokens, F-JSON F1 0.887, 2.4 times the throughput of R1; training stays at R2. Findings: the fine-tuned model reads images down to R4 almost as well as at its training resolution, then drops sharply at R5; TOON degrades much faster at R5 (−11.3 points against −5.2 for JSON). F-JSON at R2 scored 0.893 here against 0.895 in C13 and C14 on the same inputs: vLLM’s batching under different concurrency changes a few greedy outputs, a reminder that differences under about 0.5 points between runs are noise. |
| 2026-12-24 | C14 (eae2dc2; results c444323) | Merge, check and publish. Decision (Aditi, 2026-12-24): the deployed model is F-JSON seed 1, the median of the three seeds on validation (0.887, 0.895, 0.903), so test numbers are not lifted by picking the luckiest seed. Config gains a deploy section: adapter tag f\_json\_s1, the first 16 hex characters of its weights’ SHA-256 (dcadcc413ae033ed, from the C13 log), Hugging Face repo Aditibaheti/receipt-vlm-qwen3vl-2b (public), and a merge tolerance of 0.5 F1 points. A test re-derives the median seed and the hash from the committed results, so the deployment choice cannot drift. rvlm.deploy.merge finds the adapter by hash under /kaggle/input (a folder, or the zip as uploaded to a private Kaggle dataset), merges LoRA into the fp16 base with PEFT’s merge\_and\_unload, checks that no LoRA parameters remain, and saves model and processor. On the tiny model the merged checkpoint reproduces base-plus-adapter logits to within 1e-4. The smoke serves the merged folder with vLLM (no LoRA) on the 100 validation receipts and compares it with the adapter served in C13; only if F1 stays within 0.5 points does it push the merged model, the adapter (in adapter/) and a model card to the Hub, using an HF\_TOKEN Kaggle secret. rvlm.deploy.model\_card builds the card from result files only (validation numbers labelled as such; licence Apache 2.0 as the base model, CORD v2 CC BY 4.0). 722 tests pass, 10 skipped without torch; 731 with torch; dry run passed. Kaggle run passed (after one accidental rerun of C13, whose outputs were discarded). The adapter was found by hash in the attached private Kaggle dataset, and 196 LoRA layers were merged into the fp16 base (4.27 GB). Post-merge check: the merged model served by vLLM without LoRA scored F1 0.8954 on the 100 validation receipts, exactly the adapter’s 0.8954 (0.00 points), and produced byte-identical outputs on all 100 receipts; 100 receipts took 130 s. Published to https://huggingface.co/Aditibaheti/receipt-vlm-qwen3vl-2b (Hub commit 4a820b8e, public, Apache 2.0), with the adapter in adapter/ and the generated model card, which is also committed as results/c14/model\_card.md. |
| 2026-12-24 | C13 (ebec0d0; results 74de767) | F-JSON seeds 1 and 2, run back to back in one background session (about 3.3 hours) through the same runner and settings as seed 0; only the seed changes (LoRA initialisation, data order, dropout). The smoke checks that the seeds match training.seeds, prints each seed beside seed 0 and F-TOON, and reports the mean and range over the three seeds for F1, exact match, parse failures, output tokens and training time, and whether F-TOON’s single seed falls inside the F-JSON range. rvlm.eval.claims gains claim1 (gain over B0-JSON of at least 5 points and over B2 of at least 3, with both paired 95% interval lower bounds above zero; falsified below 2 points) and seed\_spread; the smoke previews claim 1 per seed on validation. 719 tests pass, 9 skipped without torch; dry run passed. Kaggle run passed (727 tests passed, 1 skipped; 169 minutes for both seeds). Seed 1: F1 0.895 (P 0.893, R 0.898), TED 0.927, exact 56%, no parse failures. Seed 2: F1 0.903 (P 0.915, R 0.891), TED 0.912, exact 56%, parse failures 1%. Validation loss after epoch 3 was 0.047, 0.047 and 0.046 for seeds 0 to 2. Over the three seeds: F1 mean 0.895, range 0.887 to 0.903 (1.64 points); exact mean 57%; output tokens 108.4 on average with almost no spread; training 75 to 84 minutes per run. The second run in the same process peaked at 11.1 GiB against 9.9 GiB for the first, so some memory is not released between runs, but two runs fit. F-TOON’s single seed (0.889) lies inside the F-JSON seed range, 0.57 points below the mean, so by REFERENCE 6.4 no accuracy difference between the formats is claimed. Claim 1 (validation preview) is supported for every seed: +40.9 to +42.5 points over B0-JSON and +50.7 to +52.4 over B2, every paired 95% interval far from zero. The served adapter matched the in-process 4-bit model on the sanity receipts for seed 2 (0.971 against 0.968). |
| 2026-12-24 | C12 (54bda94; results 96aaa06) | F-TOON seed 0 through the same runner as F-JSON: same 800 receipts, hyperparameters, seed and epochs; only the target syntax (TOON, comma delimiter, pad mode) and the instruction (“Extract the contents of this receipt as TOON.”) change. rvlm.eval.claims applies the locked claim 2a and 2b thresholds from the config and returns the verdict with its numbers, including which of 2b’s two criteria (accuracy, tokens) is met, between or failed; tests pin the boundaries (exactly 3.0 points supports 2a, a 1-point gap falsifies it). The smoke compares F-TOON with F-JSON seed 0 on the same 100 validation receipts: F1, exact match, parse failures and lenient-decoder recoveries, output tokens counted by the server on the same receipts, the paired bootstrap F-TOON − F-JSON, and a validation preview of both verdicts. Already known: on validation the zero-shot gap is 1.99 points (B0-JSON 0.478, B0-TOON 0.458 under the C7.1 decoder), between 2a’s columns, so 2a previews as inconclusive; and C5 found TOON labels 3.6% longer than JSON, so 2b’s token criterion is expected to fail unless the trained model writes TOON more tersely than the labels. 717 tests pass, 9 skipped without torch; 725 with torch; dry run passed. Kaggle run passed. Training took 77 minutes (about 30 s per step), peak 10.0 GiB; validation loss 0.073, 0.057 and 0.055 after epochs 1 to 3. F-TOON seed 0 on validation: F1 0.889 (P 0.896, R 0.882), TED 0.891, exact 52%, parse failures 4%, 6% needing the lenient decoder, 112.5 output tokens. Against F-JSON seed 0 on the same receipts: +0.003 F1, paired 95% interval \[−0.035, +0.050\], 18 receipts better, 18 worse and 64 tied, so the two formats are indistinguishable in accuracy at this sample size. TOON used 3.8% more output tokens (112.5 against 108.4), matching C5’s 3.6% on the labels: the trained model writes TOON exactly as long as the labels, not more tersely. Validation preview: claim 2a inconclusive (zero-shot gap 1.99 points); claim 2b falsified by its token criterion (−3.8% saving against the 15% bar) while its accuracy criterion is met (F-TOON 0.27 points above F-JSON), from one TOON seed. Finding: all four TOON parse failures are the same delimiter collision: the model left a comma-grouped amount unquoted in a comma-delimited table row (for example 24,000 as a unit price), so the row had one value too many. The comma delimiter was chosen in C5 for its token count; a tab or pipe delimiter would make this error impossible, at 1.7 to 3.5% more tokens. On the 20 sanity receipts the served adapter scored 0.933 against 0.963 for the 4-bit model in process (JSON: 0.958 against 0.953), a difference small enough to be noise on 20 receipts, to be checked again on test. Kaggle tests in this run: 725 passed, 1 skipped, so C11.1’s fix holds on the GPU machine. |
| 2026-12-23 | C11 (1d6b52f; results 221793c) and C11.1 | F-JSON seed 0 and the reusable experiment runner. rvlm.train.experiment runs one fine-tuning experiment the same way for C11, C12 and C13. It trains QLoRA on all 800 training receipts with the one-line instruction: micro-batch 2 × 8 accumulation steps (effective 16, from C10’s memory probe), learning rate 2e-4 cosine, 3 epochs, 150 optimiser steps, validation loss after each epoch, and no checkpoint picking. It then saves the PEFT adapter with its SHA-256 and runs an in-process sanity check with the trained 4-bit model on 20 validation receipts. Finally it scores all 100 validation receipts through vLLM serving the adapter on the fp16 base on the second T4, the way the model will be deployed. vLLM 0.35’s Qwen3-VL class supports LoRA (SupportsLoRA, with a weight-name mapper from model.language\_model to language\_model.model), so the server runs with --enable-lora --max-lora-rank 16 --lora-modules f\_json\_s0=\<adapter>; the request names the adapter as its model. If vLLM cannot serve the adapter, every validation receipt is scored with the in-process 4-bit model instead, and the results say which backend was used. Comparing the sanity check with the vLLM scores on the same 20 receipts shows what serving the adapter on fp16 instead of the NF4 base it was trained on changes. report\_from\_texts scores raw outputs produced outside the runner, and rescore now uses it. The smoke prints F-JSON beside B0, B2 and B1, paired bootstraps against B1 (the 0.746 bar) and B0, and the cost of one run for re-planning Section 7. Config: micro\_batch\_size 2. Tests drive the whole experiment on the tiny model, with vLLM faked as working and as failing. 707 tests pass, 9 skipped without torch; 715 pass with torch; dry run of the smoke passed. Kaggle run (commit mode, 95 minutes in total) passed its smoke, but 3 tests failed there (712 passed): the tiny-model training tests, which passed on CPU, ran on Kaggle’s two T4s, where the Trainer moves the model to the GPUs. C11.1 adds use\_cpu to training\_args and experiment.run and makes those tests use it (707 pass, 9 skipped without torch; 715 with torch). Training: 84 minutes for 150 steps (about 32 s per optimiser step of 16 receipts), peak 9.9 GiB; validation loss 0.058, 0.048 and 0.047 after epochs 1 to 3, still falling, so no sign of overfitting at 3 epochs. Adapter 66.6 MB. vLLM 0.35 serves the LoRA adapter on the T4 (weights 4.1 GiB, KV cache 55,808 tokens), and 100 receipts took 2.8 minutes. On the 20 sanity receipts the served adapter on the fp16 base scored 0.958 against 0.953 for the trained 4-bit model in process, so serving on fp16 costs nothing measurable. F-JSON seed 0 on validation: F1 0.887 (P 0.893, R 0.881), TED 0.919, exact 59%, parse failures 2% (one item with a nested dict, one malformed JSON, neither truncated), no placeholder zeros, 108 output tokens against 378 zero-shot; by group menu 0.856, sub\_total 0.952, total 0.944. F-JSON − B1 (4B zero-shot) = +0.141, paired 95% interval \[+0.101, +0.187\], better on 78 receipts and worse on 14; F-JSON − B0 = +0.409 \[+0.360, +0.453\]. Weakest fields: add-on sub-items (sub.cnt 0.61, sub.nm 0.63, sub.price 0.64), creditcardprice 0.76, unitprice 0.80, item names 0.84. Budget: one run costs about 1.6 GPU hours including setup, so the remaining Kaggle runs (two more F-JSON seeds, F-TOON, A4, A5, and the test-set evaluation) fit in about 10 to 12 GPU hours, well inside one week’s 30-hour quota. Validation only; reported numbers come from the test run. |
| 2026-12-23 | C10 (b022d93; results 3a81229) | Training pipeline. rvlm.train.data builds examples: the image resized exactly as at inference, a one-line instruction, and the canonical label encoded by the format’s codec. rvlm.train.collate builds each sequence as the real chat prefix (the template with the generation prompt, as at inference) plus the target plus <\|im\_end\|>, and labels only the target and <\|im\_end\|>; prompt, image and padding tokens are −100. The answer is tokenized on its own and must equal the sequence’s last tokens, so a tokenizer merge across the boundary fails loudly instead of shifting labels. rvlm.train.lora puts LoRA (r 16, alpha 32, dropout 0.05) on q, k, v, o, gate, up and down through a regex anchored on language\_model, and refuses to continue if any vision parameter is trainable or the adapters land on other modules. rvlm.train.loop wraps the transformers Trainer (TRL dropped, see 6.2) and batched greedy generation. rvlm.testing.tiny\_vlm builds a tiny random Qwen3-VL from transformers’ real classes with a byte-level tokenizer, so masking, LoRA targeting, a training step and generation are tested on CPU through the same code paths; those tests run wherever torch is installed (Kaggle; skipped in the base CPU environment). The smoke’s pass criteria, fixed before running: 10 training receipts spread over the frozen order, 100 steps at micro-batch 1, final loss (mean of the last three logged values) below 0.05 with no NaN, and all 10 targets reproduced exactly by greedy generation. It also prints the real chat prefix, the labelled text for one receipt, the LoRA report, speed and peak memory, and probes micro-batches 1, 2 and 4 on the four longest training receipts. Dry run on CPU with the tiny model passed end to end (the tiny model is not expected to memorise). 704 tests pass, 7 skipped without torch; 710 pass with torch. Kaggle run passed. The real Qwen3-VL chat prefix is exactly the layout the collator assumes, with no think tags; for cord\_train\_0000, 528 of 1,627 tokens carry labels (the JSON answer and <\|im\_end\|>). LoRA trains 17.4 M of 1.24 B parameters (1.41%), none in the vision tower. Loss fell from 1.64 at step 5 to 0.018 at step 40 and 0.0002 at step 100 (final mean 0.0002 against the 0.05 bar, no NaN), and greedy generation reproduced all 10 targets exactly. Cost: 2.27 s per step at micro-batch 1 (227 s for 100 steps), peak 5.9 GiB; the 4-bit base model loaded in 34 s after a 4.3 GB download. Micro-batch probe on the four longest training receipts (about 1,200 visual tokens each): 5.45 GiB at 1, 8.16 GiB at 2, out of memory at 4. Decision for the real runs: micro-batch 2 with 8 accumulation steps (effective 16, as planned). |
| 2026-12-23 | C9 (c79d0b9; results 513ab20) | B1 baseline: Qwen3-VL-4B-Instruct zero-shot on the 100 validation receipts, with the frozen B0-JSON prompt (zeroshot\_json\_v2), the same pixel cap and the C7.1 decoder; only the model changes. Served by vLLM in fp16 like the 2B model. The 4B weights take about 9 GB in fp16, leaving a 15.6 GB T4 only a few GB of KV cache, so the smoke first tries one GPU and, if the server cannot start, splits the model over both T4s with tensor parallelism. vllm\_server gains a tensor\_parallel option (passes --tensor-parallel-size and refuses a GPU list of the wrong length) and log\_facts, which prints the vLLM log’s memory, KV-cache and error lines. The smoke reports throughput, the scores beside B0 (2B, image) and B2 (2B, OCR text), the paired bootstrap B1 − B0, and whether the 4B model saw exactly the same prompt tokens as the 2B (same processor and images). If neither configuration starts, B1 (a Should item) is recorded as dropped with the log lines. The smoke was dry-run with a mock server, including the fallback from one GPU to two. 701 tests pass, 2 skipped. Kaggle run passed (702 tests, 1 skipped). The 4B model fits on one T4: weights 8.44 GiB (loaded in 72 s), 2.03 GiB left for the KV cache, which holds 13,312 tokens, 3.25 requests of 4,096 tokens at once; ready 270 s after start, download included. Throughput 0.24 receipts per second and 47 output tokens per second, against 0.29 and 110 for the 2B. Prompt tokens were identical to the 2B run on 100 of 100 receipts. B1 scored F1 0.746 (P 0.677, R 0.830, TED 0.719, exact 8%, no parse failures, 0.23 placeholder zeros per receipt, 194 output tokens); by group menu 0.70, sub\_total 0.82, total 0.87. B1 − B0 = +0.268, paired 95% interval \[+0.227, +0.306\]; the 4B model is better on 99 of 100 receipts. Finding: the 4B model follows the instruction to leave out unprinted fields that the 2B ignores (0.23 placeholder zeros per receipt against 8.12), which halves its output length and accounts for most of the gap. This raises the bar for fine-tuning: a fine-tuned 2B model must beat 0.746 on validation to claim it matches a model twice its size. |
| 2026-12-21 | C8 (53fc08e) and C8.1 (5dc5507; results 82172b0) | B2 baseline: PaddleOCR reads the original validation image, and the same Qwen3-VL-2B gets only the text. PaddleOCR 3.8.0 (latest on PyPI) with paddlepaddle 3.3.1 runs on CPU in its own uv virtualenv (scripts/setup\_ocr\_env.sh, about 1.2 GB), because paddle and paddlex pin their own numpy and OpenCV; the GPU wheels are not on PyPI, and Kaggle’s 4 CPUs are idle while vLLM loads, so OCR runs during vLLM’s start-up. Models: PP-OCRv6 medium detection and recognition, PaddleOCR 3.8’s default for English; orientation, unwarping and text-line orientation off; every recognised line kept (min\_score 0). scripts/ocr\_paddle.py imports nothing from rvlm, writes one JSON line per image (texts, scores, boxes, seconds) plus a sidecar with versions, and resumes. Its output goes to results/ocr and is committed, so later B2 runs need no OCR. rvlm.ocr.layout groups boxes into rows by vertical overlap (at least half the shorter box), reads each row left to right and joins parts with two spaces so columns stay visible. It also counts how many gold values appear verbatim in the OCR text, an upper bound for any reader of that text. Requests can now be text-only: no image is sent, and the cache key is the filled prompt. B2’s prompt (ocr\_json\_v1) is the frozen B0-JSON prompt with only its opening changed to wrap the OCR text in receipt\_text tags; a test checks that everything after the opening is identical. Same rules as C7: at most 3 versions, no post-processing beyond the C7.1 decoder. New rvlm.eval.stats.paired\_bootstrap gives the B2 − B0 micro F1 difference with a paired 95% interval over receipts (1,000 resamples). The notebook has a NEED\_OCR flag and an OCR setup cell. PaddleOCR could not be run in Claude’s sandbox (model hosts blocked); the script was tested with a stub Paddle module, and the whole smoke was dry-run with stubs. 695 tests pass, 2 skipped. First Kaggle run (696 tests pass there, 1 skipped): the OCR environment installed cleanly and the models downloaded from Hugging Face (PP-OCRv6 medium detection 62 MB, recognition 77 MB, loaded in 4 s), but all 100 images failed after about 0.06 s each, and the script recorded the errors without printing them. The likely cause is a known paddlepaddle 3.3 bug in its default CPU path, oneDNN: inference raises NotImplementedError (ConvertPirAttribute2RuntimeAttribute), and PaddleOCR users report that enable\_mkldnn=False avoids it (Paddle issue 77340, PaddleOCR issue 17955). C8.1 turns oneDNN off (config ocr.enable\_mkldnn: false, passed to PaddleOCR), prints the first failure’s traceback, stops after the first 3 images if all of them fail, records peak memory (one report says memory grows with oneDNN off; Kaggle has 33 GB), and makes the smoke print the first recorded errors when OCR fails. Without oneDNN, OCR is slower; it still runs while vLLM loads. 696 tests pass, 2 skipped. C8.1 Kaggle run passed (697 tests, 1 skipped): OCR succeeded on all 100 receipts with oneDNN off, at a median 14.5 s per receipt on 4 CPUs (41 minutes in total, peak memory 7.0 GB), so vLLM sat ready long before OCR finished. The OCR is good: 16 text boxes per receipt, and 92.5% of gold values appear verbatim in the OCR text (item names 90%, item prices 96%, totals 94%). B2 scored F1 0.379 (P 0.265, R 0.667, TED 0.149, parse failures 3%, 10.3 placeholder zeros per receipt, 592 prompt tokens against about 1,500 for the image). That is 0.098 below B0-JSON’s 0.478, with a paired 95% interval of \[−0.123, −0.073\]; B2 wins on 13 receipts and loses on 75. Finding: OCR is not the bottleneck. With the text in hand the same 2B model finds fewer true fields (811 against 968) and invents more (2,248 false positives against 1,869; 1,030 placeholder zeros against 812), for example copying one price into num, unitprice, price and itemsubtotal. Zero-shot, the image helps this model more than clean text does. These are validation numbers; the reported B2 comes from the test run, whose OCR (about 40 minutes on CPU) will be cached the same way. |
| 2026-12-19 | C7.1 (241d51e; results 408210a) | Decoder policy fixed after reading C7’s failures, applied to every condition alike and reported as a post-hoc measurement change: “” or null where a list or group belongs counts as absent, and a stray top-level scalar key is kept in an “extra” group and scored as a false positive instead of failing the whole receipt. Output with no real receipt group is still a parse failure (lenient TOON parsing would otherwise turn any “a: b” line of garbage into a receipt), and gold labels stay strict. On C7’s raw outputs, decoding alone takes parse failures from 6 to 3 (JSON v1), 16 to 3 (JSON v2) and 45 to 43 (TOON v1); the remaining JSON failures are outputs cut off at the 1,024-token limit. The smoke re-scores C7’s saved outputs against the validation labels (no GPU) and checks that every receipt that parsed in C7 scores exactly as before. It then runs TOON prompt v2 (the second of at most three), which shows a wrong and a right table header and tells the model to write each group once and stop; a test checks that the decoder rejects the wrong header and accepts the right one. Both prompt choices are re-applied under the new decoder, and the summary records whether the JSON choice flipped. 685 tests pass, 2 skipped. Kaggle run passed. Re-scoring changed no receipt that had parsed in C7; 3 (JSON v1), 13 (JSON v2) and 2 (TOON v1) receipts now parse. Under the C7.1 decoder, on the same outputs: JSON v1 F1 0.466 (P 0.330, R 0.796, TED 0.189, parse failures 3%); JSON v2 F1 0.478 (P 0.341, R 0.796, TED 0.229, parse failures 3%, 8.12 placeholder zeros, 378 tokens); TOON v1 F1 0.458 (P 0.524, R 0.406, TED 0.328, parse failures 43%, 218 tokens). The JSON choice holds: B0-JSON uses prompt v2. TOON v2 (hash ce7e5d9d224a) backfired: F1 0.035, parse failures 94%. Its raw outputs show the model copying the Wrong header it was shown, writing menu\[1\]{nm,ITEM,cnt,1,...} for almost every receipt, often one such line per item. Showing a small model the mistake taught it the mistake. B0-TOON therefore uses prompt v1. Both formats have had two prompt versions; the third TOON slot is left unused, because the zero-shot TOON number is a baseline, not a headline, and more tuning on validation would overfit it. Validation baselines: JSON 0.478, TOON 0.458. |
| 2026-12-19 | C7 (61d0689; results e2d2a46) | Zero-shot baselines on all 100 validation receipts, used only to choose prompts; the reported B0 numbers come from the test run. Rules fixed before running: at most 3 prompt versions per format, each saved in configs/prompts and logged here, and no post-processing beyond the shared decoder (no deleting zeros, because CORD has real zero-priced items). Three conditions: JSON v1 (the C6 prompt), JSON v2 (same schema, but tells the model to leave out fields that are not printed, never to write them as 0 or “”, and not to use code fences) and TOON v1 (JSON v2’s instructions plus a short statement of the TOON rules the C5 codec uses: tables for uniform items, list form when items have add-ons, quoting for numeric-looking values, “” cells for missing table fields). All three prompts show the same example receipt; a test checks that the examples decode to the same object and pass the arithmetic rules. The JSON prompt with the higher validation F1 becomes B0-JSON (ties go to fewer output tokens). New diagnostic: placeholder zeros per receipt, which counts zero values on fields the gold receipt does not have at all, so a real “0” price is not counted. Every raw output is saved to results/c07/preds\_\<condition>.jsonl so later commits and CI can re-score without a GPU. results/c06/smoke.json added, transcribed from the C6.1 Kaggle output. 675 tests pass, 2 skipped (676 and 1 on Kaggle). Kaggle run (vLLM ready in 215 s; about 5.5 minutes per condition): JSON v1 F1 0.461 (P 0.329, R 0.771, TED 0.183, parse failures 6%, 8.85 placeholder zeros per receipt, 390 output tokens); JSON v2 F1 0.463 (P 0.344, R 0.706, TED 0.195, parse failures 16%, 7.33 placeholder zeros, 378 tokens); TOON v1 F1 0.443 (P 0.521, R 0.386, TED 0.315, parse failures 45%, 42% needed the lenient decoder, 0.71 placeholder zeros, 218 tokens). Decision by the fixed rule: B0-JSON uses prompt v2, though its 0.002 F1 lead is within noise. Findings: the 2B model mostly ignores the instruction to leave out unprinted fields (placeholder zeros fell only from 8.85 to 7.33) and fences every JSON answer despite being told not to; placeholder zeros are 45% of JSON false positives, and on parsed receipts JSON F1 would be about 0.62 without them. JSON v2’s extra failures are 9 receipts that write “sub”: “” (an empty string where a list belongs); 3 to 4 per JSON condition put menutype\_cnt or menuqty\_cnt at the top level, which currently fails the whole receipt. Zero-shot TOON mostly fails by packing field names and values together inside the table header braces (29 of 45 failures), and 5 outputs loop until the 1,024-token limit. On the receipts it does parse, TOON has far fewer placeholders (16% of its false positives), but those are probably the easier receipts. Zero-shot the model cannot write TOON reliably, which is the gap F-TOON tests. |
| 2026-12-19 | C6 (89b7795) and C6.1 (7720dcb) | Evaluation harness. vLLM 0.35.0 requires torch 2.14 and transformers below 5.26, which clash with the Kaggle image’s torch and our transformers 5.27, so vLLM runs as a local OpenAI-compatible server from its own virtualenv (scripts/setup\_vllm\_env.sh) on GPU 0. One client class (OpenAIServerBackend) talks to it and will later talk to Modal and llama.cpp. A transformers fp16 backend runs on GPU 1 as the fallback and parity check. Images are resized on the client to exactly the size Qwen’s processor would choose under the pixel cap, so every backend sees the same visual tokens. Predictions go to a SQLite cache keyed on model, backend, prompt hash, image hash, pixel cap and token limit; results are saved after every chunk of 32, so an interrupted session resumes. Zero-shot JSON prompt v1 lives in configs/prompts with its hash recorded. TOON settings pinned from C5 (comma, pad); inference settings added to config. The smoke run checks vLLM start, a scored run on 24 validation receipts, a fully cached rerun, and prompt-token parity between vLLM and transformers. A vLLM issue about Turing GPUs was a quantized MoE checkpoint needing Ampere kernels, not our dense fp16 model, but T4 support is only confirmed by this run. 667 tests pass, 2 skipped. First Kaggle run (668 tests pass there, 1 skipped): the vLLM environment was never created, because Kaggle’s Python has no working ensurepip and python -m venv failed; the smoke fell back to transformers fp16 on GPU 1 as designed. That fallback ran 4 validation receipts at about 30 output tokens per second (0.095 receipts per second with batch 4), which would take about 18 minutes per 100 receipts, so vLLM matters. Prompts measured 707 to 1,608 tokens including the image, within the 4,096 context. C6.1 creates the environment with uv 0.14.0 instead (no ensurepip needed); a dry resolve gives vLLM 0.35.0 with torch 2.14.0, CUDA runtime 13.0 and transformers 5.25.1. The 4-receipt F1 (0.45, one unparseable output) is an engineering check, not a result. Second Kaggle run passed: the uv setup installed vLLM 0.35.0 with torch 2.14.0+cu130 (CUDA available; a harmless warning that Kaggle’s sitecustomize cannot import wrapt inside the new environment). vLLM runs dense fp16 Qwen3-VL-2B on the T4: ready in 205 s on first start (download and warm-up included); 24 validation receipts in 72 s, 0.33 receipts per second and 112 output tokens per second, about 3.2 times the transformers fallback (35 tokens per second), or roughly 5 minutes per 100 receipts. The rerun came entirely from the cache in 2 s. Prompt tokens matched exactly between vLLM and transformers (1,488 / 1,608 / 707 / 1,604). The vLLM environment uses about 9 GB of Kaggle’s working disk (20.9 GB free before, 11.5 GB after), which matters for checkpoints and merged weights later. Dev observation, not a result: zero-shot JSON scored F1 0.47 on 24 validation receipts with 2 unparseable outputs, and the model fills every schema field it was shown, writing “0” or “” for fields that are not printed; the zeros count as false positives. |
| 2026-12-19 | C5 (4138eed) | Formats: JsonCodec (minified, canonical key order) and ToonCodec (official toon-format 1.2.0, spec v4.4) with three delimiters and two non-uniform strategies (list form, or pad missing item fields with empty cells so more receipts get the table). Decoders strip code fences, keep numbers as the text the model wrote, retry a TOON document that fails strict validation in non-strict mode and flag it as recovered, and treat empty or non-receipt output as a parse failure. Canonicalisation now drops empty and null leaves and items left empty, which is what makes padding lossless. Token counts use Qwen3-VL-2B’s own tokenizer.json through the tokenizers library, so no torch on the Mac; tokenizers is pinned below 0.24 to stay compatible with transformers 5.27. The smoke script round-trips all 1,000 labels through every variant, counts output tokens per receipt and picks the TOON variant with the fewest train-split tokens. Mac run with Qwen3-VL-2B’s tokenizer (revision 89644892): all 1,000 labels round-trip exactly through all eight variants, and no empty leaves existed in CORD. Train-split output tokens, mean / median: minified JSON 121.8 / 99; best TOON variant (comma delimiter, padded items) 126.2 / 106, i.e. 3.6% MORE tokens than JSON; every other TOON variant is worse (−5.3% to −9.0%); pretty JSON +50%. Padding raises table-form receipts from 791 to 843 of 1,000. TOON only saves tokens on long receipts: −13.4% for 1 item (346 train receipts), −3.9% for 2–3 items, +2.9% for 4–6, +4.4% for 7 or more. Validation and test: −3.7% each. Cause: CORD receipts are short (median 2 items), so a table header saves little, while TOON’s spec quotes every numeric-looking string and every comma price. Claim 2b’s token criterion (falsified below 15% saving) is therefore already failed on the labels themselves, before any training. 654 tests pass, 2 skipped. |
| 2026-12-19 | C4 (fc75cbf) | Scorer: rvlm.eval.normalise (typed comparison keys for amounts, counts and text), rvlm.eval.score (Hungarian item pairing on name similarity with sub-items paired inside each item, TP/FP/FN per leaf, micro F1, F1 per group and per field, exact match, parse-failure rate) and rvlm.eval.ted (Zhang-Shasha tree edit distance with Donut’s costs, our own implementation, matching the zss package on 15 random receipt pairs). The amount parser now returns no value for a label holding several amounts and reads a trailing minus as negative. Field types moved into the schema module; scipy added for the assignment. Worst case scored in 0.75 s (22 items with sub-items). Smoke script checks gold against itself on all 1,000 receipts and six corruptions on validation with directions fixed in advance (separator swap and item shuffle keep F1 at 1; a dropped item lowers recall only; a hallucinated field lowers precision only; a misread value lowers both; a parse failure scores 0), and re-runs the gold-rule audit with the new parser. First Mac run (not committed) failed two of seven checks. Shuffling items changed F1 on one validation receipt: when two rows share a name, the tie-break compared other fields as raw text and ignored sub-items, so the assignment depended on order. The tie-break now uses the scorer’s typed normalisation and counts shared sub-item leaves; a test with two same-name rows that differ only in add-ons failed before this fix (F1 0.5) and passes after. The hallucination corruption overwrote an existing emoneyprice instead of adding a missing field, so recall also fell; it now adds a field the receipt lacks. Gold-rule fail rates with the new parser (exact / 0.1%): cash-change 4.1 / 3.9%, count × unit 6.9 / 6.6%, items to subtotal 10.2 / 9.6%, total 9.3 / 2.5%. Second build passed all seven checks on real CORD (shuffle F1 1.0, hallucination recall 1.0) at 16 ms per receipt. 618 tests pass, 2 skipped. |
| 2026-12-19 | C3.1 (edb932e) | C3’s first real run (dataset revision 7f0115a4, 2.3 GB of parquet) failed its smoke check on one receipt: cord\_train\_0692 labels sub\_total as a list of two blocks. It also showed two design faults. (1) Some CORD leaves are the same value labelled twice; joining them produced amounts such as “49,636 49,636”, which parsed as 4,963,649,636 and created false gold-rule failures. (2) Splits were fingerprinted on our canonical label, so any schema fix would look like the data had changed. Fixes: dict groups given as lists are merged; identical list leaves collapse to one value (different ones are still joined and reported with their raw values); splits now fingerprint the raw ground-truth string (format version 2) and are refrozen once, with the reason recorded in the file; change printed as a negative number is compared by size; the EDA now reports gold-rule fail rates at relative tolerances 0, 0.1%, 0.5%, 1% and 2%, and lists list-leaf examples. Pinned in config: dataset revision, the proposed sweep levels (2,097,152 / 1,247,232 / 741,376 / 441,344 / 262,144 pixels) and a provisional max\_pixels of 1,247,232 (R2, about 1,218 tokens). C3.1 run passed: 1,000 receipts canonicalise with no errors, splits refrozen once. Figures (full set in Section 4.2): image median 1296×864 and 1,080 visual tokens, p90 9,216 tokens uncapped; items per receipt median 2, max 22; 15.7% of receipts have sub-items; 79% have uniform line items; gold-rule fail rates at zero tolerance between 4.5% and 10.3%; with 0.1% tolerance the total rule falls to 2.9%, because most of its failures are rounding to the nearest 100. 581 tests pass, 1 skipped. |
| 2026-12-18 | C3 (85b156b) | CORD v2 loader reading the Hugging Face parquet files directly (pyarrow + huggingface-hub, no datasets library) at a pinned dataset revision; canonical schema module that turns raw gt\_parse into the canonical object and records every repair (single items stored as dicts, flat v1-style sub\_\* keys, list leaves, unknown keys); frozen splits file with per-receipt fingerprints over image bytes and canonical label; amount parser and the four arithmetic rules, which report which variant passed (plain or with sub-items; strict or tax-inclusive); EDA covering field coverage, item structure, number formats, image sizes, a proposed 5-level resolution sweep and a gold-label rule audit. Vision constants measured in C2 moved into config. SROIE loader moved out of C3 to just before F-SROIE (C18): no source and licence could be verified yet, and CORD is the main benchmark. CORD licence confirmed as CC BY 4.0. Also carries C2’s results/c02/env.json, the notebook’s pytest summary fix and a bf16\_native field. 575 tests pass, 1 skipped without transformers; a full dry run on 1,000 synthetic receipts laid out as CORD parquet passed. |
| 2026-12-18 | C2 | Kaggle driver notebook; GPU-side lock `requirements-train.txt` (transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0, accelerate 1.16.0) generated by `scripts/compile_train_lock.py`, which drops torch and its CUDA subtree so the Kaggle image’s own torch build is kept; `rvlm.vision.tokens` reproduces Qwen’s image resizing to count visual tokens without a model (checked against transformers’ own processor in the sandbox: 15 of 15 sizes match, including max\_pixels overrides); `rvlm.infer.load` loads Qwen3-VL-2B in 4-bit NF4 on GPU 0 and runs one greedy generation with token counts and latency; `rvlm.env` snapshots versions, GPU and disk. 532 tests pass on the Mac path (1 skipped without transformers). Finding: without a pixel cap a 4032×3024 phone photo costs about 11,800 visual tokens versus 182 for a small receipt, so `max_pixels` is a first-order cost lever. Kaggle run passed: token parity 18 of 18 against the real Qwen3-VL processor (patch 16, merge 2); 4-bit peak memory 1.66 GB; 109 tokens in 17.6 s with transformers generate. Zero-shot output invented its own schema, listed unit prices and sub-items as separate line items, and normalised amounts (275.550 became 275550): the format problem fine-tuning has to solve. Package conflicts reported by pip (numba needs numpy < 2.3, gradio 6.30 needs pillow < 13) do not affect this project yet; the gradio one must be resolved for the Space in C27. |
| 2026-12-18 | C1 | Scaffold: `rvlm` package, strict typed config (unknown keys fail; values measured later are null and fail loudly through `require`), pre-registered decision thresholds locked by a test, synthetic receipt generator (arithmetically consistent CORD-like labels with non-uniform rows, sub-items, card payments and both thousands separators), smoke script. 320 tests pass on Python 3.12 and 3.13, and on the Mac (3.12.5) as commit adfdc88. Python floor raised to 3.12 because numpy 2.5 requires it; the Mac and Kaggle both qualify. The Project 2 LLM-provider port moved from C1 to C20, the first commit that calls a hosted LLM. |
| 2026-12-18 | — | Plan agreed: receipt-to-structured-data with Qwen3-VL-2B QLoRA on Kaggle; JSON vs TOON as the format comparison; GPU serving on Modal for load tests and a demo video, then stopped; permanent CPU demo on a Hugging Face Space; Grafana dashboard included. Replaces the cancelled ChartQA VLM project, which stopped over GPU-resource concerns. |
