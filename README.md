# receipt_vlm

Fine-tuning a 2B open vision-language model with QLoRA on one free T4 to turn receipt photos into structured data, then shipping it as a validated, monitored service on GPU and CPU.

**Status:** C27 of 31. The model is trained and evaluated, served with vLLM on a Modal GPU, and live as a demo on Hugging Face; the full write-up comes in C30. Every number in this README will come from a committed run.

## Demo

- **Live demo:** [huggingface.co/spaces/Aditibaheti/receipt-vlm-demo](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo). Upload a receipt photo (or pick an example) and get the validated JSON back.
- **Demo video:** available [here](https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo/resolve/main/demo.mp4) (also in the Space's *Demo video* tab): two receipts through the API on the Modal GPU deployment, then live traffic with Locust and the Grafana dashboard.

## Thesis

Fine-tuning a vision model on receipts is a common tutorial. This project asks the questions a production team would ask next:

1. **Does fine-tuning beat what you would otherwise run?** Compared against the same model zero-shot and a conventional OCR + LLM pipeline.
2. **What should the model write?** Token-saving formats like [TOON](https://github.com/toon-format/toon) are promoted for LLM input, but models generate them less accurately than JSON because they never saw them in training. Fine-tuning is the natural fix, so this project tests whether it closes the gap.
3. **How much image detail is needed?** Visual tokens grow with resolution; the project measures the accuracy cost of cutting them.
4. **How do you catch wrong extractions?** Receipts check themselves (items sum to a subtotal, subtotal plus tax is the total). Those rules route suspicious outputs to human review, measured like a classifier.

Each claim has pass and fail thresholds fixed before any test-set run (`configs/config.yaml`, locked by a test).

## Plan

| Phase | What |
| --- | --- |
| 0–1 | Scaffold, data loaders, scorer, lossless JSON and TOON codecs |
| 2–3 | Zero-shot and OCR baselines; QLoRA training (3 seeds per format) |
| 4–5 | Resolution sweep, constrained decoding, validation rules; final test runs |
| 6 | FastAPI service, vLLM on Modal GPU, llama.cpp GGUF on CPU, a demo on Hugging Face, Prometheus + Grafana, CI with an accuracy gate, load tests |
| 7 | Writeup, model card, demo |

`REFERENCE.md` holds the full specification and build log.

## Quick start (development)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]" --no-deps
pytest
python scripts/smoke_c01.py
```

GPU work runs on Kaggle through `notebooks/kaggle_driver.ipynb` (see `notebooks/README.md`), which also installs `requirements-train.txt`: the GPU-side lock, without torch, because the Kaggle image's own CUDA build of torch is used.

Tests run on synthetic receipts rendered in code, so a clean clone needs no data and no GPU. The package must be installed in editable mode (`-e`), because config paths resolve from the repository root.
