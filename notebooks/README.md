# Kaggle drivers

`kaggle_driver.ipynb` is the only notebook. It contains no project logic: it clones this repo at a pinned commit, installs `requirements.txt` and `requirements-train.txt`, runs the CPU tests, then runs one `scripts/smoke_cNN.py`.

## One-time setup

1. Kaggle account must be phone-verified (needed for Internet access in notebooks).
2. *Create → New Notebook → File → Import Notebook*, upload `kaggle_driver.ipynb`.
3. Right panel: **Accelerator: GPU T4** (T4 x2 is fine; the code uses only GPU 0), **Internet: On**.

## Each commit

1. Push the commit, then run `git rev-parse HEAD` locally and paste the SHA into the `SHA` cell.
2. Set `SMOKE` to the commit's script (for example `smoke_c06.py`) `NEED_VLLM` (True from C6 on) and `NEED_OCR` (True when a commit runs PaddleOCR, e.g. C8).
3. *Run All*. Paste back the output of the last two cells (tests and smoke).

## Why torch is not in the lock

The Kaggle image ships a torch build matched to its CUDA drivers. Pinning torch (or triton, or nvidia-* wheels) would replace that build and can break the GPU, so `requirements-train.txt` omits torch and everything only torch needs. `scripts/compile_train_lock.py` regenerates it.

GPU time counts against the weekly quota (30 hours): stop the session when the smoke run finishes.

## vLLM (C6 onward)

Batched evaluation uses a vLLM server installed into `/kaggle/working/vllm-env` by `scripts/setup_vllm_env.sh`. vLLM 0.35.0 requires torch 2.14 and transformers < 5.26, while training uses the image's torch and transformers 5.27, so the two never share an environment. The server runs on GPU 0; the main process can use GPU 1.

## PaddleOCR (C8 onward)

The B2 baseline reads receipts with PaddleOCR 3.8.0 (PP-OCRv6 medium detection and recognition) on CPU, installed into `/kaggle/working/ocr-env` by `scripts/setup_ocr_env.sh` (about 1.2 GB). `paddlepaddle` and `paddlex` bring their own numpy and OpenCV, so OCR runs in its own environment through `scripts/ocr_paddle.py` and writes JSONL that the main package reads. The OCR output is committed under `results/ocr/`, so later runs skip OCR and need no OCR environment.
