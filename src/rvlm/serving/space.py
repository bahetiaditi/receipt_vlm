"""The Gradio demo for the Hugging Face Space (C27): one receipt photo in, the validated
extraction out, plus a stats tab and an about tab.

The page is built here so it can be tested without a GPU; space/app.py only loads the
model, wraps the call in ZeroGPU's decorator and launches. ``about_markdown`` writes the
numbers from the committed results files, so the page never quotes a figure by hand.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter, deque
from pathlib import Path

ITEM_COLS = ["item", "qty", "unit price", "price"]
CHECK_COLS = ["check", "outcome", "routes to review", "detail"]


def rows_items(receipt: dict | None) -> list[list[str]]:
    return [[str(it.get("nm", "")), str(it.get("cnt", "")), str(it.get("unitprice", "")),
             str(it.get("price", ""))] for it in (receipt or {}).get("menu", [])]  # fmt: skip


def rows_totals(receipt: dict | None) -> list[list[str]]:
    return [[f"{group}.{k}", str(v)] for group in ("sub_total", "total")
            for k, v in ((receipt or {}).get(group) or {}).items()]  # fmt: skip


def rows_checks(body: dict) -> list[list[str]]:
    return [[c["check"], c["outcome"], "yes" if c.get("routes") else "no", c.get("detail") or ""]
            for c in body.get("checks", [])]  # fmt: skip


def status_markdown(code: int, body: dict, seconds: float) -> str:
    st = body.get("status")
    if code != 200:
        return f"### Not processed (HTTP {code})\n{body.get('detail', '')}"
    head = {"accepted": "✅ Accepted", "needs_review": "⚠️ Needs review",
            "failed": "❌ Failed"}.get(st, st)  # fmt: skip
    lines = [f"### {head}  ·  {seconds:.1f} s"]
    if body.get("review_reasons"):
        lines.append("Sent to review because: " + ", ".join(body["review_reasons"]))
    u = body.get("usage") or {}
    lines.append(f"Visual tokens {u.get('visual_tokens')} · output tokens "
                 f"{u.get('output_tokens')} · model {u.get('model_ms')} ms")  # fmt: skip
    return "\n\n".join(lines)


class Stats:
    """Counts since the Space started and latency over the last ``window`` requests.
    In memory only: no image, hash or receipt content is kept."""

    def __init__(self, window: int = 200, clock=time.time):
        self.started = clock()
        self.counts: Counter = Counter()
        self.recent: deque = deque(maxlen=window)

    def add(self, status: str | None, seconds: float) -> None:
        self.counts[status or "error"] += 1
        self.recent.append((status, seconds))

    def markdown(self) -> str:
        n = sum(self.counts.values())
        if not n:
            return "No requests yet since this Space started."
        secs = sorted(s for _, s in self.recent)
        p95 = secs[max(0, -(-95 * len(secs) // 100) - 1)]
        done = self.counts["accepted"] + self.counts["needs_review"]
        review = f"{100 * self.counts['needs_review'] / done:.0f}%" if done else "–"
        since = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(self.started))
        return "\n".join([
            f"Since {since}:", "",
            "| requests | accepted | needs review | failed or rejected | review rate |",
            "| --- | --- | --- | --- | --- |",
            f"| {n} | {self.counts['accepted']} | {self.counts['needs_review']} | "
            f"{n - done} | {review} |", "",
            f"Latency over the last {len(secs)} requests: p50 {statistics.median(secs):.1f} s, "
            f"p95 {p95:.1f} s (includes waiting for a GPU).",
        ])  # fmt: skip


def about_markdown(results: Path, model_repo: str, revision: str) -> str:
    """The about tab, with every number read from the committed results."""
    c19 = json.loads((results / "c19" / "f_json_s1_r4.json").read_text())
    c24 = json.loads((results / "c24" / "summary.json").read_text())
    c26 = json.loads((results / "c26" / "summary.json").read_text())
    quant = c24["decision"]["chosen"]
    q8 = c24["runs"][quant]
    loss = c24["decision"]["loss_points_vs_reference"][quant]
    u32 = c26["scenarios"]["json_u32"]
    s_per_receipt = q8["wall_s"] / 100
    return f"""\
## What this is

A fine-tuned **Qwen3-VL-2B** (QLoRA on CORD v2) reads a receipt photo and returns the
receipt as JSON: items, quantities, prices and totals. A validation layer then checks the
schema and the arithmetic and routes doubtful receipts to human review.
Model: [{model_repo}](https://huggingface.co/{model_repo}) at revision `{revision[:8]}`.
Field-level F1 on the CORD test set at this resolution: **{c19["f1"]:.2f}**.

## Where it runs, and what changed

This Space runs on **Hugging Face ZeroGPU**: each request borrows a slice of an NVIDIA GPU
for a few seconds, and the model runs in fp16 with transformers.

The project's plan was a permanent **CPU** demo with llama.cpp (the {quant} GGUF file).
Since July 2026 Hugging Face requires a paid plan for new Gradio and Docker Spaces on CPU
hardware, so that version is not hosted. It was measured instead: {quant} on 4 Kaggle CPU
cores took about **{s_per_receipt:.0f} s per receipt**, with F1 {q8["f1"]:.3f} on CORD
validation, {loss:.2f} points below the unquantized file.

Production serving and load tests ran on **vLLM on a Modal T4**: {u32["throughput_rps"]:.1f}
receipts per second with 32 requests in flight (p50 {u32["p50_s"]:.1f} s), about
**${u32["cost_per_1000_usd"]["gpu_only"]:.2f} per 1,000 receipts** in GPU time.

## How this demo differs from that API

- JSON only: the TOON adapter is not served here.
- No constrained-decoding retry: when the model's JSON does not parse, the vLLM API retries
  once with schema-constrained decoding; transformers here does not.
- Hugging Face gives every visitor a daily ZeroGPU allowance; signing in raises it. One
  receipt takes a few seconds of it.

## Privacy and data

Photos are processed in memory and never stored by the app; Gradio's temporary upload
cache deletes files once they are an hour old (checked hourly). The stats tab keeps counts
and timings only. Please do not upload receipts with personal details.
Example photos: CORD v2 (Clova AI, CC BY 4.0).
"""


def build_demo(handler, stats: Stats, about: str, examples: list[str] | None = None):
    """``handler(path) -> (status_md, items, totals, checks, body)``."""
    import gradio as gr

    with gr.Blocks(title="Receipt photo to JSON", delete_cache=(3600, 3600),
                   analytics_enabled=False) as demo:  # fmt: skip
        gr.Markdown("# Receipt photo → JSON\nUpload a photo of a printed receipt (or pick an "
                    "example) and press **Extract**. Runs on a shared GPU: allow a few "
                    "seconds, longer if the GPU is busy.")  # fmt: skip
        with gr.Tab("Extract"):
            with gr.Row():
                with gr.Column(scale=1):
                    # image_mode=None: Gradio hands over the uploaded file untouched (with
                    # its default "RGB" it re-encodes some photos); the API does the rest
                    image = gr.Image(type="filepath", image_mode=None, label="Receipt photo",
                                     height=480)  # fmt: skip
                    button = gr.Button("Extract", variant="primary")
                    if examples:
                        gr.Examples(examples=examples, inputs=image, cache_examples=False)
                with gr.Column(scale=1):
                    status = gr.Markdown(label="status")
                    items = gr.Dataframe(headers=ITEM_COLS, label="Items", wrap=True)
                    totals = gr.Dataframe(headers=["field", "value"], label="Totals")
                    checks = gr.Dataframe(headers=CHECK_COLS, label="Checks", wrap=True)
                    raw = gr.JSON(label="Full response")
            button.click(handler, inputs=image, outputs=[status, items, totals, checks, raw],
                         api_name="extract")  # fmt: skip
        with gr.Tab("Stats"):
            shown = gr.Markdown(stats.markdown())
            refresh = gr.Button("Refresh")
            refresh.click(stats.markdown, outputs=shown, api_name=False)
            demo.load(stats.markdown, outputs=shown, api_name=False)
        with gr.Tab("About"):
            gr.Markdown(about)
    demo.queue(default_concurrency_limit=1, max_size=16)
    return demo


def make_handler(service, stats: Stats, gpu=None):
    """The request function. ``gpu`` wraps only the model call (ZeroGPU's spaces.GPU):
    ZeroGPU may run the wrapped call in a worker process, so the stats are updated out
    here, in the app's own process, or the stats tab would never count anything."""

    def run(data: bytes):
        return service.extract(data, "json", False)

    run_on_gpu = gpu(run) if gpu else run

    def handle(path: str | None):
        if not path:
            return "Upload a receipt photo first.", [], [], [], {}
        t0 = time.perf_counter()
        code, body = run_on_gpu(Path(path).read_bytes())
        secs = time.perf_counter() - t0
        stats.add(body.get("status") if code == 200 else "rejected", secs)
        r = body.get("receipt")
        return (status_markdown(code, body, secs), rows_items(r), rows_totals(r),
                rows_checks(body), body)  # fmt: skip

    return handle
