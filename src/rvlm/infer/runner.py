"""Run one condition end to end: records -> requests -> cache/backend -> decode -> score.

Generation happens in chunks; each chunk's results are written to the cache before the
next starts, so a session that dies mid-run loses at most one chunk.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from rvlm.eval.score import ReceiptScore, aggregate, score_receipt
from rvlm.infer.backends import GenRequest, GenResult, fit_image
from rvlm.infer.cache import PredictionCache, cache_key, sha
from rvlm.vision.tokens import VisionSpec

TEXT_SLOT = "{ocr_text}"


@dataclass
class Prediction:
    receipt_id: str
    text: str | None
    decoded: dict | None
    error: str | None
    recovered: bool
    score: ReceiptScore
    prompt_tokens: int | None
    output_tokens: int | None
    latency_s: float | None
    cached: bool


@dataclass
class RunReport:
    predictions: list[Prediction]
    metrics: dict
    generated: int  # backend calls made in this run
    cached: int
    wall_s: float


def run_condition(records, backend, codec, prompt: str, spec: VisionSpec, cache: PredictionCache,
                  model_version: str, max_new_tokens: int = 1024, chunk: int = 32,
                  min_sim: float = 0.5, log=print,
                  texts: dict[str, str] | None = None) -> RunReport:  # fmt: skip
    """``records`` need ``receipt_id``, ``label`` and ``image()``; ``codec`` decodes outputs.

    With ``texts`` (receipt id -> OCR text) no image is sent: ``prompt`` must contain
    ``TEXT_SLOT``, which is replaced by that receipt's text."""
    if texts is not None and TEXT_SLOT not in prompt:
        raise ValueError(f"a text-only prompt needs the {TEXT_SLOT} slot")
    start = time.perf_counter()
    backend_name = backend.info().get("backend", "unknown")
    requests: list[tuple[object, GenRequest]] = []
    for r in records:
        if texts is None:
            img = fit_image(r.image(), spec)
            key = cache_key(model_version, backend_name, prompt,
                            sha(img.tobytes()) + str(img.size), spec.max_pixels,
                            max_new_tokens)  # fmt: skip
            requests.append((r, GenRequest(key, img, prompt, max_new_tokens)))
        else:
            # Text-only (B2): the receipt reaches the model as OCR text inside the prompt.
            filled = prompt.replace(TEXT_SLOT, texts.get(r.receipt_id, ""))
            key = cache_key(model_version, backend_name, filled, "text:" + sha(filled.encode()),
                            0, max_new_tokens)  # fmt: skip
            requests.append((r, GenRequest(key, None, filled, max_new_tokens)))

    results: dict[str, GenResult] = {}
    todo = []
    for _, req in requests:
        hit = cache.get(req.key)
        if hit is not None:
            results[req.key] = hit
        else:
            todo.append(req)
    n_cached = len(results)
    todo_keys = {req.key for req in todo}
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        got = backend.generate(part)
        cache.put_many(got, {"model": model_version, "backend": backend_name})
        results.update({g.key: g for g in got})
        log(f"  generated {min(i + chunk, len(todo))}/{len(todo)} (cached {n_cached})")

    preds = []
    for rec, req in requests:
        res = results[req.key]
        if res.text is None:
            dec_receipt, err, rec_flag = None, res.error, False
        else:
            d = codec.decode(res.text)
            dec_receipt, err, rec_flag = d.receipt, d.error, d.recovered
        preds.append(Prediction(
            rec.receipt_id, res.text, dec_receipt, err, rec_flag,
            score_receipt(dec_receipt, rec.label, min_sim),
            res.prompt_tokens, res.output_tokens, res.latency_s, req.key not in todo_keys,
        ))  # fmt: skip

    metrics = aggregate([p.score for p in preds])
    out_tok = [p.output_tokens for p in preds if p.output_tokens is not None]
    metrics["recovered_rate"] = round(sum(p.recovered for p in preds) / len(preds), 4)
    metrics["mean_output_tokens"] = round(sum(out_tok) / len(out_tok), 1) if out_tok else None
    return RunReport(preds, metrics, len(todo), n_cached, round(time.perf_counter() - start, 1))
