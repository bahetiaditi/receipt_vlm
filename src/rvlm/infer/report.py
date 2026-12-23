"""Write one condition's outputs to results/: a metrics file and a per-receipt JSONL.

The JSONL keeps every raw model output, so later commits (and CI's replay test) can
re-decode and re-score without a GPU, and nothing reported depends on a cache that
only existed inside one Kaggle session.
"""

from __future__ import annotations

import json
from pathlib import Path

from rvlm.eval.score import placeholder_zeros
from rvlm.infer.runner import RunReport


def save_run(rep: RunReport, golds: dict[str, dict], out_dir: Path, name: str, meta: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    zeros = [placeholder_zeros(p.decoded, golds[p.receipt_id]) for p in rep.predictions]
    rows = []
    for p, z in zip(rep.predictions, zeros, strict=True):
        c = p.score.counts
        rows.append({
            "id": p.receipt_id, "f1": round(c.f1, 4), "tp": c.tp, "fp": c.fp, "fn": c.fn,
            "ted": round(p.score.ted, 4), "parsed": p.score.parsed, "recovered": p.recovered,
            "error": p.error, "placeholder_zeros": z, "prompt_tokens": p.prompt_tokens,
            "output_tokens": p.output_tokens, "text": p.text,
        })  # fmt: skip
    with open(out_dir / f"preds_{name}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    m = rep.metrics
    summary = {
        "name": name, **meta,
        "receipts": len(rows), "generated": rep.generated, "cached": rep.cached,
        "wall_s": rep.wall_s,
        "f1": m["micro"]["f1"], "precision": m["micro"]["precision"],
        "recall": m["micro"]["recall"], "ted": m["ted_accuracy"],
        "exact": m["exact_match_rate"], "parse_failure_rate": m["parse_failure_rate"],
        "recovered_rate": m["recovered_rate"], "mean_output_tokens": m["mean_output_tokens"],
        "placeholder_zeros_per_receipt": round(sum(zeros) / len(zeros), 2) if zeros else None,
        "by_group": {g: v["f1"] for g, v in m["by_group"].items()},
    }  # fmt: skip
    (out_dir / f"{name}.json").write_text(
        json.dumps(summary | {"metrics": m}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def rescore(rows: list[dict], golds: dict[str, dict], codec, min_sim: float) -> RunReport:
    """Re-decode and re-score saved raw outputs (from ``save_run``) without a GPU.

    Used when the decoder or scorer changes after a run: the generations stay fixed,
    so old and new numbers differ only by the measurement change."""
    return report_from_texts(
        [r["id"] for r in rows], [r["text"] for r in rows], golds, codec, min_sim,
        errors=[r["error"] for r in rows], prompt_tokens=[r["prompt_tokens"] for r in rows],
        output_tokens=[r["output_tokens"] for r in rows], cached=True,
    )  # fmt: skip


def report_from_texts(ids: list[str], texts: list[str | None], golds: dict[str, dict], codec,
                      min_sim: float, *, errors: list | None = None,
                      prompt_tokens: list | None = None, output_tokens: list | None = None,
                      cached: bool = False, wall_s: float = 0.0) -> RunReport:  # fmt: skip
    """Score raw outputs produced outside ``run_condition`` (re-scoring, or in-process
    generation with the trained 4-bit model) into the same RunReport shape."""
    from rvlm.eval.score import aggregate, score_receipt
    from rvlm.infer.runner import Prediction

    n = len(ids)
    errors = errors or [None] * n
    prompt_tokens = prompt_tokens or [None] * n
    output_tokens = output_tokens or [None] * n
    preds = []
    for rid, text, err, pt, ot in zip(ids, texts, errors, prompt_tokens, output_tokens,
                                      strict=True):  # fmt: skip
        if text is None:
            receipt, rec = None, False
        else:
            d = codec.decode(text)
            receipt, err, rec = d.receipt, d.error, d.recovered
        preds.append(Prediction(rid, text, receipt, err, rec,
                                score_receipt(receipt, golds[rid], min_sim), pt, ot, None,
                                cached))  # fmt: skip
    metrics = aggregate([p.score for p in preds])
    out_tok = [p.output_tokens for p in preds if p.output_tokens is not None]
    metrics["recovered_rate"] = round(sum(p.recovered for p in preds) / n, 4) if n else 0.0
    metrics["mean_output_tokens"] = round(sum(out_tok) / len(out_tok), 1) if out_tok else None
    generated = 0 if cached else n
    return RunReport(preds, metrics, generated, n - generated, wall_s)
