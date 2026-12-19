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
