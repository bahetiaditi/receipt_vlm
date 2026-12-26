"""Generated tables for README.md, docs/WRITEUP.md and MODEL_CARD.md (C30).

Every number in these documents' tables is written here from committed results, between
markers:

    <!-- generated:results -->
    ...
    <!-- /generated:results -->

`python scripts/write_docs.py` rewrites the blocks; `--check` (also a test) fails if a
document no longer matches the results, so a re-run or a new release cannot leave stale
numbers behind.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from rvlm.eval.stats import micro_f1, paired_bootstrap

DOCS = ("README.md", "docs/WRITEUP.md", "MODEL_CARD.md")
SPACE = "https://huggingface.co/spaces/Aditibaheti/receipt-vlm-demo"
VIDEO = f"{SPACE}/resolve/main/demo.mp4"
MODEL = "https://huggingface.co/Aditibaheti/receipt-vlm-qwen3vl-2b"
_BLOCK = re.compile(r"(<!-- generated:(\w+) -->\n)(.*?)(<!-- /generated:\2 -->)", re.S)


def _j(res: Path, *parts: str) -> dict:
    return json.loads(res.joinpath(*parts).read_text())


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _preds(res: Path, run: str) -> list[dict]:
    return [json.loads(x) for x in (res / "c19" / f"preds_{run}.jsonl").read_text().splitlines()]


def _served(res: Path) -> dict:
    """Routing of the served model's 100 test receipts, in counts."""
    s = _j(res, "c21", "verdicts.json")["claim4"]["served_configuration"]
    flagged_wrong = round(s["precision"] * s["review"])
    return {"n": s["n"], "review": s["review"], "accepted": s["n"] - s["review"],
            "wrong": s["wrong"], "accepted_wrong": s["wrong"] - flagged_wrong,
            "precision": s["precision"], "recall": s["recall"]}  # fmt: skip


def _ci(b: dict) -> str:
    return f"{100 * b['diff']:+.1f} [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}]"


def results_table(res: Path) -> str:
    rows = {r["name"]: r for r in _j(res, "c19", "summary.json")["rows"]}
    v = _j(res, "c21", "verdicts.json")
    seeds = [rows[f"f_json_s{i}"] for i in range(3)]

    def mean(key):
        return statistics.fmean(r[key] for r in seeds)

    line = "| {} | {} | {} | {} | {:.0f} |"
    out = ["| System (CORD v2 test, 100 receipts) | F1 | Exact match % | Unparseable % | "
           "Output tokens |", "| --- | --- | --- | --- | --- |"]  # fmt: skip
    for label, r in (("Qwen3-VL-2B zero-shot, JSON (B0)", rows["b0_json"]),
                     ("Qwen3-VL-2B zero-shot, TOON", rows["b0_toon"]),
                     ("PaddleOCR text → Qwen3-VL-2B (B2)", rows["b2"]),
                     ("Qwen3-VL-4B zero-shot (B1)", rows["b1"])):  # fmt: skip
        out.append(line.format(label, f"{r['f1']:.3f}", _pct(r["exact"]),
                               _pct(r["parse_failure_rate"]), r["mean_output_tokens"]))  # fmt: skip
    s = v["f_json"]["seeds"]
    out.append(line.format(
        f"**Fine-tuned 2B, JSON (QLoRA; mean of 3 seeds, {s['min']:.3f}–{s['max']:.3f})**",
        f"**{v['f_json']['f1_seed_averaged']:.3f}**", _pct(mean("exact")),
        _pct(mean("parse_failure_rate")), mean("mean_output_tokens")))  # fmt: skip
    t = rows["f_toon_s0"]
    out.append(line.format("Fine-tuned 2B, TOON (seed 0)", f"{t['f1']:.3f}", _pct(t["exact"]),
                           _pct(t["parse_failure_rate"]), t["mean_output_tokens"]))  # fmt: skip
    r4 = rows["f_json_s1_r4"]
    r4_tokens = v["claim3"]["levels"][3]["visual_tokens"]
    out.append(line.format(f"Served model (seed 1) at the serving resolution R4 (about "
                           f"{r4_tokens:.0f} visual tokens)",
                           f"{r4['f1']:.3f}", _pct(r4["exact"]),
                           _pct(r4["parse_failure_rate"]), r4["mean_output_tokens"]))  # fmt: skip
    sr = v["sroie"]
    out += ["", f"SROIE (second benchmark, {sr['receipts']} test receipts, four fields): "
                f"fine-tuned {sr['f_sroie_f1']:.3f} against {sr['b0_f1']:.3f} zero-shot, "
                f"{_ci(sr)} points."]  # fmt: skip
    return "\n".join(out)


def claims_table(res: Path) -> str:
    v = _j(res, "c21", "verdicts.json")
    c1, c2a, c2b, c3, c4 = (v[k] for k in ("claim1", "claim2a", "claim2b", "claim3", "claim4"))
    served = c4["served_configuration"]
    r3 = paired_bootstrap(_preds(res, "f_json_s1_r1"), _preds(res, "f_json_s1_r3"))
    rows = [
        ("1. QLoRA fine-tuning beats the same model zero-shot and an OCR + LLM pipeline",
         "≥ +5 points over zero-shot and ≥ +3 over OCR, intervals above 0",
         f"{_ci(c1['f_json_minus_b0'])} over zero-shot, {_ci(c1['f_json_minus_b2'])} over OCR; "
         f"{_ci(v['f_json_vs_b1'])} over the 4B model", c1["verdict"]),
        ("2a. Zero-shot, TOON is clearly worse than JSON",
         "TOON ≥ 3 points below JSON",
         f"TOON {-c2a['gap_points']:+.1f} points *above* JSON, with "
         f"{c2a['b0_toon_parse_failure_rate']:.0%} of its outputs unparseable",
         c2a["verdict"]),
        ("2b. Fine-tuning closes TOON's gap",
         "TOON within 1.5 points of JSON with ≥ 25% fewer output tokens",
         f"TOON {_ci(c2b['f_toon_minus_f_json'])} points; "
         f"{-100 * c2b['token_saving']:+.1f}% output tokens", c2b["verdict"]),
        ("3. Visual tokens can be cut sharply at small accuracy cost",
         "a level with ≤ 50% of R1's tokens within 2 points of R1",
         f"R4 at {c3['token_fraction_of_r1']['R4']:.0%} of the tokens: "
         f"−{c3['loss_points']['R4']:.1f} points (R3 at "
         f"{c3['token_fraction_of_r1']['R3']:.0%}: {_ci(r3)}; one seed)",
         c3["verdict"]),
        ("4. Deterministic checks catch most wrong extractions",
         "recall ≥ 50% at precision ≥ 70%",
         f"recall {c4['recall']:.0%} at precision {c4['precision']:.0%} (served model: "
         f"{served['recall']:.0%} at {served['precision']:.0%})", c4["verdict"]),
    ]  # fmt: skip
    out = ["| Claim | Supported if (fixed before the test run) | Test result | Verdict |",
           "| --- | --- | --- | --- |"]  # fmt: skip
    out += [f"| {a} | {b} | {c} | **{d}** |" for a, b, c, d in rows]
    out += ["", "Differences in F1 points with paired 95% bootstrap intervals over receipts; "
                "fine-tuned JSON is averaged per receipt over its 3 seeds."]  # fmt: skip
    return "\n".join(out)


def deployment_table(res: Path) -> str:
    sc = _j(res, "c26", "summary.json")
    c25, c27, c24 = (_j(res, c, "summary.json") for c in ("c25", "c27", "c24"))
    u1, u32 = sc["scenarios"]["json_u1"], sc["scenarios"]["json_u32"]
    gg = {q: c24["runs"][q] for q in ("F16", "Q8_0", "Q4_K_M")}
    size = c24["sizes_gb"]
    out = ["| Serving | Measured |", "| --- | --- |",
           f"| vLLM fp16 on a Modal T4 (the API) | {u1['throughput_rps']:.2f} receipts/s at 1 "
           f"request in flight (p50 {u1['p50_s']:.1f} s); {u32['throughput_rps']:.2f} at 32 "
           f"(p50 {u32['p50_s']:.1f} s, p95 {u32['p95_s']:.1f} s); "
           f"${u32['cost_per_1000_usd']['gpu_only']:.3f} per 1,000 receipts in GPU time at 32 in "
           f"flight, ${u1['cost_per_1000_usd']['gpu_only']:.2f} at 1 (GPU only); cold "
           f"start {sc['cold_start_s']} s; F1 on the 100 test receipts through the live API "
           f"{c25['live_f1_all']:.3f} ({c25['c19_f1_all']:.3f} offline; the difference is one "
           "receipt recovered by the API's constrained retry) |",
           f"| transformers fp16 on Hugging Face ZeroGPU (the [demo]({SPACE})) | the same "
           f"outputs as vLLM on {c27['identical_receipts']} of {c27['n']} test receipts; "
           f"{c27['latency_p50_s']:.1f} s per receipt for a visitor (p50, including the wait for "
           f"a GPU), model time {c27['model_p50_s']:.1f} s |",
           "| llama.cpp GGUF on 4 CPU cores (Kaggle), CORD validation | " + "; ".join(
               f"{q} {gg[q]['f1']:.3f} F1, {size[q]:.2f} GB, {gg[q]['wall_s'] / 100:.0f} s per "
               "receipt" for q in gg)
           + f" (plus a {size['mmproj']:.2f} GB vision projector) |"]  # fmt: skip
    return "\n".join(out)


def ablations_table(res: Path) -> str:
    b = {c["tag"]: c for c in _j(res, "c18", "summary_b.json")["comparisons"]}
    a = {c["tag"]: c for c in _j(res, "c18", "summary_a.json")["comparisons"]}
    m = _j(res, "c18_1", "summary.json")["merged"]
    v = _j(res, "c21", "verdicts.json")
    cd = v["constrained_minus_free_r4"]
    r4_loss = 100 * (m["r2"]["f1"] - m["r4"]["f1"])
    out = ["| Change (seed 1; CORD validation unless noted) | Effect on F1, points | Note |",
           "| --- | --- | --- |",
           "| Plain LoRA on the fp16 base instead of QLoRA (A4) | "
           f"{_ci(b['a4_fp16']['bootstrap'])} | but it loses {r4_loss:.1f} points at the "
           "serving resolution, so it was not released |",
           f"| Training at the serving resolution R4 (A1) | {_ci(b['a1_r4']['bootstrap'])} | "
           "no measurable difference |",
           "| 100 / 200 / 400 training receipts instead of 800 (A5) | " + " / ".join(
               f"{a[t]['diff_points']:+.1f}" for t in ("a5_n100", "a5_n200", "a5_n400")) +
           " | still rising at 800 |",
           f"| Schema-constrained decoding at R4 (CORD test) | {_ci(cd)} | parse failures "
           f"{cd['parse_failures']['free']:.0%} → {cd['parse_failures']['cd']:.0%}; the API "
           "uses it only as a retry |"]  # fmt: skip
    return "\n".join(out)


def release_block(root: Path) -> str:
    from rvlm.eval.golden import RELEASES, load_releases

    rel = load_releases(root / RELEASES)
    if not rel:
        return ("No release recorded yet: the accuracy gate (`scripts/eval_gate.py`) records "
                "each release in `results/releases.json`.")  # fmt: skip
    out = ["| Release | Date | Golden-set F1 (50 CORD validation receipts) | Measured on |",
           "| --- | --- | --- | --- |"]  # fmt: skip
    for r in rel:
        out.append(f"| {r['version']} | {r['date'][:10]} | {r['golden']['f1']:.3f} | "
                   f"{r['endpoint']} |")  # fmt: skip
    return "\n".join(out)


def glance(res: Path) -> str:
    """The README's first screen: the headline, the deployed number, routing and cost."""
    rows = {r["name"]: r for r in _j(res, "c19", "summary.json")["rows"]}
    v = _j(res, "c21", "verdicts.json")
    sv = _served(res)
    sc = _j(res, "c26", "summary.json")["scenarios"]
    u1, u32 = sc["json_u1"]["cost_per_1000_usd"], sc["json_u32"]["cost_per_1000_usd"]
    return "\n".join([
        f"- **Accuracy (CORD v2 test, 100 receipts, field-level F1):** "
        f"{v['f_json']['f1_seed_averaged']:.2f} fine-tuned (mean of 3 seeds) against "
        f"{rows['b0_json']['f1']:.2f} for the same model zero-shot and "
        f"{rows['b1']['f1']:.2f} for the 4B model zero-shot. The deployed model, at the "
        f"smaller serving resolution, scores {rows['f_json_s1_r4']['f1']:.2f}.",
        f"- **Review routing:** arithmetic checks send {sv['review']} of {sv['n']} receipts to "
        f"review, and {sv['precision']:.0%} of those are wrong; they catch "
        f"{sv['recall']:.0%} of wrong receipts, so {sv['accepted_wrong']} of the "
        f"{sv['accepted']} accepted receipts still have at least one wrong field.",
        f"- **GPU cost on a T4:** ${u32['gpu_only']:.2f} per 1,000 receipts with 32 requests "
        f"in flight, ${u1['gpu_only']:.2f} with one at a time (GPU time only; human review "
        "of the flagged receipts costs more than either).",
    ])  # fmt: skip


def placeholders(res: Path) -> str:
    """How much of the zero-shot gap is placeholder zeros (unprinted fields written as 0)."""

    def row(run):
        p = _preds(res, run)
        zeros = sum(r["placeholder_zeros"] for r in p) / len(p)
        clean = [dict(r, fp=r["fp"] - r["placeholder_zeros"]) for r in p]
        return micro_f1(p), micro_f1(clean), zeros

    b0, b2 = row("b0_json"), row("b2")
    ft = _j(res, "c21", "verdicts.json")["f_json"]["f1_seed_averaged"]
    return (f"Part of the gain is the output convention rather than reading: zero-shot, the "
            f"2B model writes {b0[2]:.1f} placeholder zeros per receipt for fields that are not "
            f"printed (the OCR pipeline {b2[2]:.1f}), and each one is a false positive. Not "
            f"counting them, zero-shot JSON would score {b0[1]:.3f} instead of {b0[0]:.3f} and "
            f"the OCR pipeline {b2[1]:.3f} instead of {b2[0]:.3f}; fine-tuning still leads by "
            f"{100 * (ft - b0[1]):.0f} points.")  # fmt: skip


BLOCKS = {"results": results_table, "claims": claims_table, "deployment": deployment_table,
          "ablations": ablations_table, "glance": glance,
          "placeholders": placeholders}  # fmt: skip


def render(name: str, res: Path, root: Path) -> str:
    if name == "release":
        return release_block(root)
    return BLOCKS[name](res)


def fill(text: str, res: Path, root: Path) -> str:
    def sub(m):
        return f"{m.group(1)}{render(m.group(2), res, root)}\n{m.group(4)}"

    return _BLOCK.sub(sub, text)


def block_names(text: str) -> list[str]:
    return [m.group(2) for m in _BLOCK.finditer(text)]
