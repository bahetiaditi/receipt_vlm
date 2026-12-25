"""C21: claim verdicts from the test run (results/c19), by the rules in config.

Nothing here generates or rescores predictions: every number comes from the saved test
runs, so the verdicts can be recomputed on any machine without a GPU. The rules are
those of REFERENCE 9.3 (config ``decision_rules``, locked by a test) and the statistics
those of REFERENCE 9.4:

- intervals are paired percentile bootstraps over receipts, 1,000 resamples;
- F-JSON, the three-seed condition, enters a comparison with per-receipt TP/FP/FN
  averaged over the seeds before bootstrapping; the seed range is reported beside it;
- F-TOON and the resolution sweep have one seed and are reported as such.

Claim 3's visual tokens come from the server's prompt-token counts minus the fixed text
of the prompt (19 tokens, measured in C15 as prompt minus visual tokens at every level).
Claim 4 routes the saved F-JSON test outputs with the settings C17 measured on gold
labels; it is computed per seed and averaged, and also for the served configuration.
"""

from __future__ import annotations

import json
from pathlib import Path

from rvlm.config import Config
from rvlm.eval.claims import claim1, claim2a, claim2b, claim3, claim4, seed_spread
from rvlm.eval.stats import micro_f1, paired_bootstrap
from rvlm.infer.report import load_rows

RUN = "c19"
SEEDS = ("f_json_s0", "f_json_s1", "f_json_s2")
SWEEP = (("R1", "f_json_s1_r1"), ("R2", "f_json_s1"), ("R3", "f_json_s1_r3"),
         ("R4", "f_json_s1_r4"), ("R5", "f_json_s1_r5"))  # fmt: skip
SERVED = "f_json_s1_r4"  # the release (seed 1) at the serving resolution, free decoding


def rows(res: Path, name: str) -> list[dict]:
    return load_rows(res / RUN / f"preds_{name}.jsonl")


def summary(res: Path, name: str) -> dict:
    return json.loads((res / RUN / f"{name}.json").read_text())


def seed_average(runs: list[list[dict]]) -> list[dict]:
    """Per-receipt TP/FP/FN averaged over seeds (REFERENCE 9.4)."""
    by_id = [{r["id"]: r for r in run} for run in runs]
    ids = list(by_id[0])
    if any(set(b) != set(ids) for b in by_id):
        raise ValueError("seeds were not scored on the same receipts")
    k = len(runs)
    return [{"id": i, **{c: sum(b[i][c] for b in by_id) / k for c in ("tp", "fp", "fn")}}
            for i in ids]  # fmt: skip


def prompt_overhead(res: Path) -> float:
    lv = json.loads((res / "c15" / "summary.json").read_text())["table"]["F-JSON"]
    gaps = {round(x["prompt_tokens"] - x["visual_tokens"], 1) for x in lv}
    if len(gaps) != 1:
        raise ValueError(f"prompt overhead not constant across levels: {gaps}")
    return gaps.pop()


def mean(xs):
    return sum(xs) / len(xs)


def compute(cfg: Config, res: Path) -> dict:
    from rvlm.validate.layer import Settings, route_rows

    r = cfg.decision_rules
    boot = dict(n=cfg.eval.bootstrap_resamples, ci=cfg.eval.ci_level)
    seed_rows = [rows(res, s) for s in SEEDS]
    fj = seed_average(seed_rows)
    fj_f1 = round(micro_f1(fj), 4)
    spread = seed_spread([summary(res, s)["f1"] for s in SEEDS])
    b0, b0t, b1, b2 = (rows(res, n) for n in ("b0_json", "b0_toon", "b1", "b2"))
    f1 = {n: summary(res, n)["f1"] for n in ("b0_json", "b0_toon", "b1", "b2")}
    vs_b0, vs_b2, vs_b1 = (paired_bootstrap(x, fj, **boot) for x in (b0, b2, b1))

    out = {"split": "test", "cord_receipts": len(fj), "f_json": {"f1_seed_averaged": fj_f1,
           "seeds": spread}}  # fmt: skip
    out["claim1"] = claim1(fj_f1, f1["b0_json"], f1["b2"], vs_b0["lo"], vs_b2["lo"], r) | {
        "f_json_minus_b0": vs_b0, "f_json_minus_b2": vs_b2,
        "per_seed_gain_vs_b0": {s: round(100 * (summary(res, s)["f1"] - f1["b0_json"]), 2)
                                for s in SEEDS}}  # fmt: skip
    out["f_json_vs_b1"] = vs_b1 | {"b1_f1": f1["b1"]}

    out["claim2a"] = claim2a(f1["b0_json"], f1["b0_toon"], r) | {
        "b0_toon_minus_b0_json": paired_bootstrap(b0, b0t, **boot),
        "b0_toon_parse_failure_rate": summary(res, "b0_toon")["parse_failure_rate"]}  # fmt: skip

    ft = summary(res, "f_toon_s0")
    toon_rows = rows(res, "f_toon_s0")
    tok = {s: mean([x["output_tokens"] for x in rows(res, s)]) for s in SEEDS}
    toon_tok = mean([x["output_tokens"] for x in toon_rows])
    s0 = summary(res, "f_json_s0")
    out["claim2b"] = claim2b(fj_f1, ft["f1"], mean(list(tok.values())), toon_tok, r) | {
        "compared_with": "F-JSON, seed-averaged (REFERENCE 9.4)",
        "f_toon_minus_f_json": paired_bootstrap(fj, toon_rows, **boot),
        "same_seed_check": claim2b(s0["f1"], ft["f1"], tok["f_json_s0"], toon_tok, r) | {
            "f_toon_minus_f_json_s0": paired_bootstrap(rows(res, "f_json_s0"), toon_rows,
                                                       **boot)},
        "f_toon_parse_failure_rate": ft["parse_failure_rate"]}  # fmt: skip

    over = prompt_overhead(res)
    levels = []
    for name, run in SWEEP:
        rr = rows(res, run)
        levels.append({"name": name, "run": run, "f1": summary(res, run)["f1"],
                       "visual_tokens": round(mean([x["prompt_tokens"] for x in rr]) - over, 1),
                       "wall_s": summary(res, run).get("wall_s")})  # fmt: skip
    r1 = levels[0]
    frac = {lv["name"]: round(lv["visual_tokens"] / r1["visual_tokens"], 3) for lv in levels}
    served_vs_r1 = paired_bootstrap(rows(res, "f_json_s1_r1"), rows(res, SERVED), **boot)
    out["claim3"] = claim3(levels, r) | {
        "levels": levels,
        "token_fraction_of_r1": frac,
        "seed": 1,
        "served_level_minus_r1": served_vs_r1,
    }

    settings = Settings.load(cfg.resolve(cfg.rules.settings_file))
    per_seed = {s: route_rows(rr, settings) for s, rr in zip(SEEDS, seed_rows, strict=True)}
    rec = round(mean([x["recall"] for x in per_seed.values()]), 4)
    prec = round(mean([x["precision"] for x in per_seed.values()]), 4)
    served = route_rows(rows(res, SERVED), settings)
    out["claim4"] = claim4(rec, prec, r) | {
        "per_seed": per_seed, "served_configuration": served,
        "served_verdict": claim4(served["recall"], served["precision"], r)["verdict"]}  # fmt: skip

    cd = paired_bootstrap(rows(res, SERVED), rows(res, "f_json_s1_cd_r4"), **boot)
    free_s, cd_s = summary(res, SERVED), summary(res, "f_json_s1_cd_r4")
    out["constrained_minus_free_r4"] = cd | {
        "free_f1": free_s["f1"], "cd_f1": cd_s["f1"],
        "parse_failures": {"free": free_s["parse_failure_rate"],
                           "cd": cd_s["parse_failure_rate"]}}  # fmt: skip
    out["sroie"] = paired_bootstrap(rows(res, "b0_sroie"), rows(res, "f_sroie"), **boot) | {
        "b0_f1": summary(res, "b0_sroie")["f1"], "f_sroie_f1": summary(res, "f_sroie")["f1"],
        "receipts": len(rows(res, "f_sroie"))}  # fmt: skip
    out["weakest_fields"] = weakest_fields(res, SEEDS)
    out["served_weakest_fields"] = weakest_fields(res, (SERVED,))
    return out


def weakest_fields(res: Path, runs: tuple[str, ...], min_support: int = 10, k: int = 6) -> list:
    """Fields with the lowest F1 (counts pooled over ``runs``), for the failure analysis
    that replaces C21's planned hand checks."""
    pooled: dict[str, list[int]] = {}
    for run in runs:
        for f, m in summary(res, run)["metrics"]["by_field"].items():
            t = pooled.setdefault(f, [0, 0, 0, 0])
            t[0] += m["tp"]
            t[1] += m["fp"]
            t[2] += m["fn"]
            t[3] += m["support"]
    out = []
    for f, (tp, fp, fn, sup) in pooled.items():
        if sup / len(runs) >= min_support:
            out.append({"field": f, "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
                        "support": sup // len(runs), "fp": fp, "fn": fn})  # fmt: skip
    return sorted(out, key=lambda x: x["f1"])[:k]


def _ci(b: dict) -> str:
    return f"{100 * b['diff']:+.1f} [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}]"


def markdown(v: dict) -> str:
    """The verdict table for REFERENCE and the README."""
    c1, c2a, c2b, c3, c4 = (v[k] for k in ("claim1", "claim2a", "claim2b", "claim3", "claim4"))
    s = v["f_json"]["seeds"]
    lv = {x["name"]: x for x in c3["levels"]}
    best = min(c3["loss_points"], key=c3["loss_points"].get) if c3["loss_points"] else None
    lines = [
        f"Test set: CORD {v['cord_receipts']} receipts, SROIE {v['sroie']['receipts']}. "
        "Differences in F1 points, paired 95% bootstrap intervals over receipts.",
        "",
        "| Claim | Verdict | Evidence (test) |",
        "| --- | --- | --- |",
        f"| 1. Fine-tuning beats zero-shot and OCR | {c1['verdict']} | F-JSON "
        f"{v['f_json']['f1_seed_averaged']:.3f} (seeds {s['min']:.3f}–{s['max']:.3f}); vs "
        f"B0-JSON {_ci(c1['f_json_minus_b0'])}; vs B2 {_ci(c1['f_json_minus_b2'])}; vs "
        f"the 4B model {_ci(v['f_json_vs_b1'])} |",
        f"| 2a. A zero-shot TOON gap exists | {c2a['verdict']} | B0-JSON minus B0-TOON "
        f"{c2a['gap_points']:+.1f} (TOON parse failures "
        f"{100 * c2a['b0_toon_parse_failure_rate']:.0f}%) |",
        f"| 2b. Fine-tuning closes it | {c2b['verdict']} | F-TOON minus F-JSON "
        f"{_ci(c2b['f_toon_minus_f_json'])}; output-token saving "
        f"{100 * c2b['token_saving']:+.1f}% (bar +25%, falsified below +15%) |",
        f"| 3. Visual tokens can be cut | {c3['verdict']} | cheapest loss at ≤ 50% of R1's "
        f"tokens: {best} {c3['loss_points'].get(best, 0):.1f} points at "
        f"{100 * c3['token_fraction_of_r1'].get(best, 0):.0f}% of R1's tokens "
        f"(R1 {lv['R1']['f1']:.3f}, R4 {lv['R4']['f1']:.3f}); one seed |",
        f"| 4. Rules catch wrong extractions | {c4['verdict']} | recall "
        f"{100 * c4['recall']:.0f}% at precision {100 * c4['precision']:.0f}% (mean of 3 "
        f"seeds; bar 50% at 70%) |",
        "",
        f"Also: constrained minus free decoding at R4 {_ci(v['constrained_minus_free_r4'])}; "
        f"SROIE, F-SROIE minus zero-shot {_ci(v['sroie'])} "
        f"({v['sroie']['f_sroie_f1']:.3f} against {v['sroie']['b0_f1']:.3f}).",
    ]
    return "\n".join(lines) + "\n"
