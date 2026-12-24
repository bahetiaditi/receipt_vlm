"""C17 (Mac, no GPU): validation layer — measure the checks, route to review.

    python scripts/smoke_c17.py

Uses the CORD parquet already in data/hf_cache from C3 (downloads it if missing) and the
validation predictions committed in C13 and C16. Writes results/c17/.

1. Settings, from correct labels only (the 800 CORD train labels; no predictions, no
   validation data): for each check, the smallest tolerance in rules.audit_tolerances at
   which it fails at most rules.max_gold_failure_rate (5%) of the labels it applies to.
   A check that never gets there is advisory: reported, never routing. parse and schema
   are always active. Saved to rules.settings_file (results/c17/rule_settings.json),
   which the API (C22) loads.
2. Held-out check on the 100 validation labels. Criterion fixed before running: every
   active check passes >= 95% of the validation labels it applies to.
3. Routing on three sets of saved validation predictions:
       c13 f_json_s1     the deployed seed, training resolution (R2)
       c16 free_r4       the served configuration (free decoding at R4)  <- primary
       c16 cd_r4         schema-constrained decoding at R4
   A prediction is wrong if it is not an exact match (F1 < 1). Reports review rate, flag
   precision (wrong | review), flag recall (review | wrong), exact-match rate and mean F1
   of auto-accepted vs reviewed receipts, and what each check catches. Criterion fixed
   before running: routing is useful if flag precision on the primary set is above its
   base wrong rate (a random router's precision).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PRED_SETS = {
    "f_json_s1_r2": "c13/preds_f_json_s1.jsonl",
    "free_r4": "c16/preds_f_json_free_r4.jsonl",
    "cd_r4": "c16/preds_f_json_cd_r4.jsonl",
}
PRIMARY = "free_r4"


def gold_rates(labels: list[dict], settings) -> dict:
    from rvlm.validate.arith import Outcome
    from rvlm.validate.layer import CHECKS, route, run_checks

    fails, applies, routed = Counter(), Counter(), 0
    for lab in labels:
        res = run_checks(lab, settings.tolerances)
        for r in res:
            if r.outcome is not Outcome.NA:
                applies[r.check] += 1
                fails[r.check] += r.outcome is Outcome.FAIL
        routed += route(res, settings.active)[0] == "review"
    rates = {c: round(fails[c] / applies[c], 4) if applies[c] else None for c in CHECKS}
    return {
        "fail_rate": rates,
        "applies": dict(applies),
        "review_rate": round(routed / len(labels), 4),
    }


def route_predictions(rows: list[dict], settings) -> tuple[dict, list[dict]]:
    from rvlm.formats.codecs import JsonCodec
    from rvlm.validate.arith import Outcome
    from rvlm.validate.layer import CHECKS, route, run_checks

    codec, per = JsonCodec(), []
    for row in rows:
        receipt = codec.decode(row["text"]).receipt if row.get("text") is not None else None
        res = run_checks(receipt, settings.tolerances)
        decision, reasons = route(res, settings.active)
        per.append({"id": row["id"], "f1": row["f1"], "wrong": row["f1"] < 1.0,
                    "decision": decision, "reasons": reasons,
                    "failed": [r.check for r in res if r.outcome is Outcome.FAIL],
                    "details": {r.check: r.detail for r in res
                                if r.outcome is Outcome.FAIL and r.detail}})  # fmt: skip
    n = len(per)
    wrong = [p for p in per if p["wrong"]]
    review = [p for p in per if p["decision"] == "review"]
    auto = [p for p in per if p["decision"] == "auto"]
    tp = sum(p["wrong"] for p in review)

    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    checks = {}
    for c in CHECKS:
        fired = [p for p in per if c in p["failed"]]
        checks[c] = {"fires": len(fired), "on_wrong": sum(p["wrong"] for p in fired),
                     "active": c in settings.active}  # fmt: skip
    summary = {
        "n": n, "wrong": len(wrong), "base_wrong_rate": round(len(wrong) / n, 4),
        "review": len(review), "review_rate": round(len(review) / n, 4),
        "flag_precision": round(tp / len(review), 4) if review else None,
        "flag_recall": round(tp / len(wrong), 4) if wrong else None,
        "exact_overall": round(1 - len(wrong) / n, 4),
        "exact_auto": round(1 - sum(p["wrong"] for p in auto) / len(auto), 4) if auto else None,
        "f1_overall": mean([p["f1"] for p in per]),
        "f1_auto": mean([p["f1"] for p in auto]), "f1_review": mean([p["f1"] for p in review]),
        "checks": checks,
        # Advisory checks as if they were active: what routing on them would add.
        "all_checks_review_rate": round(sum(bool(p["failed"]) for p in per) / n, 4),
        "all_checks_recall": round(sum(bool(p["failed"]) for p in wrong) / len(wrong), 4)
        if wrong else None,
    }  # fmt: skip
    return summary, per


def evaluate(train_labels, val_labels, results_dir: Path, cfg) -> dict:
    from rvlm.infer.report import load_rows
    from rvlm.validate.layer import choose_settings

    out_dir = results_dir / "c17"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = choose_settings(train_labels, cfg.rules.audit_tolerances,
                               cfg.rules.max_gold_failure_rate)  # fmt: skip
    settings.save(cfg.resolve(cfg.rules.settings_file))
    val = gold_rates(val_labels, settings)
    limit = cfg.rules.max_gold_failure_rate
    held = {c: r is None or r <= limit for c, r in val["fail_rate"].items() if c in settings.active}
    routing, per_all = {}, {}
    for name, rel in PRED_SETS.items():
        routing[name], per_all[name] = route_predictions(load_rows(results_dir / rel), settings)
        with (out_dir / f"flags_{name}.jsonl").open("w") as f:
            for p in per_all[name]:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
    p = routing[PRIMARY]
    summary = {
        "settings": {"tolerances": settings.tolerances, "active": settings.active,
                     "train_labels": settings.gold_receipts},
        "train_gold_fail_rates": settings.gold_fail_rates,
        "validation_gold": val,
        "criterion_gold_held_out": {"per_active_check": held, "met": all(held.values())},
        "routing": routing,
        "criterion_routing_useful": {
            "primary": PRIMARY, "flag_precision": p["flag_precision"],
            "base_wrong_rate": p["base_wrong_rate"],
            "met": p["flag_precision"] is not None and p["flag_precision"] > p["base_wrong_rate"],
        },
    }  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def report(s: dict) -> None:
    print("\n==== C17 settings (from 800 train labels) ====")
    for c, rates in s["train_gold_fail_rates"].items():
        state = "ACTIVE  " if c in s["settings"]["active"] else "advisory"
        tol = s["settings"]["tolerances"][c]
        print(f"  {c:32s} {state} tol={tol:<6} train gold fail by tol: {rates}")
    print("  parse, schema: always active")
    v = s["validation_gold"]
    print("\n==== Held-out: validation gold labels ====")
    for c, r in v["fail_rate"].items():
        print(f"  {c:32s} fail {r}  (applies to {v['applies'].get(c, 0)})")
    print(f"  correct labels sent to review: {v['review_rate']:.1%}")
    print(f"  criterion (every active check passes >=95%): {s['criterion_gold_held_out']['met']}")
    print("\n==== Routing on validation predictions (wrong = not exact match) ====")
    for name, r in s["routing"].items():
        print(f"  [{name}] n={r['n']} wrong={r['wrong']} review={r['review']} "
              f"({r['review_rate']:.0%})  precision={r['flag_precision']}  "
              f"recall={r['flag_recall']}")  # fmt: skip
        print(
            f"      exact: overall {r['exact_overall']}  auto {r['exact_auto']} | "
            f"F1: overall {r['f1_overall']} auto {r['f1_auto']} review {r['f1_review']}"
        )
        fired = {c: f"{x['fires']}/{x['on_wrong']}" for c, x in r["checks"].items() if x["fires"]}
        print(f"      fires/on-wrong per check: {fired}")
        print(
            f"      if advisory checks also routed: review {r['all_checks_review_rate']:.0%}, "
            f"recall {r['all_checks_recall']}"
        )
    u = s["criterion_routing_useful"]
    print(
        f"\n  criterion (precision {u['flag_precision']} > base wrong rate "
        f"{u['base_wrong_rate']} on {u['primary']}): {u['met']}"
    )


def main() -> int:
    from rvlm.config import load_config
    from rvlm.data import cord

    cfg = load_config()
    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("train", "validation"))  # fmt: skip
    train = [r.label for r in cord.iter_split("train", paths["train"]) if r.label]
    val = [r.label for r in cord.iter_split("validation", paths["validation"]) if r.label]
    print(f"labels: train {len(train)}, validation {len(val)}")
    s = evaluate(train, val, cfg.resolve(cfg.paths.results_dir), cfg)
    report(s)
    ok = s["criterion_gold_held_out"]["met"] and len(train) == 800 and len(val) == 100
    print("\nC17 smoke:", "OK" if ok else "CHECK ABOVE")
    print("Commit results/c17/ (summary.json, rule_settings.json, flags_*.jsonl).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
