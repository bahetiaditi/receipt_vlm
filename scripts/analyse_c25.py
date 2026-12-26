"""Where the C25 gap comes from (post hoc, local; no Modal needed).

    python scripts/analyse_c25.py

C25's rule (live F1 within 1.0 point of C19 on the same receipts) failed upwards: live
0.8186 vs C19 0.8023, +1.63 points, with 97 of 100 receipts identical. This script lists
the receipts whose live receipt differs from C19's and splits the gap between the API's
retry (a JSON parse failure is retried once with constrained decoding, REFERENCE 8.2; the
C19 harness has no retry) and the other differences. The verdict of the rule is not
changed: this is an explanation, written to results/c25/analysis.json and labelled post hoc.
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    from rvlm.config import load_config
    from rvlm.eval.stats import micro_f1
    from rvlm.formats.codecs import JsonCodec
    from rvlm.infer.report import load_rows

    cfg = load_config()
    res = cfg.resolve(cfg.paths.results_dir)
    live = {r["id"]: r for r in load_rows(res / "c25" / "preds_live_json.jsonl")}
    c19 = {r["id"]: r for r in load_rows(res / "c19" / "preds_f_json_s1_r4.jsonl")}
    ids = sorted(live)

    def f1(rows) -> float:
        return round(micro_f1(list(rows)), 4)

    differ = [i for i in ids if live[i]["receipt"] != JsonCodec().decode(c19[i]["text"]).receipt]
    retried = [i for i in ids if live[i].get("retry")]
    rows = []
    for i in differ:
        a, b = c19[i], live[i]
        rows.append({"id": i, "retry": b.get("retry"), "c19_parsed": a.get("parsed"),
                     "c19": {k: a[k] for k in ("tp", "fp", "fn")},
                     "live": {k: b[k] for k in ("tp", "fp", "fn")},
                     "c19_f1": f1([a]), "live_f1": f1([b])})  # fmt: skip
    f1_live, f1_c19 = f1(live[i] for i in ids), f1(c19[i] for i in ids)
    # the live run with each retried receipt scored as C19 scored it (an estimate of the
    # API without its retry; the first attempt itself is not stored)
    no_retry = f1(c19[i] if i in retried else live[i] for i in ids)
    gap = round(100 * (f1_live - f1_c19), 2)
    verdict = f"{'failed' if abs(gap) > 1.0 else 'passed'}: {gap:+.2f} points vs the 1.0 bound"
    out = {
        "post_hoc": True,
        "rule_verdict_unchanged": verdict,
        "receipts": len(ids), "identical": len(ids) - len(differ), "differing": rows,
        "retried": retried, "f1_live": f1_live, "f1_c19": f1_c19,
        "f1_live_retried_scored_as_c19": no_retry,
        "gap_points": gap,
        "gap_from_retry_points": round(100 * (f1_live - no_retry), 2),
        "gap_from_other_differences_points": round(100 * (no_retry - f1_c19), 2),
    }  # fmt: skip
    (res / "c25" / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"==== C25 gap, post hoc: live {f1_live} vs C19 {f1_c19} "
          f"({out['gap_points']:+.2f} points) ====")  # fmt: skip
    print(f"  identical receipts {out['identical']}/{len(ids)}; retried: {retried}")
    for r in rows:
        print(f"  {r['id']}  retry={r['retry']}  C19 parsed={r['c19_parsed']} {r['c19']} "
              f"F1 {r['c19_f1']}  ->  live {r['live']} F1 {r['live_f1']}")  # fmt: skip
    print(
        f"  from the retry: {out['gap_from_retry_points']:+.2f} points; from the other "
        f"differences: {out['gap_from_other_differences_points']:+.2f} points"
    )
    print(
        f"  without the retry (estimate) live F1 would be {no_retry} "
        f"({100 * (no_retry - f1_c19):+.2f} vs C19); the rule's verdict stays: "
        f"{out['rule_verdict_unchanged']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
