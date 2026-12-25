"""C21 (Mac, no GPU): claim verdicts from the test run, by the pre-registered rules.

    python scripts/smoke_c21.py

Reads only committed files: results/c19 (test predictions), results/c17/rule_settings.json
(validation-layer settings measured on gold labels), results/c15 (prompt overhead), and
config decision_rules. Writes results/c21/verdicts.json and results/c21/verdicts.md.

Checks before computing: the config is byte-identical to the one the test run recorded
(results/c19/frozen.json), so the thresholds are the ones that were fixed before the test
data was seen, and every required test run is present.
"""

from __future__ import annotations

import hashlib
import json
import sys


def main() -> int:
    from rvlm.config import load_config
    from rvlm.eval import verdicts

    cfg = load_config()
    res = cfg.resolve(cfg.paths.results_dir)
    frozen = json.loads((res / "c19" / "frozen.json").read_text())
    now = hashlib.sha256(cfg.resolve("configs/config.yaml").read_bytes()).hexdigest()
    if now != frozen["config_sha256"]:
        print("configs/config.yaml changed since the test run: verdicts would not use the "
              "rules the test run was frozen under.")  # fmt: skip
        print("C21 SMOKE FAILED")
        return 1
    v = verdicts.compute(cfg, res)
    out = res / "c21"
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdicts.json").write_text(json.dumps(v, indent=1) + "\n")
    md = verdicts.markdown(v)
    (out / "verdicts.md").write_text(md)
    print(md)
    c3 = v["claim3"]
    print("Resolution sweep (seed 1, test):")
    for lv in c3["levels"]:
        print(
            f"  {lv['name']}: F1 {lv['f1']}  visual tokens {lv['visual_tokens']} "
            f"({100 * c3['token_fraction_of_r1'][lv['name']]:.0f}% of R1)  wall {lv['wall_s']} s"
        )
    c4 = v["claim4"]
    print("Validation layer on test (wrong = not an exact match):")
    for s, x in c4["per_seed"].items():
        print(
            f"  {s}: review {x['review_rate']:.0%}, precision {x['precision']}, "
            f"recall {x['recall']} (base wrong rate {x['base_wrong_rate']})"
        )
    sc = c4["served_configuration"]
    print(
        f"  served (seed 1, R4): review {sc['review_rate']:.0%}, precision {sc['precision']}, "
        f"recall {sc['recall']}; checks that fired: {sc['fires']}"
    )
    print(
        "Weakest fields, F-JSON over 3 seeds at R2:",
        [(f["field"], f["f1"]) for f in v["weakest_fields"]],
    )
    print(
        "Weakest fields, served (seed 1, R4):",
        [(f["field"], f["f1"]) for f in v["served_weakest_fields"]],
    )
    ok = all(v[k]["verdict"] in ("supported", "falsified", "inconclusive")
             for k in ("claim1", "claim2a", "claim2b", "claim3", "claim4"))  # fmt: skip
    print("C21 SMOKE OK" if ok else "C21 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
