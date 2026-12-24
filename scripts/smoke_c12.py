"""C12 (Kaggle, T4 x2): F-TOON seed 0, then the format comparison against F-JSON seed 0.

Same runner, data, hyperparameters and seed as C11's F-JSON; only the target syntax
(TOON, comma delimiter, pad mode) and the one-line instruction ("... as TOON.") change.
One seed, as decided after C5 (REFERENCE 3.8 of the handoff, 6.4 of the reference).

Reports F-TOON beside F-JSON on the same 100 validation receipts: F1, exact match, parse
failures and how many needed the lenient TOON decoder, output tokens counted by the
server, the paired bootstrap F-TOON - F-JSON, and a validation preview of the claim 2a
and 2b verdicts under the locked thresholds (the reported verdicts come from test, C17).

Long run: "Save Version -> Save & Run All (Commit)", SMOKE = "smoke_c12.py",
NEED_VLLM = True, NEED_OCR = False, Accelerator T4 x2. Download results_c12.zip and
adapter_f_toon_s0.zip from the version's Output.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter

PLAN_TAG = "f_toon_s0"


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # training on GPU 0, vLLM on GPU 1
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.eval.claims import claim2a, claim2b
    from rvlm.eval.stats import paired_bootstrap
    from rvlm.infer.report import load_rows
    from rvlm.train import experiment

    cfg = load_config()
    c = cfg.data.cord
    t0 = time.perf_counter()
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("train", "validation"))  # fmt: skip
    train_recs = list(cord.iter_split("train", paths["train"]))
    val_recs = list(cord.iter_split("validation", paths["validation"]))
    res_dir = cfg.resolve(cfg.paths.results_dir)
    out_dir = res_dir / "c12"
    print(f"{len(train_recs)} train / {len(val_recs)} validation receipts; "
          f"{experiment.gpu_count()} GPUs; TOON settings: {cfg.formats.toon_delimiter}, "
          f"{cfg.formats.toon_nonuniform}")  # fmt: skip

    plan = experiment.Plan(fmt="toon", seed=0, tag=PLAN_TAG)
    result = experiment.run(cfg, plan, train_recs, val_recs, out_dir, cfg.resolve("../adapters"))
    ft = result["summary"]
    fj = json.loads((res_dir / "c11" / "f_json_s0.json").read_text())
    b0j = json.loads((res_dir / "c07_1" / "b0_json_v2_rescored.json").read_text())
    b0t = json.loads((res_dir / "c07_1" / "b0_toon_v1_rescored.json").read_text())

    cols = ["f1", "precision", "recall", "ted", "exact", "parse_failure_rate", "recovered_rate",
            "mean_output_tokens"]  # fmt: skip
    print("\n" + "condition".ljust(18) + "".join(col[:10].rjust(11) for col in cols))
    for name, s in (("B0-JSON zero-shot", b0j), ("B0-TOON zero-shot", b0t),
                    ("F-JSON s0", fj), ("F-TOON s0", ft)):  # fmt: skip
        print(name.ljust(18) + "".join(f"{s.get(col)!s:>11}" for col in cols))
    print("F1 by group:", json.dumps({"F-JSON": fj["by_group"], "F-TOON": ft["by_group"]}))

    rows_fj = load_rows(res_dir / "c11" / "preds_f_json_s0.jsonl")
    rows_ft = load_rows(out_dir / f"preds_{PLAN_TAG}.jsonl")
    boot = paired_bootstrap(rows_fj, rows_ft, cfg.eval.bootstrap_resamples, cfg.eval.ci_level)
    by_id = {r["id"]: r for r in rows_fj}
    wins = Counter((r["f1"] > by_id[r["id"]]["f1"]) - (r["f1"] < by_id[r["id"]]["f1"])
                   for r in rows_ft)  # fmt: skip
    tok_pairs = [(by_id[r["id"]]["output_tokens"], r["output_tokens"]) for r in rows_ft
                 if r["output_tokens"] and by_id[r["id"]]["output_tokens"]]  # fmt: skip
    j_tok = sum(a for a, _ in tok_pairs) / len(tok_pairs)
    t_tok = sum(b for _, b in tok_pairs) / len(tok_pairs)
    print(f"F-TOON - F-JSON micro F1: {boot['diff']:+.4f}, 95% paired bootstrap "
          f"[{boot['lo']:+.4f}, {boot['hi']:+.4f}]; per receipt TOON better {wins[1]}, "
          f"worse {wins[-1]}, tied {wins[0]}")  # fmt: skip
    print(
        f"Output tokens on the same {len(tok_pairs)} receipts: JSON {j_tok:.1f}, TOON "
        f"{t_tok:.1f} ({1 - t_tok / j_tok:+.1%} saving; C5 measured -3.6% on the labels)"
    )

    r = cfg.decision_rules
    v2a = claim2a(b0j["f1"], b0t["f1"], r)
    v2b = claim2b(fj["f1"], ft["f1"], j_tok, t_tok, r)
    print(f"Claim 2a (validation preview): {v2a['verdict']}, gap {v2a['gap_points']} points")
    print(f"Claim 2b (validation preview): {v2b['verdict']}, gap {v2b['gap_points']} points "
          f"(accuracy {v2b['accuracy_criterion']}), token saving {v2b['token_saving']:.1%} "
          f"(tokens {v2b['token_criterion']}); one TOON seed, so no seed range")  # fmt: skip

    summary = {"f_toon_s0": ft, "train_log": result["train_log"],
               "f_toon_minus_f_json": boot | {"better": wins[1], "worse": wins[-1],
                                              "tied": wins[0]},
               "output_tokens_same_receipts": {"json": round(j_tok, 1), "toon": round(t_tok, 1)},
               "claim2a_validation": v2a, "claim2b_validation": v2b,
               "script_minutes": round((time.perf_counter() - t0) / 60, 1)}  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("Validation only: reported numbers and verdicts come from the test run (C17).")

    ok = ft["receipts"] == len(val_recs) and ft["parse_failure_rate"] < 1.0
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c12_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c12")
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c12", "zip", stage))
        print("ADAPTER:", shutil.make_archive(f"/kaggle/working/adapter_{PLAN_TAG}", "zip",
                                              result["adapter_dir"]))  # fmt: skip
    print("C12 SMOKE PASSED" if ok else "C12 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
