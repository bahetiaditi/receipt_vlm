"""C11 (Kaggle, T4 x2): F-JSON seed 0, the first full fine-tuning run, and its timing.

Trains QLoRA on all 800 training receipts (micro-batch 2 x 8 accumulation = 16, 3 epochs,
validation loss each epoch), saves the adapter, checks it in process on 20 validation
receipts, then scores all 100 validation receipts through vLLM with the adapter on GPU 1
(rvlm.train.experiment). Compares with the zero-shot baselines on the same receipts:
B0 (2B, image), B2 (2B, OCR text) and B1 (4B, image; the bar to match is its 0.746).

Validation numbers pick nothing here (fixed epochs, fixed hyperparameters); they show
whether the run worked and how long one run costs, which re-plans Section 7's budget.

Long run: use "Save Version" -> "Save & Run All (Commit)" so it runs in the background,
with SMOKE = "smoke_c11.py", NEED_VLLM = True, NEED_OCR = False, Accelerator T4 x2.
Afterwards download results_c11.zip and adapter_f_json_s0.zip from the version's Output.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter

PLAN_TAG = "f_json_s0"


def main() -> int:
    # Training sees one T4 (no DataParallel); vLLM is started on GPU 1 with its own env.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from rvlm.config import load_config
    from rvlm.data import cord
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
    out_dir = res_dir / "c11"
    adapter_root = cfg.resolve("../adapters")
    print(f"{len(train_recs)} train / {len(val_recs)} validation receipts; "
          f"{experiment.gpu_count()} GPUs")  # fmt: skip

    plan = experiment.Plan(fmt="json", seed=0, tag=PLAN_TAG)
    result = experiment.run(cfg, plan, train_recs, val_recs, out_dir, adapter_root)
    fj = result["summary"]

    cols = ["f1", "precision", "recall", "ted", "exact", "parse_failure_rate",
            "mean_output_tokens", "placeholder_zeros_per_receipt"]  # fmt: skip
    base = {
        "B0 2B zero-shot": json.loads((res_dir / "c07_1" / "b0_json_v2_rescored.json").read_text()),
        "B2 2B OCR text": json.loads((res_dir / "c08" / "b2_json_v1.json").read_text()),
        "B1 4B zero-shot": json.loads((res_dir / "c09" / "b1_json_v2.json").read_text()),
        "F-JSON 2B s0": fj,
    }  # fmt: skip
    print("\n" + "condition".ljust(18) + "".join(col[:10].rjust(11) for col in cols))
    for name, s in base.items():
        print(name.ljust(18) + "".join(f"{s[col]!s:>11}" for col in cols))
    print("F1 by group:", json.dumps({n: s["by_group"] for n, s in base.items()}))

    rows_fj = load_rows(out_dir / f"preds_{PLAN_TAG}.jsonl")
    comparisons = {}
    for name, path in (("B1", res_dir / "c09" / "preds_b1_json_v2.jsonl"),
                       ("B0", res_dir / "c07_1" / "preds_b0_json_v2_rescored.jsonl")):  # fmt: skip
        rows = load_rows(path)
        boot = paired_bootstrap(rows, rows_fj, cfg.eval.bootstrap_resamples, cfg.eval.ci_level)
        by_id = {r["id"]: r for r in rows}
        wins = Counter((r["f1"] > by_id[r["id"]]["f1"]) - (r["f1"] < by_id[r["id"]]["f1"])
                       for r in rows_fj)  # fmt: skip
        comparisons[name] = boot | {"better": wins[1], "worse": wins[-1], "tied": wins[0]}
        print(f"F-JSON - {name} micro F1: {boot['diff']:+.4f}, 95% paired bootstrap "
              f"[{boot['lo']:+.4f}, {boot['hi']:+.4f}]; per receipt better {wins[1]}, "
              f"worse {wins[-1]}, tied {wins[0]}")  # fmt: skip

    tl = result["train_log"]
    hours = (tl["train_s"] + tl["base_load_s"] + (tl["eval_wall_s"] or 0)) / 3600
    print(f"Cost of one run: {tl['train_s'] / 60:.0f} min training + "
          f"{(tl['eval_wall_s'] or 0) / 60:.1f} min validation scoring; whole script "
          f"{(time.perf_counter() - t0) / 60:.0f} min "
          f"({hours:.2f} GPU hours of training + eval)")  # fmt: skip
    summary = {"f_json_s0": fj, "train_log": tl, "comparisons": comparisons,
               "script_minutes": round((time.perf_counter() - t0) / 60, 1)}  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("Validation only: reported numbers come from the test run (C17).")

    ok = fj["receipts"] == len(val_recs) and fj["parse_failure_rate"] < 1.0
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c11_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c11")
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c11", "zip", stage))
        print("ADAPTER:", shutil.make_archive(f"/kaggle/working/adapter_{PLAN_TAG}", "zip",
                                              result["adapter_dir"]))  # fmt: skip
    print("C11 SMOKE PASSED" if ok else "C11 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
