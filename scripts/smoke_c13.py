"""C13 (Kaggle, T4 x2): F-JSON seeds 1 and 2 in one session, then the seed spread.

Same runner and settings as C11 (seed 0); only the seed changes, which changes LoRA's
random initialisation, data order and dropout. With three seeds the results report the
mean and range (REFERENCE 6.4), and no difference smaller than the seed range is
claimed, which matters for F-TOON (one seed, 0.889) against F-JSON.

Also prints a validation preview of claim 1 per seed: F-JSON against B0-JSON (2B
zero-shot) and B2 (OCR text), with paired bootstraps. Reported verdicts come from test.

Long run (about 3.3 hours): "Save Version -> Save & Run All (Commit)", SMOKE =
"smoke_c13.py", NEED_VLLM = True, NEED_OCR = False, Accelerator T4 x2. Download
results_c13.zip and adapter_f_json_s1.zip / adapter_f_json_s2.zip from the Output.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

SEEDS = (1, 2)


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # training on GPU 0, vLLM on GPU 1
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.eval.claims import claim1, seed_spread
    from rvlm.eval.stats import paired_bootstrap
    from rvlm.infer.report import load_rows
    from rvlm.train import experiment

    cfg = load_config()
    c = cfg.data.cord
    assert set(SEEDS) | {0} == set(cfg.training.seeds), "seeds must match training.seeds"
    t0 = time.perf_counter()
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("train", "validation"))  # fmt: skip
    train_recs = list(cord.iter_split("train", paths["train"]))
    val_recs = list(cord.iter_split("validation", paths["validation"]))
    res_dir = cfg.resolve(cfg.paths.results_dir)
    out_dir = res_dir / "c13"
    print(f"{len(train_recs)} train / {len(val_recs)} validation receipts; "
          f"{experiment.gpu_count()} GPUs; seeds {SEEDS}")  # fmt: skip

    runs = {0: {"summary": json.loads((res_dir / "c11" / "f_json_s0.json").read_text()),
                "rows": load_rows(res_dir / "c11" / "preds_f_json_s0.jsonl"),
                "train_log": json.loads((res_dir / "c11" / "train_log_f_json_s0.json")
                                        .read_text())}}  # fmt: skip
    adapters = {}
    for seed in SEEDS:
        plan = experiment.Plan(fmt="json", seed=seed, tag=f"f_json_s{seed}")
        result = experiment.run(cfg, plan, train_recs, val_recs, out_dir,
                                cfg.resolve("../adapters"))  # fmt: skip
        runs[seed] = {"summary": result["summary"], "train_log": result["train_log"],
                      "rows": load_rows(out_dir / f"preds_{plan.tag}.jsonl")}  # fmt: skip
        adapters[seed] = result["adapter_dir"]

    rows_b0 = load_rows(res_dir / "c07_1" / "preds_b0_json_v2_rescored.jsonl")
    rows_b2 = load_rows(res_dir / "c08" / "preds_b2_json_v1.jsonl")
    b0 = json.loads((res_dir / "c07_1" / "b0_json_v2_rescored.json").read_text())
    b2 = json.loads((res_dir / "c08" / "b2_json_v1.json").read_text())
    ft = json.loads((res_dir / "c12" / "f_toon_s0.json").read_text())
    n, ci = cfg.eval.bootstrap_resamples, cfg.eval.ci_level

    cols = ["f1", "precision", "recall", "ted", "exact", "parse_failure_rate",
            "mean_output_tokens"]  # fmt: skip
    print("\n" + "condition".ljust(14) + "".join(col[:10].rjust(11) for col in cols)
          + "   eval loss")  # fmt: skip
    verdicts = {}
    for seed in sorted(runs):
        s, tl = runs[seed]["summary"], runs[seed]["train_log"]
        print(f"F-JSON s{seed}".ljust(14) + "".join(f"{s[col]!s:>11}" for col in cols)
              + f"   {tl['eval_loss_by_epoch'][-1][1]}")  # fmt: skip
        vs_b0 = paired_bootstrap(rows_b0, runs[seed]["rows"], n, ci)
        vs_b2 = paired_bootstrap(rows_b2, runs[seed]["rows"], n, ci)
        verdicts[seed] = claim1(s["f1"], b0["f1"], b2["f1"], vs_b0["lo"], vs_b2["lo"],
                                cfg.decision_rules) | {"vs_b0": vs_b0, "vs_b2": vs_b2}  # fmt: skip
    print("F-TOON s0".ljust(14) + "".join(f"{ft[col]!s:>11}" for col in cols))

    metrics = ("f1", "exact", "parse_failure_rate", "mean_output_tokens")
    spread = {m: seed_spread([runs[s]["summary"][m] for s in sorted(runs)]) for m in metrics}
    spread["train_minutes"] = seed_spread([runs[s]["train_log"]["train_s"] / 60
                                           for s in sorted(runs)])  # fmt: skip
    f1 = spread["f1"]
    print(f"\nF-JSON over 3 seeds: F1 mean {f1['mean']}, range {f1['min']}-{f1['max']} "
          f"({f1['range_points']} points); exact mean {spread['exact']['mean']}; output tokens "
          f"mean {spread['mean_output_tokens']['mean']}; training "
          f"{spread['train_minutes']['mean']:.0f} min per run")  # fmt: skip
    inside = f1["min"] <= ft["f1"] <= f1["max"]
    print(
        f"F-TOON s0 F1 {ft['f1']} is {'inside' if inside else 'outside'} the F-JSON seed "
        f"range; mean gap {100 * (f1['mean'] - ft['f1']):+.2f} points (JSON minus TOON)"
    )
    for seed, v in verdicts.items():
        print(f"Claim 1 (validation preview), seed {seed}: {v['verdict']}; vs B0 "
              f"{v['gain_vs_b0_points']:+.1f} points [{v['vs_b0']['lo']:+.3f}, "
              f"{v['vs_b0']['hi']:+.3f}], vs B2 {v['gain_vs_b2_points']:+.1f} points "
              f"[{v['vs_b2']['lo']:+.3f}, {v['vs_b2']['hi']:+.3f}]")  # fmt: skip

    summary = {"seeds": {s: runs[s]["summary"] for s in sorted(runs)},
               "train_logs": {s: runs[s]["train_log"] for s in SEEDS},
               "spread": spread, "f_toon_s0_f1": ft["f1"], "f_toon_inside_json_range": inside,
               "claim1_validation": verdicts,
               "script_minutes": round((time.perf_counter() - t0) / 60, 1)}  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("Validation only: reported numbers and verdicts come from the test run (C17).")

    ok = all(runs[s]["summary"]["receipts"] == len(val_recs) for s in SEEDS)
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c13_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c13")
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c13", "zip", stage))
        for seed, path in adapters.items():
            print("ADAPTER:", shutil.make_archive(f"/kaggle/working/adapter_f_json_s{seed}",
                                                  "zip", path))  # fmt: skip
    print("C13 SMOKE PASSED" if ok else "C13 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
