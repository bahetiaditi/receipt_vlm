"""C18 part a (Kaggle, T4 x2): A5, learning curve.

F-JSON seed 1 trained on 100, 200 and 400 of the 800 training receipts (nested subsets of
one fixed shuffle), same recipe (3 epochs, effective batch 16, lr 2e-4), evaluated on
the 100 validation receipts at R2 and compared with seed 1 on all 800 (C13). Reports the
curve and the smallest training set within 2 F1 points of the full model.

About 1.7 hours (commit mode): "Save Version -> Save & Run All (Commit)",
SMOKE = "smoke_c18a.py", NEED_VLLM = True, NEED_OCR = False, Accelerator T4 x2.
Download results_c18a.zip from the Output. Adapters are not kept (ablations only).

Reading rule, fixed before running (rvlm.eval.claims.ablation_verdict): an ablation
differs from its same-seed baseline only if the paired 95% interval excludes zero and
the gap exceeds the three-seed F-JSON range (1.64 points); otherwise "no measurable
difference". Validation numbers only; the deployed model (seed 1, C14) does not change.
"""

from __future__ import annotations

import os
import shutil
import sys
import time

PART = "a"


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # training on GPU 0, vLLM on GPU 1
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.train import ablations, experiment

    cfg = load_config()
    c = cfg.data.cord
    t0 = time.perf_counter()
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("train", "validation"))  # fmt: skip
    train_recs = list(cord.iter_split("train", paths["train"]))
    val_recs = list(cord.iter_split("validation", paths["validation"]))
    res_dir = cfg.resolve(cfg.paths.results_dir)
    print(f"{len(train_recs)} train / {len(val_recs)} validation receipts; "
          f"{experiment.gpu_count()} GPUs; part {PART}: {ablations.PARTS[PART]}")  # fmt: skip

    summary = ablations.run_part(cfg, PART, train_recs, val_recs, res_dir,
                                 cfg.resolve("../adapters"))  # fmt: skip
    ablations.report(summary)
    print(f"script {(time.perf_counter() - t0) / 60:.0f} min. Validation only.")

    ok = all(c["f1"] is not None for c in summary["comparisons"]) and len(val_recs) == 100
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c18_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(res_dir / "c18", stage / "results" / "c18")
        print("ARCHIVE:", shutil.make_archive(f"/kaggle/working/results_c18{PART}", "zip", stage))
    print(f"C18{PART.upper()} SMOKE PASSED" if ok else f"C18{PART.upper()} SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
