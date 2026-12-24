"""C18 part b (Kaggle, T4 x2): A4 and A1, both F-JSON seed 1 on all 800 training receipts:

    A4  plain LoRA on the fp16 base instead of QLoRA on the 4-bit NF4 base. Compared at
        R2 with C13 seed 1; also reports peak GPU memory and training time, which is what
        4-bit is supposed to buy. If micro-batch 2 runs out of memory it retries once at
        micro-batch 1 x 16 accumulation (same effective batch).
    A1  trained and evaluated at R4 (441,344 px, the serving resolution) instead of
        training at R2 and serving at R4. Compared with the seed-1 model at R4 from C15.

About 2.7 hours (commit mode): "Save Version -> Save & Run All (Commit)",
SMOKE = "smoke_c18b.py", NEED_VLLM = True, NEED_OCR = False, Accelerator T4 x2.
Download results_c18b.zip from the Output. Adapters are not kept (ablations only).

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

PART = "b"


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
