"""C18 ablations: what each training choice is worth, read by a rule fixed beforehand.

All ablations train F-JSON with seed 1, the deployed seed, and change one thing:

    A5  fewer training receipts: 100, 200, 400 (nested subsets; 800 = seed 1 itself)
    A4  plain LoRA on the fp16 base instead of QLoRA on the 4-bit base
    A1  train at the serving resolution R4 instead of training at R2 and serving at R4

Each is compared, receipt by receipt, with the same-seed baseline evaluated at the same
resolution: C13 seed 1 at R2 for A4 and A5, the C15 seed-1 model at R4 for A1. The reading
rule is ``rvlm.eval.claims.ablation_verdict``: a difference counts only if the paired
interval excludes zero and the gap exceeds the three-seed range (C11 + C13). A5 also
reports the smallest training set within ``decision_rules.claim3_max_loss`` (2 points, the
same tolerance that picked the serving resolution) of the 800-receipt model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rvlm.config import Config
from rvlm.eval.claims import ablation_verdict, data_needed, seed_spread
from rvlm.eval.stats import paired_bootstrap
from rvlm.infer.report import load_rows
from rvlm.train.experiment import Plan

SEED = 1
SEED_RUNS = (("c11", "f_json_s0"), ("c13", "f_json_s1"), ("c13", "f_json_s2"))
BASELINE_R2 = ("c13", "f_json_s1")
BASELINE_R4 = ("c15", "f_json_r4")  # the seed-1 model served at R4 (C15)
A5_SIZES = (100, 200, 400)
PARTS = {"a": ("A5",), "b": ("A4", "A1")}


@dataclass
class Ablation:
    name: str
    plan: Plan
    baseline: tuple[str, str]


def ablations(cfg: Config, part: str) -> list[Ablation]:
    out = []
    for name in PARTS[part]:
        if name == "A5":
            out += [Ablation("A5", Plan("json", SEED, f"a5_n{n}", n_train=n,
                                        extra={"ablation": "A5"}), BASELINE_R2)
                    for n in A5_SIZES]  # fmt: skip
        elif name == "A4":
            out.append(Ablation("A4", Plan("json", SEED, "a4_fp16", quantized=False,
                                           extra={"ablation": "A4"}), BASELINE_R2))  # fmt: skip
        elif name == "A1":
            r4 = cfg.vision.serving_max_pixels
            out.append(Ablation("A1", Plan("json", SEED, "a1_r4", max_pixels=r4,
                                           extra={"ablation": "A1"}), BASELINE_R4))  # fmt: skip
    return out


def _summary(res_dir: Path, run: tuple[str, str]) -> dict:
    return json.loads((res_dir / run[0] / f"{run[1]}.json").read_text())


def seed_range_points(res_dir: Path) -> float:
    return seed_spread([_summary(res_dir, r)["f1"] for r in SEED_RUNS])["range_points"]


def compare(cfg: Config, res_dir: Path, out_dir: Path, ab: Ablation) -> dict:
    """Paired comparison of one finished ablation with its baseline."""
    base_rows = load_rows(res_dir / ab.baseline[0] / f"preds_{ab.baseline[1]}.jsonl")
    rows = load_rows(out_dir / f"preds_{ab.plan.tag}.jsonl")
    s = json.loads((out_dir / f"{ab.plan.tag}.json").read_text())
    base = _summary(res_dir, ab.baseline)
    boot = paired_bootstrap(base_rows, rows, cfg.eval.bootstrap_resamples, cfg.eval.ci_level)
    v = ablation_verdict(s["f1"], base["f1"], boot["lo"], boot["hi"], seed_range_points(res_dir))
    return v | {"ablation": ab.name, "tag": ab.plan.tag, "f1": s["f1"],
                "baseline": "/".join(ab.baseline), "baseline_f1": base["f1"],
                "exact": s["exact"], "baseline_exact": base["exact"],
                "parse_failure_rate": s["parse_failure_rate"], "bootstrap": boot}  # fmt: skip


def a5_curve(cfg: Config, res_dir: Path, comparisons: list[dict]) -> dict:
    full = _summary(res_dir, BASELINE_R2)["f1"]
    curve = {int(c["tag"].split("_n")[1]): c["f1"] for c in comparisons if c["ablation"] == "A5"}
    curve[800] = full
    seeds = seed_spread([_summary(res_dir, r)["f1"] for r in SEED_RUNS])
    tol = cfg.decision_rules.claim3_max_loss
    return {"curve": dict(sorted(curve.items())), "full_800_seed1": full,
            "full_800_three_seed_mean": seeds["mean"], "max_loss_points": tol,
            "smallest_within_tolerance": data_needed(curve, full, tol)}  # fmt: skip


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


def run_part(cfg: Config, part: str, train_records, val_records, res_dir: Path,
             adapter_root: Path, log=print, runner=None) -> dict:  # fmt: skip
    """Train and evaluate every ablation of one part, compare each with its baseline and
    write results/c18/summary_<part>.json.

    If a run runs out of GPU memory at micro-batch 2 (possible only for A4: the fp16 base
    is 2.7 GB larger than the 4-bit one), it is retried once at micro-batch 1 with twice
    the accumulation. The effective batch of 16 and every other setting stay the same,
    so only memory and speed change; the retry is recorded."""
    import gc

    from rvlm.train import experiment

    runner = runner or experiment.run
    out_dir = res_dir / "c18"
    comparisons, logs, retried = [], {}, []
    for ab in ablations(cfg, part):
        result = None
        try:
            result = runner(cfg, ab.plan, train_records, val_records, out_dir, adapter_root,
                            log=log)  # fmt: skip
        except Exception as exc:
            if not _is_oom(exc) or cfg.training.micro_batch_size == 1:
                raise
            log(f"{ab.plan.tag}: out of GPU memory at micro-batch "
                f"{cfg.training.micro_batch_size}; retrying at micro-batch 1")  # fmt: skip
        if result is None:
            # Retry outside the except block: the exception's traceback holds the frames
            # that hold the first model, and its GPU memory is freed only once it is gone.
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except ImportError:
                pass
            one = cfg.model_copy(update={"training": cfg.training.model_copy(
                update={"micro_batch_size": 1})})  # fmt: skip
            result = runner(one, ab.plan, train_records, val_records, out_dir, adapter_root,
                            log=log)  # fmt: skip
            retried.append(ab.plan.tag)
        logs[ab.plan.tag] = result["train_log"]
        comparisons.append(compare(cfg, res_dir, out_dir, ab))

    base_log = json.loads((res_dir / "c13" / "train_log_f_json_s1.json").read_text())
    summary = {"part": part, "ablations": list(PARTS[part]), "seed": SEED,
               "seed_range_points": seed_range_points(res_dir), "comparisons": comparisons,
               "train_logs": logs, "retried_at_micro_batch_1": retried,
               "baseline_train": {"train_s": base_log["train_s"],
                                  "peak_gib": base_log["peak_gib"]}}  # fmt: skip
    if "A5" in PARTS[part]:
        summary["a5"] = a5_curve(cfg, res_dir, comparisons)
    (out_dir / f"summary_{part}.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def report(summary: dict, log=print) -> None:
    log(
        f"\n==== C18 part {summary['part']}: {', '.join(summary['ablations'])} "
        f"(seed {summary['seed']}; seed range {summary['seed_range_points']} points) ===="
    )
    base = summary["baseline_train"]
    for c in summary["comparisons"]:
        tl = summary["train_logs"][c["tag"]]
        b = c["bootstrap"]
        log(f"  {c['ablation']} {c['tag']:9s} F1 {c['f1']} vs {c['baseline']} {c['baseline_f1']}"
            f"  diff {c['diff_points']:+.2f} pts [{b['lo']:+.4f}, {b['hi']:+.4f}]  "
            f"exact {c['exact']} vs {c['baseline_exact']}  parse {c['parse_failure_rate']}"
            f"  -> {c['verdict'].upper()}")  # fmt: skip
        log(f"      train {tl['train_s'] / 60:.1f} min (baseline {base['train_s'] / 60:.1f}), "
            f"peak {tl['peak_gib']} GiB (baseline {base['peak_gib']}), "
            f"{tl['n_train']} receipts, {tl['train_base']} base, max_pixels {tl['max_pixels']}, "
            f"eval loss {tl['eval_loss_by_epoch'][-1:]}")  # fmt: skip
    if summary["retried_at_micro_batch_1"]:
        log(f"  retried at micro-batch 1 after OOM: {summary['retried_at_micro_batch_1']}")
    if "a5" in summary:
        a = summary["a5"]
        log(f"  A5 learning curve (F1 by training receipts): {a['curve']}")
        log(
            f"  smallest training set within {a['max_loss_points']} points of 800: "
            f"{a['smallest_within_tolerance']}"
        )
