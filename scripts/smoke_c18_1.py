"""C18.1 (Kaggle, T4 x2): switch the release to the fp16-LoRA model (A4), check, publish.

Outcome (2026-12-25): the merge check passed and the serving check failed (R2 0.9177 ->
R4 0.881, a 3.67-point loss), so nothing was published and the QLoRA release stays
(config `deploy` was reverted in C18.1b). The script ran with deploy = a4_fp16 /
d84b9bc120ce28c6 / c18 / lora_fp16; set those to rerun it.

Decision (Aditi, 2026-12-25): A4, seed 1 trained as plain LoRA on the fp16 base, beat the
QLoRA seed-1 release on validation by 2.23 points [+0.9, +3.8], beyond the seed range, so
it becomes the deployed model. The QLoRA claims keep their three seeds.

1. Find the A4 adapter under /kaggle/input by the SHA-256 prefix in config `deploy`
   (attach the C18 part b notebook version's output, which holds adapters/a4_fp16/, or
   a zip of that folder in the adapters dataset).
2. Merge LoRA into the fp16 base (the base it was trained on) and save it.
3. Serve the merged folder with vLLM (no LoRA) on the 100 validation receipts at R2 and
   at R4, the serving resolution. Checks fixed before running:
   - merge check: R2 F1 within deploy.merge_tolerance_points (0.5) of the adapter's own
     run in C18 (0.9177);
   - serving check: R4 loses at most decision_rules.claim3_max_loss (2 points) from R2,
     so R4 stays the serving level for this model too.
   Also reported: R4 against the previous release's served configuration (C16 free R4).
4. Only if both checks pass: push merged model, adapter and a new card to the same Hub
   repo. The QLoRA release stays in the repo history.

SMOKE = "smoke_c18_1.py", NEED_VLLM = True, NEED_OCR = False, T4 x2, HF_TOKEN secret
attached. Interactive Run All is fine (about 25 minutes).
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

GITHUB = "https://github.com/bahetiaditi/receipt_vlm"


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # merge on GPU 0, vLLM on GPU 1
    import torch

    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.deploy.merge import find_adapter, load_fp16_base, merge
    from rvlm.deploy.model_card import model_card
    from rvlm.deploy.release import (
        hf_token,
        identical_outputs,
        publish,
        serve_and_score,
        serving_check,  # fmt: skip
    )
    from rvlm.eval.stats import paired_bootstrap
    from rvlm.infer.prompts import load_prompt
    from rvlm.infer.report import load_rows, save_run
    from rvlm.train.experiment import gpu_count

    cfg = load_config()
    d = cfg.deploy
    res = cfg.resolve(cfg.paths.results_dir)
    out_dir = res / "c18_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = cfg.resolve("..")
    adapter_dir = find_adapter([Path("/kaggle/input"), work / "adapters"], d.adapter_tag,
                               d.adapter_sha, work / "adapter_in")  # fmt: skip
    print(f"Adapter {d.adapter_tag} ({d.recipe}) found at {adapter_dir} "
          f"(sha {d.adapter_sha} verified)")  # fmt: skip

    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    base, processor = load_fp16_base(cfg.model.base_id, device)
    merged_dir = work / "merged" / d.hf_repo.split("/")[-1]
    shutil.rmtree(merged_dir, ignore_errors=True)
    info = merge(base, processor, adapter_dir, merged_dir)
    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Merged {info['lora_layers_merged']} LoRA layers on {device} in "
          f"{time.perf_counter() - t0:.0f} s: {info['size_gb']} GB")  # fmt: skip

    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("validation",))  # fmt: skip
    val = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in val}
    prompt, h = load_prompt(cfg.training.prompt_json)
    runs = {"r2": cfg.vision.spec(), "r4": cfg.vision.spec(cfg.vision.serving_max_pixels)}
    gpu = "1" if gpu_count() >= 2 else "0"
    reps = serve_and_score(cfg, str(merged_dir), runs, val, prompt, gpu,
                           out_dir / "vllm_server_merged.log",
                           f"merged:{d.adapter_tag}@{d.adapter_sha}")  # fmt: skip
    if reps is None:
        print("C18.1 SMOKE FAILED")
        return 1
    s = {}
    for name, rep in reps.items():
        meta = {"format": "json", "prompt": cfg.training.prompt_json, "prompt_hash": h,
                "split": "validation", "model": f"merged {cfg.model.base_id} + {d.adapter_tag}",
                "adapter_sha": d.adapter_sha, "recipe": d.recipe,
                "max_pixels": runs[name].max_pixels,
                "backend": f"vllm {cfg.inference.vllm_version}"}  # fmt: skip
        s[name] = save_run(rep, golds, out_dir, f"merged_{d.adapter_tag}_{name}", meta)

    adapter_s = json.loads((res / d.adapter_run / f"{d.adapter_tag}.json").read_text())
    a_rows = load_rows(res / d.adapter_run / f"preds_{d.adapter_tag}.jsonl")
    m_rows = {n: load_rows(out_dir / f"preds_merged_{d.adapter_tag}_{n}.jsonl") for n in runs}
    same = identical_outputs(a_rows, m_rows["r2"])
    diff = round(100 * (s["r2"]["f1"] - adapter_s["f1"]), 2)
    merge_ok = abs(diff) <= d.merge_tolerance_points
    serve = serving_check(s["r2"]["f1"], s["r4"]["f1"], cfg.decision_rules.claim3_max_loss)
    print(f"Merge check: merged R2 F1 {s['r2']['f1']} vs adapter {adapter_s['f1']} "
          f"({diff:+.2f} points, tolerance {d.merge_tolerance_points}); identical outputs on "
          f"{same}/{len(m_rows['r2'])} -> {'PASS' if merge_ok else 'FAIL'}")  # fmt: skip
    print(f"Serving check: R2 {s['r2']['f1']} -> R4 {s['r4']['f1']} "
          f"(loss {serve['loss_points']} points, max {serve['max_loss_points']}) -> "
          f"{'PASS' if serve['keeps_serving_level'] else 'FAIL'}")  # fmt: skip
    for name in runs:
        x = s[name]
        print(f"  {name}: F1 {x['f1']} exact {x['exact']} parse {x['parse_failure_rate']} "
              f"out {x['mean_output_tokens']} wall {x.get('wall_s')} s")  # fmt: skip

    # The previous release as it was served (C16: free decoding at R4) vs this one at R4.
    prev_rows = load_rows(res / "c16" / "preds_f_json_free_r4.jsonl")
    prev_s = json.loads((res / "c16" / "f_json_free_r4.json").read_text())
    boot = paired_bootstrap(prev_rows, m_rows["r4"], cfg.eval.bootstrap_resamples,
                            cfg.eval.ci_level)  # fmt: skip
    print(f"Served configuration (R4, free decoding): previous release {prev_s['f1']} -> "
          f"this release {s['r4']['f1']}, {boot['diff']:+.4f} [{boot['lo']:+.4f}, "
          f"{boot['hi']:+.4f}]")  # fmt: skip

    def load(p):
        return json.loads((res / p).read_text())

    c14 = load("c14/summary.json")
    prev_rev = c14["hub"].split("commit ")[-1].rstrip(")")
    baselines = {
        "Qwen3-VL-2B zero-shot": load("c07_1/b0_json_v2_rescored.json"),
        "OCR (PaddleOCR) + Qwen3-VL-2B": load("c08/b2_json_v1.json"),
        "Qwen3-VL-4B zero-shot": load("c09/b1_json_v2.json"),
        "Previous release (QLoRA, seed 1)": c14["merged"],
        "This model": s["r2"],
        "This model at the serving resolution (R4)": s["r4"],
    }
    card = model_card(repo=d.hf_repo, base_id=cfg.model.base_id, adapter_tag=d.adapter_tag,
                      adapter_sha=d.adapter_sha, prompt=prompt, val=s["r2"],
                      seeds=load("c13/summary.json")["spread"]["f1"] | {"deployed": 1},
                      baselines=baselines,
                      merge_check={"merged_f1": s["r2"]["f1"], "adapter_f1": adapter_s["f1"]},
                      github=GITHUB, recipe=d.recipe,
                      previous={"f1": c14["merged"]["f1"], "hub_revision": prev_rev})  # fmt: skip
    (out_dir / "model_card.md").write_text(card)

    ok = merge_ok and serve["keeps_serving_level"]
    pushed = "not attempted (a check failed)"
    if ok:
        token = hf_token()
        pushed = (publish(token, d.hf_repo, d.private, merged_dir, adapter_dir, card,
                          f"Release {d.adapter_tag} ({d.recipe}, adapter {d.adapter_sha})")
                  if token else "skipped: no HF_TOKEN secret attached")  # fmt: skip
    print(f"Hugging Face: {pushed}")

    summary = {"adapter_dir": str(adapter_dir), "recipe": d.recipe, "merge": info,
               "merged": s, "adapter_f1": adapter_s["f1"], "diff_points": diff,
               "identical_outputs_r2": same, "merge_check_passed": merge_ok,
               "serving_check": serve, "vs_previous_release_r4": boot | {
                   "previous_f1": prev_s["f1"]}, "previous_hub_revision": prev_rev,
               "hub": pushed}  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = work / "results_c18_1_stage"
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c18_1",
                        ignore=shutil.ignore_patterns("*.log"))  # fmt: skip
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c18_1", "zip", stage))
    print("C18.1 SMOKE PASSED" if ok else "C18.1 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
