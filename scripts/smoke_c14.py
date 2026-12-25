"""C14 (Kaggle, T4 x2): merge the deployed adapter into the fp16 base, check it, publish it.

Historical: this published the QLoRA seed-1 release (Hub commit 4a820b8e). Since C18.1
config `deploy` names the fp16-LoRA model; scripts/smoke_c18_1.py is the current release
script, so this one no longer runs against the current config.

1. Find the adapter named in config `deploy` (F-JSON seed 1, the median seed) under
   /kaggle/input (upload adapter_f_json_s1.zip as a private Kaggle dataset and attach it)
   and verify its SHA-256 against the C13 training log, so no other seed can slip in.
2. Merge LoRA into the fp16 Qwen3-VL-2B base and save model + processor (about 4.3 GB).
3. Post-merge check: serve the merged folder with vLLM (no LoRA) on the 100 validation
   receipts and compare with the adapter served on the same base in C13. Pass if F1 is
   within deploy.merge_tolerance_points (0.5) of the adapter's.
4. Only if the check passes: push the merged model, the adapter (in adapter/) and a model
   card to the Hugging Face Hub repo deploy.hf_repo, using the HF_TOKEN Kaggle secret.

Kaggle: Add-ons -> Secrets -> HF_TOKEN (write token) attached to the notebook; Add Input
-> your adapter dataset. SMOKE = "smoke_c14.py", NEED_VLLM = True, NEED_OCR = False,
Accelerator T4 x2. Interactive Run All is fine (about 20-25 minutes).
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


def hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # not on Kaggle, or the secret is not attached
        return None


def serve_and_score(cfg, model_path: str, records, prompt: str, gpu: str, out_dir: Path):
    from rvlm.formats.codecs import JsonCodec
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend
    from rvlm.infer.cache import PredictionCache
    from rvlm.infer.runner import run_condition

    inf = cfg.inference
    log_path = out_dir / "vllm_server_merged.log"
    t0 = time.perf_counter()
    proc = vllm_server.start(
        inf.vllm_env,
        model_path,
        inf.port,
        inf.dtype,
        inf.max_model_len,
        inf.gpu_memory_utilization,
        gpu=gpu,
        log_path=log_path,
    )
    try:
        backend = OpenAIServerBackend(
            f"http://127.0.0.1:{inf.port}", model_path, concurrency=inf.concurrency
        )
        ready = backend.wait_until_ready(timeout_s=1200) and proc.poll() is None
        print(
            f"vLLM serving the merged model on GPU {gpu}: "
            f"{'ready' if ready else 'FAILED'} after {time.perf_counter() - t0:.0f} s"
        )
        for line in vllm_server.log_facts(log_path):
            print("   log:", line)
        if not ready:
            return None
        return run_condition(
            records,
            backend,
            JsonCodec(),
            prompt,
            cfg.vision.spec(),
            PredictionCache(cfg.resolve(inf.cache_file)),
            f"merged:{cfg.deploy.adapter_tag}@{cfg.deploy.adapter_sha}",
            inf.max_new_tokens,
            inf.chunk,
            cfg.eval.item_match_min_name_sim,
        )
    finally:
        vllm_server.stop(proc)


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # merge on GPU 0, vLLM on GPU 1
    import torch

    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.deploy.merge import find_adapter, load_fp16_base, merge
    from rvlm.deploy.model_card import model_card
    from rvlm.infer.prompts import load_prompt
    from rvlm.infer.report import load_rows, save_run
    from rvlm.train.experiment import gpu_count

    cfg = load_config()
    d = cfg.deploy
    res = cfg.resolve(cfg.paths.results_dir)
    out_dir = res / "c14"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = cfg.resolve("..")
    adapter_dir = find_adapter(
        [Path("/kaggle/input"), work / "adapters"],
        d.adapter_tag,
        d.adapter_sha,
        work / "adapter_in",
    )
    print(f"Adapter {d.adapter_tag} found at {adapter_dir} (sha {d.adapter_sha} verified)")

    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    base, processor = load_fp16_base(cfg.model.base_id, device)
    merged_dir = work / "merged" / cfg.deploy.hf_repo.split("/")[-1]
    info = merge(base, processor, adapter_dir, merged_dir)
    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(
        f"Merged {info['lora_layers_merged']} LoRA layers on {device} in "
        f"{time.perf_counter() - t0:.0f} s: {info['size_gb']} GB, files {info['files']}"
    )

    c = cfg.data.cord
    paths = cord.download(
        c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache", splits=("validation",)
    )
    val = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in val}
    prompt, h = load_prompt(cfg.training.prompt_json)
    gpu = "1" if gpu_count() >= 2 else "0"
    rep = serve_and_score(cfg, str(merged_dir), val, prompt, gpu, out_dir)
    if rep is None:
        print("C14 SMOKE FAILED")
        return 1
    meta = {
        "format": "json",
        "prompt": cfg.training.prompt_json,
        "prompt_hash": h,
        "split": "validation",
        "model": f"merged {cfg.model.base_id} + {d.adapter_tag}",
        "adapter_sha": d.adapter_sha,
        "backend": f"vllm {cfg.inference.vllm_version}",
    }
    merged_s = save_run(rep, golds, out_dir, f"merged_{d.adapter_tag}", meta)
    adapter_s = json.loads((res / "c13" / f"{d.adapter_tag}.json").read_text())
    a_rows = {r["id"]: r for r in load_rows(res / "c13" / f"preds_{d.adapter_tag}.jsonl")}
    m_rows = load_rows(out_dir / f"preds_merged_{d.adapter_tag}.jsonl")
    same_text = sum(r["text"] == a_rows[r["id"]]["text"] for r in m_rows)
    diff = round(100 * (merged_s["f1"] - adapter_s["f1"]), 2)
    check_ok = abs(diff) <= d.merge_tolerance_points
    print(
        f"Post-merge check: merged F1 {merged_s['f1']} vs adapter {adapter_s['f1']} "
        f"({diff:+.2f} points, tolerance {d.merge_tolerance_points}); identical outputs on "
        f"{same_text}/{len(m_rows)} receipts -> {'PASS' if check_ok else 'FAIL'}"
    )

    def load(p):
        return json.loads((res / p).read_text())

    spread = load("c13/summary.json")["spread"]["f1"]
    baselines = {
        "Qwen3-VL-2B zero-shot": load("c07_1/b0_json_v2_rescored.json"),
        "OCR (PaddleOCR) + Qwen3-VL-2B": load("c08/b2_json_v1.json"),
        "Qwen3-VL-4B zero-shot": load("c09/b1_json_v2.json"),
        "This model (merged)": merged_s,
    }
    card = model_card(
        repo=d.hf_repo,
        base_id=cfg.model.base_id,
        adapter_tag=d.adapter_tag,
        adapter_sha=d.adapter_sha,
        prompt=prompt,
        val=merged_s,
        seeds=spread | {"deployed": int(d.adapter_tag.rsplit("s", 1)[-1])},
        baselines=baselines,
        merge_check={"merged_f1": merged_s["f1"], "adapter_f1": adapter_s["f1"]},
        github=GITHUB,
    )
    (out_dir / "model_card.md").write_text(card)

    pushed = "not attempted (post-merge check failed)"
    if check_ok:
        token = hf_token()
        if not token:
            pushed = "skipped: no HF_TOKEN secret attached"
        else:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
            t1 = time.perf_counter()
            api.create_repo(d.hf_repo, private=d.private, exist_ok=True)
            (merged_dir / "README.md").write_text(card)
            api.upload_folder(
                repo_id=d.hf_repo,
                folder_path=str(merged_dir),
                commit_message=f"Merged {d.adapter_tag} (adapter {d.adapter_sha})",
            )
            api.upload_folder(
                repo_id=d.hf_repo,
                folder_path=str(adapter_dir),
                path_in_repo="adapter",
                commit_message=f"LoRA adapter {d.adapter_tag}",
            )
            sha = api.model_info(d.hf_repo).sha
            pushed = f"https://huggingface.co/{d.hf_repo} (commit {sha[:8]})"
            print(f"Pushed in {time.perf_counter() - t1:.0f} s")
    print(f"Hugging Face: {pushed}")

    summary = {
        "adapter_dir": str(adapter_dir),
        "merge": info,
        "merged": merged_s,
        "adapter_f1": adapter_s["f1"],
        "diff_points": diff,
        "identical_outputs": same_text,
        "check_passed": check_ok,
        "hub": pushed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = work / "results_c14_stage"
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c14")
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c14", "zip", stage))
    print("C14 SMOKE PASSED" if check_ok else "C14 SMOKE FAILED")
    return 0 if check_ok else 1


if __name__ == "__main__":
    sys.exit(main())
