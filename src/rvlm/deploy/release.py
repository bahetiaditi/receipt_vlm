"""Pieces of a release that every merge-and-publish run shares (C18.1 onward).

serve_and_score  serve a merged model folder with vLLM (no LoRA) and score it
identical_outputs  how many receipts give byte-identical text in two saved runs
serving_check    does the merged model keep the serving resolution's promise
hf_token, publish  push merged model, adapter and card to the Hub
"""

from __future__ import annotations

import os
import time
from pathlib import Path


def hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # not on Kaggle, or the secret is not attached
        return None


def serve_and_score(cfg, model_path: str, runs: dict, records, prompt: str, gpu: str,
                    log_path: Path, model_version: str, log=print,
                    codec=None) -> dict | None:  # fmt: skip
    """One vLLM server for a model folder or Hub id (no LoRA); one scored run per entry of
    ``runs`` (name -> VisionSpec). Returns name -> RunReport, or None if the server never
    came up. ``codec`` defaults to CORD JSON."""
    from rvlm.formats.codecs import JsonCodec
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend
    from rvlm.infer.cache import PredictionCache
    from rvlm.infer.runner import run_condition

    inf = cfg.inference
    t0 = time.perf_counter()
    proc = vllm_server.start(inf.vllm_env, model_path, inf.port, inf.dtype, inf.max_model_len,
                             inf.gpu_memory_utilization, gpu=gpu, log_path=log_path)  # fmt: skip
    try:
        backend = OpenAIServerBackend(f"http://127.0.0.1:{inf.port}", model_path,
                                      concurrency=inf.concurrency)  # fmt: skip
        ready = backend.wait_until_ready(timeout_s=1200) and proc.poll() is None
        log(f"vLLM serving {model_path} on GPU {gpu}: "
            f"{'ready' if ready else 'FAILED'} after {time.perf_counter() - t0:.0f} s")  # fmt: skip
        for line in vllm_server.log_facts(log_path):
            log(f"   log: {line}")
        if not ready:
            return None
        cache = PredictionCache(cfg.resolve(inf.cache_file))
        codec = codec or JsonCodec()
        return {name: run_condition(records, backend, codec, prompt, spec, cache,
                                    model_version, inf.max_new_tokens, inf.chunk,
                                    cfg.eval.item_match_min_name_sim)
                for name, spec in runs.items()}  # fmt: skip
    finally:
        vllm_server.stop(proc)


def identical_outputs(rows_a: list[dict], rows_b: list[dict]) -> int:
    by_id = {r["id"]: r["text"] for r in rows_a}
    return sum(r["text"] == by_id.get(r["id"]) for r in rows_b)


def serving_check(f1_train_res: float, f1_serving: float, max_loss_points: float) -> dict:
    """The serving resolution (R4) was chosen in C15 on the QLoRA model as the fewest
    visual tokens within ``max_loss_points`` of full resolution. A new release keeps R4
    only if it also loses at most that much from its training resolution to R4."""
    loss = round(100 * (f1_train_res - f1_serving), 2)
    return {"loss_points": loss, "max_loss_points": max_loss_points,
            "keeps_serving_level": loss <= max_loss_points}  # fmt: skip


def publish(token: str, repo: str, private: bool, merged_dir: Path, adapter_dir: Path,
            card: str, message: str, log=print) -> str:  # fmt: skip
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    t0 = time.perf_counter()
    api.create_repo(repo, private=private, exist_ok=True)
    (merged_dir / "README.md").write_text(card)
    api.upload_folder(repo_id=repo, folder_path=str(merged_dir), commit_message=message)
    api.upload_folder(repo_id=repo, folder_path=str(adapter_dir), path_in_repo="adapter",
                      commit_message=f"{message}: adapter")  # fmt: skip
    sha = api.model_info(repo).sha
    log(f"Pushed in {time.perf_counter() - t0:.0f} s")
    return f"https://huggingface.co/{repo} (commit {sha[:8]})"
