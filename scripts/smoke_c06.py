"""C6 smoke (Kaggle, 2x T4): vLLM server + cache + decode + score, end to end.

Run through notebooks/kaggle_driver.ipynb with SMOKE = "smoke_c06.py" and the vLLM
setup cell enabled. Steps:
1. Start the vLLM server (own virtualenv) on GPU 0 and wait until it serves.
2. Zero-shot Qwen3-VL-2B, JSON prompt v1, on N validation receipts at the provisional
   pixel cap: decode, score, throughput.
3. Run the same thing again: it must be served entirely from the cache.
4. transformers fp16 on GPU 1 for a few of the same receipts: prompt-token parity with
   vLLM and a speed comparison. If vLLM could not start, this is the fallback path.
Validation-split numbers here are for engineering checks only, not results.
Paste back everything it prints, including the JSON between the RESULT markers.
"""

from __future__ import annotations

import json
import sys
import time

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.env import collect_env
from rvlm.formats.codecs import JsonCodec
from rvlm.infer import vllm_server
from rvlm.infer.backends import HFBackend, OpenAIServerBackend
from rvlm.infer.cache import PredictionCache
from rvlm.infer.prompts import load_prompt
from rvlm.infer.runner import run_condition

N_RECEIPTS = 24
N_PARITY = 4


def summarize(name, rep):
    m = rep.metrics
    out_tok = sum(p.output_tokens or 0 for p in rep.predictions if not p.cached)
    gen_wall = rep.wall_s if rep.generated else None
    row = {
        "receipts": len(rep.predictions), "generated": rep.generated, "cached": rep.cached,
        "wall_s": rep.wall_s, "f1": m["micro"]["f1"], "ted": m["ted_accuracy"],
        "exact": m["exact_match_rate"], "parse_failure_rate": m["parse_failure_rate"],
        "mean_output_tokens": m["mean_output_tokens"],
        "receipts_per_s": round(rep.generated / gen_wall, 3) if gen_wall else None,
        "output_tokens_per_s": round(out_tok / gen_wall, 1) if gen_wall else None,
    }  # fmt: skip
    print(f"{name}: " + json.dumps(row))
    return row


def main() -> int:
    cfg = load_config()
    inf, c = cfg.inference, cfg.data.cord
    env = collect_env()
    print(f"python {env['python']} | gpu {env['gpu']}")
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("validation",))  # fmt: skip
    records = list(cord.iter_split("validation", paths["validation"]))[:N_RECEIPTS]
    prompt, prompt_hash = load_prompt("zeroshot_json_v1")
    spec = cfg.vision.spec()
    codec = JsonCodec()
    cache = PredictionCache(cfg.resolve(inf.cache_file))
    out: dict = {"commit": "C6", "env": env, "prompt": prompt_hash, "max_pixels": spec.max_pixels}
    model_version = f"{cfg.model.base_id}@zeroshot"

    # 1-3. vLLM
    log_path = cfg.resolve(cfg.paths.results_dir) / "c06" / "vllm_server.log"
    vllm_ok = False
    proc = None
    try:
        t0 = time.perf_counter()
        proc = vllm_server.start(inf.vllm_env, cfg.model.base_id, inf.port, inf.dtype,
                                 inf.max_model_len, inf.gpu_memory_utilization, gpu=0,
                                 log_path=log_path)  # fmt: skip
        backend = OpenAIServerBackend(f"http://127.0.0.1:{inf.port}", cfg.model.base_id,
                                      concurrency=inf.concurrency)  # fmt: skip
        if backend.wait_until_ready(timeout_s=1200) and proc.poll() is None:
            out["vllm_start_s"] = round(time.perf_counter() - t0, 1)
            print(f"vLLM {inf.vllm_version} ready in {out['vllm_start_s']} s")
            first = run_condition(records, backend, codec, prompt, spec, cache, model_version,
                                  inf.max_new_tokens, inf.chunk,
                                  cfg.eval.item_match_min_name_sim)  # fmt: skip
            out["vllm_run"] = summarize("vllm first run", first)
            again = run_condition(records, backend, codec, prompt, spec, cache, model_version,
                                  inf.max_new_tokens, inf.chunk,
                                  cfg.eval.item_match_min_name_sim)  # fmt: skip
            out["vllm_rerun"] = summarize("vllm rerun", again)
            vllm_ok = first.generated == len(records) and again.generated == 0
            p = first.predictions[0]
            print(f"\nexample {p.receipt_id}: F1 {p.score.counts.f1:.3f}, error {p.error}\n"
                  f"--- output ---\n{(p.text or '')[:1500]}\n--------------")  # fmt: skip
            out["vllm_prompt_tokens"] = [p.prompt_tokens for p in first.predictions[:N_PARITY]]
        else:
            print(f"vLLM did not become ready; last log lines from {log_path}:")
            print("".join(open(log_path).readlines()[-40:]))
    except FileNotFoundError as exc:
        print(
            f"vLLM not installed ({exc}). Check the setup cell's output: its last line "
            "should start with SETUP OK."
        )
    except Exception as exc:  # report and fall back rather than lose the session
        print(f"vLLM path failed: {type(exc).__name__}: {exc}")
    finally:
        if proc is not None:
            vllm_server.stop(proc)
    out["vllm_ok"] = vllm_ok

    # 4. transformers fp16 on GPU 1 (GPU 0 if only one is visible)
    import torch

    gpu = 1 if torch.cuda.device_count() > 1 else 0
    hf = HFBackend(cfg.model.base_id, batch_size=N_PARITY, device=gpu)
    hf_rep = run_condition(
        records[:N_PARITY], hf, codec, prompt, spec, cache, model_version,
        inf.max_new_tokens, inf.chunk, cfg.eval.item_match_min_name_sim,
    )  # fmt: skip
    out["hf_run"] = summarize("transformers fp16", hf_rep)
    out["hf_prompt_tokens"] = [p.prompt_tokens for p in hf_rep.predictions]
    parity = vllm_ok and out["hf_prompt_tokens"] == out.get("vllm_prompt_tokens")
    out["prompt_token_parity"] = parity
    print(
        f"prompt tokens vLLM {out.get('vllm_prompt_tokens')} vs transformers "
        f"{out['hf_prompt_tokens']} -> parity {parity}"
    )
    out["cache_rows"] = len(cache)

    print("RESULT_JSON_BEGIN\n" + json.dumps(out, indent=1) + "\nRESULT_JSON_END")
    ok = vllm_ok and parity and hf_rep.generated == N_PARITY
    if ok:
        print("C6 SMOKE PASSED")
    elif not vllm_ok and hf_rep.generated == N_PARITY:
        print("C6 SMOKE FAILED ON vLLM: transformers fallback works; see the vLLM messages above")
    else:
        print("C6 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
