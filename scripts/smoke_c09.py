"""C9 (Kaggle, T4): B1 = Qwen3-VL-4B-Instruct zero-shot on the 100 validation receipts.

B1 is the bigger-model reference (REFERENCE 7.1, Should): same frozen prompt as B0-JSON
(zeroshot_json_v2), same pixel cap, same C7.1 decoder; only the model changes. It is
served by vLLM in fp16 like the 2B model. The 4B weights are about 9 GB in fp16, which
leaves a T4 (15.6 GB) only a few GB for the KV cache, so the script first tries one GPU
and, if the server cannot start, splits the model over both T4s (tensor parallel 2).

Reports: memory and KV-cache lines from the vLLM log, throughput, the scores next to
B0-JSON (2B, image) and B2 (2B, OCR text), paired bootstrap B1 - B0, and whether the
4B model saw exactly as many prompt tokens as the 2B (same processor, same images).

Run via notebooks/kaggle_driver.ipynb with SMOKE = "smoke_c09.py", NEED_VLLM = True,
NEED_OCR = False, Accelerator "GPU T4 x2". Download /kaggle/working/results_c09.zip.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from collections import Counter

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.eval.stats import paired_bootstrap
from rvlm.formats.codecs import JsonCodec
from rvlm.infer import vllm_server
from rvlm.infer.backends import OpenAIServerBackend
from rvlm.infer.cache import PredictionCache
from rvlm.infer.prompts import load_prompt
from rvlm.infer.report import load_rows, save_run
from rvlm.infer.runner import run_condition

PROMPT = "zeroshot_json_v2"  # frozen B0-JSON prompt (C7.1)
ATTEMPTS = [(1, "0"), (2, "0,1")]  # (tensor parallel, CUDA_VISIBLE_DEVICES)
COLS = [
    "f1",
    "precision",
    "recall",
    "ted",
    "exact",
    "parse_failure_rate",
    "mean_output_tokens",
    "placeholder_zeros_per_receipt",
]


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 0
    return sum(line.startswith("GPU ") for line in out.splitlines())


def main() -> int:
    cfg = load_config()
    inf, c = cfg.inference, cfg.data.cord
    model = cfg.model.reference_id
    paths = cord.download(
        c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache", splits=("validation",)
    )
    records = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in records}
    res_dir = cfg.resolve(cfg.paths.results_dir)
    out_dir = res_dir / "c09"
    prompt, h = load_prompt(PROMPT)
    n_gpu = gpu_count()
    print(f"B1: {model}, prompt {PROMPT} {h}, {len(records)} validation receipts, {n_gpu} GPUs")

    rep, used = None, None
    for tp, gpus in ATTEMPTS:
        if tp > n_gpu:
            print(f"skip tensor parallel {tp}: only {n_gpu} GPU(s); set Accelerator to T4 x2")
            continue
        log = out_dir / f"vllm_server_tp{tp}.log"
        t0 = time.perf_counter()
        proc = vllm_server.start(
            inf.vllm_env,
            model,
            inf.port,
            inf.dtype,
            inf.max_model_len,
            inf.gpu_memory_utilization,
            gpu=gpus,
            log_path=log,
            tensor_parallel=tp,
        )
        try:
            backend = OpenAIServerBackend(
                f"http://127.0.0.1:{inf.port}", model, concurrency=inf.concurrency
            )
            ready = backend.wait_until_ready(timeout_s=1800) and proc.poll() is None
            print(
                f"\n== tensor parallel {tp} on GPU {gpus}: "
                f"{'ready' if ready else 'FAILED to start'} after "
                f"{time.perf_counter() - t0:.0f} s"
            )
            for line in vllm_server.log_facts(log):
                print("   log:", line)
            if not ready:
                continue
            rep = run_condition(
                records,
                backend,
                JsonCodec(),
                prompt,
                cfg.vision.spec(),
                PredictionCache(cfg.resolve(inf.cache_file)),
                f"{model}@zeroshot",
                inf.max_new_tokens,
                inf.chunk,
                cfg.eval.item_match_min_name_sim,
            )
            used = tp
            break
        finally:
            vllm_server.stop(proc)
    if rep is None:
        print(
            "B1 could not be served on this machine; it is a Should item, so record it as "
            "dropped with the log lines above."
        )
        print("C9 SMOKE FAILED")
        return 1

    spec = cfg.vision.spec()
    meta = {
        "format": "json",
        "codec": "json",
        "prompt": PROMPT,
        "prompt_hash": h,
        "split": "validation",
        "max_pixels": spec.max_pixels,
        "model": model,
        "backend": f"vllm {inf.vllm_version}",
        "decoder": "C7.1",
        "tensor_parallel": used,
    }
    b1 = save_run(rep, golds, out_dir, "b1_json_v2", meta)
    b0 = json.loads((res_dir / "c07_1" / "b0_json_v2_rescored.json").read_text())
    b2 = json.loads((res_dir / "c08" / "b2_json_v1.json").read_text())
    print("\n" + "condition".ljust(20) + "".join(col[:10].rjust(11) for col in COLS))
    for name, s in (("B0 2B image", b0), ("B2 2B OCR text", b2), ("B1 4B image", b1)):
        print(name.ljust(20) + "".join(f"{s[col]!s:>11}" for col in COLS))
    print("F1 by group:", json.dumps({"B0": b0["by_group"], "B1": b1["by_group"]}))
    out_tok = b1["mean_output_tokens"] * rep.generated if rep.generated else 0
    if rep.generated:
        print(
            f"B1 throughput: {rep.generated / rep.wall_s:.3f} receipts/s, "
            f"{out_tok / rep.wall_s:.1f} output tok/s (tensor parallel {used}); "
            f"B0 2B on one T4: 0.29 receipts/s, 110 tok/s (C7)"
        )

    rows_b0 = load_rows(res_dir / "c07_1" / "preds_b0_json_v2_rescored.jsonl")
    rows_b1 = load_rows(out_dir / "preds_b1_json_v2.jsonl")
    same = sum(
        a["prompt_tokens"] == b["prompt_tokens"]
        for a, b in zip(
            sorted(rows_b0, key=lambda r: r["id"]),
            sorted(rows_b1, key=lambda r: r["id"]),
            strict=True,
        )
        if a["prompt_tokens"] and b["prompt_tokens"]
    )
    print(f"Prompt tokens identical to the 2B run on {same}/{len(rows_b1)} receipts")
    boot = paired_bootstrap(rows_b0, rows_b1, cfg.eval.bootstrap_resamples, cfg.eval.ci_level)
    wins = Counter(
        (b["f1"] > a["f1"]) - (b["f1"] < a["f1"])
        for a, b in zip(
            sorted(rows_b0, key=lambda r: r["id"]),
            sorted(rows_b1, key=lambda r: r["id"]),
            strict=True,
        )
    )
    print(
        f"B1 - B0 micro F1: {boot['diff']:+.4f}, 95% paired bootstrap "
        f"[{boot['lo']:+.4f}, {boot['hi']:+.4f}], B1 better in {boot['p_b_better']:.0%} of "
        f"resamples; per receipt B1 better {wins[1]}, worse {wins[-1]}, tied {wins[0]}"
    )
    summary = {
        "b1": b1,
        "b1_minus_b0": boot,
        "tensor_parallel": used,
        "per_receipt": {"b1_better": wins[1], "b1_worse": wins[-1], "tied": wins[0]},
        "prompt_tokens_identical_to_2b": same,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("Validation only: the reported B1 comes from the test run.")

    ok = b1["receipts"] == len(records)
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c09_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c09")
        archive = shutil.make_archive("/kaggle/working/results_c09", "zip", stage)
        print(f"ARCHIVE: {archive} (download from the Output panel)")
    print("C9 SMOKE PASSED" if ok else "C9 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
