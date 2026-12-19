"""C7 (Kaggle, T4): zero-shot baselines B0-JSON and B0-TOON on all 100 validation receipts.

Prompt rule fixed before running (REFERENCE 12, C7): at most 3 prompt versions per
format, each saved in configs/prompts/ and logged; no output post-processing beyond the
shared decoder. This run compares JSON v1 (C6's prompt), JSON v2 (explicitly forbids
placeholder fields, the failure seen in C6) and TOON v1 (same instructions as JSON v2,
TOON format). The JSON prompt with the higher validation F1 is frozen for B0-JSON
(ties: fewer output tokens).

Run via notebooks/kaggle_driver.ipynb with SMOKE = "smoke_c07.py" and NEED_VLLM = True.
At the end it zips results/c07 to /kaggle/working/results_c07.zip: download that file
from the notebook's Output panel and unzip it into the repo root before committing.
Paste back everything it prints.
"""

from __future__ import annotations

import json
import shutil
import sys
import time

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.formats.codecs import codec_from_config
from rvlm.infer import vllm_server
from rvlm.infer.backends import OpenAIServerBackend
from rvlm.infer.cache import PredictionCache
from rvlm.infer.prompts import load_prompt
from rvlm.infer.report import save_run
from rvlm.infer.runner import run_condition

CONDITIONS = [  # (name, format, prompt file)
    ("b0_json_v1", "json", "zeroshot_json_v1"),
    ("b0_json_v2", "json", "zeroshot_json_v2"),
    ("b0_toon_v1", "toon", "zeroshot_toon_v1"),
]
COLS = ["f1", "precision", "recall", "ted", "exact", "parse_failure_rate", "recovered_rate",
        "mean_output_tokens", "placeholder_zeros_per_receipt", "wall_s"]  # fmt: skip


def main() -> int:
    cfg = load_config()
    inf, c = cfg.inference, cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("validation",))  # fmt: skip
    records = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in records}
    spec = cfg.vision.spec()
    out_dir = cfg.resolve(cfg.paths.results_dir) / "c07"
    cache = PredictionCache(cfg.resolve(inf.cache_file))
    model_version = f"{cfg.model.base_id}@zeroshot"

    t0 = time.perf_counter()
    proc = vllm_server.start(inf.vllm_env, cfg.model.base_id, inf.port, inf.dtype,
                             inf.max_model_len, inf.gpu_memory_utilization, gpu=0,
                             log_path=out_dir / "vllm_server.log")  # fmt: skip
    summaries = {}
    try:
        backend = OpenAIServerBackend(f"http://127.0.0.1:{inf.port}", cfg.model.base_id,
                                      concurrency=inf.concurrency)  # fmt: skip
        if not backend.wait_until_ready(timeout_s=1200) or proc.poll() is not None:
            print("vLLM did not start; last log lines:")
            print("".join(open(out_dir / "vllm_server.log").readlines()[-40:]))
            return 1
        print(f"vLLM ready in {time.perf_counter() - t0:.0f} s; {len(records)} validation receipts")
        for name, fmt, prompt_name in CONDITIONS:
            prompt, h = load_prompt(prompt_name)
            codec = codec_from_config(fmt, cfg.formats)
            print(f"\n== {name} (prompt {prompt_name} {h}, codec {codec.name})")
            rep = run_condition(records, backend, codec, prompt, spec, cache, model_version,
                                inf.max_new_tokens, inf.chunk,
                                cfg.eval.item_match_min_name_sim)  # fmt: skip
            meta = {"format": fmt, "codec": codec.name, "prompt": prompt_name, "prompt_hash": h,
                    "split": "validation", "max_pixels": spec.max_pixels,
                    "model": cfg.model.base_id, "backend": f"vllm {inf.vllm_version}"}  # fmt: skip
            summaries[name] = save_run(rep, golds, out_dir, name, meta)
    finally:
        vllm_server.stop(proc)

    print("\n" + "condition".ljust(12) + "".join(col[:10].rjust(11) for col in COLS))
    for name, s in summaries.items():
        print(name.ljust(12) + "".join(f"{s[col]!s:>11}" for col in COLS))
    print("\nF1 by group:", json.dumps({n: s["by_group"] for n, s in summaries.items()}))

    jsons = [n for n, f, _ in CONDITIONS if f == "json"]
    best = max(jsons, key=lambda n: (summaries[n]["f1"], -summaries[n]["mean_output_tokens"]))
    decision = {"b0_json_prompt": summaries[best]["prompt"], "b0_toon_prompt": "zeroshot_toon_v1",
                "chosen_on": "validation micro F1 (ties: fewer output tokens)"}  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(
        {"conditions": summaries, "decision": decision}, indent=1) + "\n")  # fmt: skip
    print(f"\nDECISION: B0-JSON prompt = {decision['b0_json_prompt']}")
    print("Validation numbers decide prompts only; reported baselines come from the test run.")

    ok = all(s["receipts"] == len(records) for s in summaries.values())
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        archive = shutil.make_archive("/kaggle/working/results_c07", "zip",
                                      cfg.resolve("."), "results/c07")  # fmt: skip
        print(f"ARCHIVE: {archive} (download from the Output panel)")
    print("C7 SMOKE PASSED" if ok else "C7 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
