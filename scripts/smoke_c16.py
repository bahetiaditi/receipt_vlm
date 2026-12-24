"""C16 (Kaggle, T4 x2): F-JSON-CD, schema-constrained decoding, against free decoding.

The published merged model is served by vLLM (xgrammar structured outputs). Each
condition scores the 100 validation receipts:

    F-JSON     free greedy decoding
    F-JSON-CD  greedy decoding constrained to the receipt JSON Schema
               (rvlm.formats.json_schema: known keys only, string values, no empty
               strings, properties in canonical order)

at the serving level chosen in C15 (R4) and at the training level (R2). Reports F1,
exact match, parse failures, how many free outputs violate the schema, output tokens and
seconds per receipt, the paired bootstrap CD - free, and the decision by the rule fixed
before running: serve with CD if, at R4, its F1 is no more than 0.5 points below free
decoding (run-to-run noise, C15) and its time per receipt is at most 1.2 x free.
Also checks that every validation gold label conforms to the schema (else CD would make
some correct answers impossible).

SMOKE = "smoke_c16.py", NEED_VLLM = True, NEED_OCR = False, Accelerator T4 x2 (or T4).
About 25 minutes; interactive Run All is fine. Download results_c16.zip.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter

CD_MAX_LOSS_POINTS = 0.5
CD_MAX_SLOWDOWN = 1.2


def main() -> int:
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.eval.stats import paired_bootstrap
    from rvlm.formats.codecs import JsonCodec, strip_fences
    from rvlm.formats.json_schema import conforms, receipt_json_schema, response_format
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend
    from rvlm.infer.cache import PredictionCache
    from rvlm.infer.prompts import load_prompt
    from rvlm.infer.report import load_rows, save_run
    from rvlm.infer.runner import run_condition
    from rvlm.train.experiment import gpu_count

    cfg = load_config()
    inf, v, c = cfg.inference, cfg.vision, cfg.data.cord
    paths = cord.download(
        c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache", splits=("validation",)
    )
    val = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in val}
    out_dir = cfg.resolve(cfg.paths.results_dir) / "c16"
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = receipt_json_schema()
    (out_dir / "receipt.schema.json").write_text(json.dumps(schema, indent=1) + "\n")

    bad_gold = {rid: errs for rid, lab in golds.items() if (errs := conforms(lab, schema))}
    print(
        f"Gold labels conforming to the schema: {len(golds) - len(bad_gold)}/{len(golds)}"
        + (f"; first violations {list(bad_gold.items())[:3]}" if bad_gold else "")
    )

    model = cfg.deploy.hf_repo
    gpu = "1" if gpu_count() >= 2 else "0"
    log_path = out_dir / "vllm_server.log"
    t0 = time.perf_counter()
    proc = vllm_server.start(
        inf.vllm_env,
        model,
        inf.port,
        inf.dtype,
        inf.max_model_len,
        inf.gpu_memory_utilization,
        gpu=gpu,
        log_path=log_path,
    )
    results: dict[str, dict] = {}
    try:
        probe = OpenAIServerBackend(f"http://127.0.0.1:{inf.port}", model)
        if not probe.wait_until_ready(timeout_s=1500) or proc.poll() is not None:
            print("vLLM did not start:", vllm_server.log_facts(log_path))
            return 1
        print(f"vLLM {model} on GPU {gpu} ready after {time.perf_counter() - t0:.0f} s")
        prompt, ph = load_prompt(cfg.training.prompt_json)
        cache = PredictionCache(cfg.resolve(inf.cache_file))
        levels = (("R4", v.serving_max_pixels), ("R2", v.max_pixels))
        for level, px in levels:
            for mode in ("free", "cd"):
                extra = {"response_format": response_format(schema)} if mode == "cd" else None
                backend = OpenAIServerBackend(
                    f"http://127.0.0.1:{inf.port}",
                    model,
                    concurrency=inf.concurrency,
                    extra_body=extra,
                )
                rep = run_condition(
                    val,
                    backend,
                    JsonCodec(),
                    prompt,
                    v.spec(max_pixels=px),
                    cache,
                    f"{model}@{cfg.training.prompt_json}+{mode}",
                    inf.max_new_tokens,
                    inf.chunk,
                    cfg.eval.item_match_min_name_sim,
                    log=lambda *a: None,
                )
                name = f"f_json_{mode}_{level.lower()}"
                meta = {
                    "system": "F-JSON-CD" if mode == "cd" else "F-JSON",
                    "level": level,
                    "max_pixels": px,
                    "model": model,
                    "prompt": cfg.training.prompt_json,
                    "prompt_hash": ph,
                    "decoding": mode,
                    "split": "validation",
                    "backend": f"vllm {inf.vllm_version} (xgrammar)",
                }
                s = save_run(rep, golds, out_dir, name, meta)
                violations = Counter()
                for p in rep.predictions:
                    if p.decoded is None:
                        violations["unparseable"] += 1
                        continue
                    try:  # the raw output: numbers stay numbers, so they count as violations
                        raw = json.loads(strip_fences(p.text))
                    except ValueError:
                        raw = None
                    if raw is None or conforms(raw, schema):
                        violations["schema"] += 1
                s |= {
                    "s_per_receipt": round(rep.wall_s / len(val), 3),
                    "schema_violations": dict(violations),
                }
                results[name] = s
                print(
                    f"{level} {mode:>4}: F1 {s['f1']}, exact {s['exact']}, parse failures "
                    f"{s['parse_failure_rate']}, outputs violating the schema "
                    f"{dict(violations) or 0}, {s['mean_output_tokens']} output tokens, "
                    f"{s['s_per_receipt']} s/receipt"
                )
    finally:
        vllm_server.stop(proc)

    n, ci = cfg.eval.bootstrap_resamples, cfg.eval.ci_level
    comps = {}
    for level in ("r4", "r2"):
        free = load_rows(out_dir / f"preds_f_json_free_{level}.jsonl")
        cd = load_rows(out_dir / f"preds_f_json_cd_{level}.jsonl")
        comps[level] = paired_bootstrap(free, cd, n, ci)
        b = comps[level]
        print(
            f"CD - free at {level.upper()}: {b['diff']:+.4f} F1, 95% paired bootstrap "
            f"[{b['lo']:+.4f}, {b['hi']:+.4f}]"
        )
    f4, c4 = results["f_json_free_r4"], results["f_json_cd_r4"]
    loss = round(100 * (f4["f1"] - c4["f1"]), 2)
    slow = round(c4["s_per_receipt"] / f4["s_per_receipt"], 2)
    adopt = loss <= CD_MAX_LOSS_POINTS and slow <= CD_MAX_SLOWDOWN and not bad_gold
    print(
        f"Decision (rule fixed before running): CD costs {loss:+.2f} F1 points and runs at "
        f"{slow}x the time per receipt at R4 -> {'SERVE WITH CD' if adopt else 'serve free'}"
        + ("; some gold labels violate the schema" if bad_gold else "")
    )
    summary = {
        "results": results,
        "cd_minus_free": comps,
        "gold_violations": bad_gold,
        "decision": {
            "serve_with_cd": adopt,
            "loss_points_r4": loss,
            "slowdown_r4": slow,
            "max_loss": CD_MAX_LOSS_POINTS,
            "max_slowdown": CD_MAX_SLOWDOWN,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    ok = len(results) == 4 and all(s["receipts"] == len(val) for s in results.values())
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c16_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c16")
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c16", "zip", stage))
    print("C16 SMOKE PASSED" if ok else "C16 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
