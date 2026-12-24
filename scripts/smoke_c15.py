"""C15 (Kaggle, T4 x2): resolution sweep R1-R5 on validation; choose the serving level.

Inference only, no training. Every system is scored on the same 100 validation
receipts at each of the five max_pixels levels from C3 (about 2,048 / 1,218 / 724 / 431 /
256 visual tokens at the cap), images resized on the client exactly as the processor
would. The fine-tuned models were trained at R2, so R1 and R3-R5 also show how well a
model trained at one resolution reads another (A1 tests training at the low level).

Systems (REFERENCE 7.2):
- B0-JSON: base 2B, frozen zero-shot prompt (vLLM on GPU 0)
- F-JSON: the published merged model, Aditibaheti/receipt-vlm-qwen3vl-2b (vLLM on GPU 1)
- F-TOON: base 2B + the f_toon_s0 adapter, if adapter_f_toon_s0.zip is in an attached
  Kaggle dataset (found by hash); skipped otherwise

Reports, per system and level: F1, exact match, parse failures, mean visual tokens (from
the image sizes), mean prompt tokens and seconds per receipt. Then the claim 3 verdict
on F-JSON (validation preview) and the serving level by the rule fixed before running:
the level with the fewest visual tokens whose F-JSON F1 is within 2 points of R1.

SMOKE = "smoke_c15.py", NEED_VLLM = True, NEED_OCR = False, Accelerator T4 x2. About an
hour; commit mode recommended. Download results_c15.zip from the Output.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

F_TOON = ("f_toon_s0", "17cd73cecb793fcb")  # adapter tag and weights hash (C12 log)
COLS = ["f1", "exact", "parse_failure_rate", "visual_tokens", "prompt_tokens", "s_per_receipt"]


def start_server(cfg, model: str, gpu: str, port: int, log: Path, lora: dict | None):
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend

    inf = cfg.inference
    t0 = time.perf_counter()
    proc = vllm_server.start(
        inf.vllm_env,
        model,
        port,
        inf.dtype,
        inf.max_model_len,
        inf.gpu_memory_utilization,
        gpu=gpu,
        log_path=log,
        lora=lora,
        max_lora_rank=cfg.training.lora_r,
    )
    probe = OpenAIServerBackend(f"http://127.0.0.1:{port}", model)
    ready = probe.wait_until_ready(timeout_s=1500) and proc.poll() is None
    print(
        f"vLLM {model} on GPU {gpu} port {port}{' + LoRA' if lora else ''}: "
        f"{'ready' if ready else 'FAILED'} after {time.perf_counter() - t0:.0f} s"
    )
    for line in vllm_server.log_facts(log):
        print("   log:", line)
    return proc, ready


def main() -> int:
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.deploy.merge import find_adapter
    from rvlm.eval.claims import claim3, serving_level
    from rvlm.formats.codecs import codec_from_config
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend
    from rvlm.infer.cache import PredictionCache
    from rvlm.infer.prompts import load_prompt
    from rvlm.infer.report import save_run
    from rvlm.infer.runner import run_condition
    from rvlm.train.experiment import gpu_count
    from rvlm.vision.tokens import visual_tokens

    cfg = load_config()
    inf, v, c = cfg.inference, cfg.vision, cfg.data.cord
    paths = cord.download(
        c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache", splits=("validation",)
    )
    val = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in val}
    sizes = [r.image_size() for r in val]
    out_dir = cfg.resolve(cfg.paths.results_dir) / "c15"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = cfg.resolve("..")
    if gpu_count() < 2:
        print("C15 needs two GPUs (Accelerator: GPU T4 x2)")
        return 1

    toon_dir = None
    try:
        toon_dir = find_adapter(
            [Path("/kaggle/input"), work / "adapters"], *F_TOON, work / "adapter_in"
        )
        print(f"F-TOON adapter found at {toon_dir}")
    except FileNotFoundError as exc:
        print(f"F-TOON skipped: {str(exc)[:160]}")

    base_port, merged_port = inf.port, inf.port + 1
    lora = {F_TOON[0]: str(toon_dir)} if toon_dir else None
    servers = [
        start_server(
            cfg, cfg.model.base_id, "0", base_port, out_dir / "vllm_server_base.log", lora
        ),
        start_server(
            cfg, cfg.deploy.hf_repo, "1", merged_port, out_dir / "vllm_server_merged.log", None
        ),
    ]
    systems = [
        ("B0-JSON", cfg.model.base_id, base_port, "json", "zeroshot_json_v2"),
        ("F-JSON", cfg.deploy.hf_repo, merged_port, "json", cfg.training.prompt_json),
    ]
    if toon_dir:
        systems.append(("F-TOON", F_TOON[0], base_port, "toon", cfg.training.prompt_toon))
    table: dict[str, list[dict]] = {name: [] for name, *_ in systems}
    try:
        if not all(ready for _, ready in servers):
            print("C15 SMOKE FAILED")
            return 1
        cache = PredictionCache(cfg.resolve(inf.cache_file))
        for i, level in enumerate(v.sweep_levels, 1):
            spec = v.spec(max_pixels=level)
            vt = sum(visual_tokens(h, w, spec) for h, w in sizes) / len(sizes)
            for name, model, port, fmt, prompt_name in systems:
                prompt, ph = load_prompt(prompt_name)
                backend = OpenAIServerBackend(
                    f"http://127.0.0.1:{port}", model, concurrency=inf.concurrency
                )
                rep = run_condition(
                    val,
                    backend,
                    codec_from_config(fmt, cfg.formats),
                    prompt,
                    spec,
                    cache,
                    f"{model}@{prompt_name}",
                    inf.max_new_tokens,
                    inf.chunk,
                    cfg.eval.item_match_min_name_sim,
                    log=lambda *a: None,
                )
                tag = f"{name.lower().replace('-', '_')}_r{i}"
                meta = {
                    "system": name,
                    "level": f"R{i}",
                    "max_pixels": level,
                    "model": model,
                    "prompt": prompt_name,
                    "prompt_hash": ph,
                    "format": fmt,
                    "split": "validation",
                    "backend": f"vllm {inf.vllm_version}",
                }
                s = save_run(rep, golds, out_dir, tag, meta)
                pt = [p.prompt_tokens for p in rep.predictions if p.prompt_tokens]
                row = {
                    "name": f"R{i}",
                    "max_pixels": level,
                    "visual_tokens": round(vt, 1),
                    "prompt_tokens": round(sum(pt) / len(pt), 1) if pt else None,
                    "s_per_receipt": round(rep.wall_s / len(val), 3),
                    **{
                        k: s[k] for k in ("f1", "exact", "parse_failure_rate", "mean_output_tokens")
                    },
                }
                table[name].append(row)
                print(
                    f"R{i} ({level:,} px, {vt:.0f} visual tokens) {name}: F1 {s['f1']}, "
                    f"exact {s['exact']}, parse failures {s['parse_failure_rate']}, "
                    f"{row['s_per_receipt']} s/receipt"
                )
    finally:
        for proc, _ in servers:
            vllm_server.stop(proc)

    print()
    for name, rows in table.items():
        print(f"{name}:".ljust(10) + "".join(col[:12].rjust(14) for col in COLS))
        for row in rows:
            print(f"  {row['name']}".ljust(10) + "".join(f"{row[col]!s:>14}" for col in COLS))
    fj = table["F-JSON"]
    v3 = claim3(fj, cfg.decision_rules)
    pick = serving_level(fj, cfg.decision_rules.claim3_max_loss)
    print(
        f"\nClaim 3 (validation preview): {v3['verdict']}; F1 loss vs R1 at levels with "
        f"<= {cfg.decision_rules.claim3_token_fraction:.0%} of R1's visual tokens: "
        f"{v3['loss_points']}"
    )
    print(
        f"Serving level by the fixed rule: {pick['name']} (max_pixels {pick['max_pixels']:,}, "
        f"{pick['visual_tokens']} visual tokens, F-JSON F1 {pick['f1']}, "
        f"{pick['s_per_receipt']} s/receipt); training cap was R2"
    )
    summary = {
        "levels": v.sweep_levels,
        "table": table,
        "claim3_validation": v3,
        "serving_level": pick,
        "f_toon_included": bool(toon_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("Validation only: the chosen level is re-scored on test (C17 onward).")

    ok = all(len(rows) == len(v.sweep_levels) for rows in table.values())
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = work / "results_c15_stage"
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c15")
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c15", "zip", stage))
    print("C15 SMOKE PASSED" if ok else "C15 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
