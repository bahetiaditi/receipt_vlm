"""C7.1: re-score C7's saved outputs with the C7.1 decoder, then run TOON prompt v2.

Decoder change (applied to every condition alike, decided after reading C7's failures
and reported as such): a list or group written as "" or null counts as absent, and a
stray top-level scalar key (e.g. "menutype_cnt" outside "total") is kept in an "extra"
group and scored as a false positive instead of failing the whole receipt.

Part 1 needs no GPU: it re-decodes results/c07/preds_*.jsonl against the validation
labels. Check: every receipt that parsed in C7 must score exactly as before, because the
change only affects outputs that used to fail. Part 2 (Kaggle, vLLM) generates
b0_toon_v2, the second of at most three TOON prompts. Then the prompt rule is applied
again under the new decoder (validation micro F1, ties to fewer output tokens).

Kaggle: driver notebook with SMOKE = "smoke_c07_1.py", NEED_VLLM = True. Download
/kaggle/working/results_c07_1.zip from the Output panel afterwards.
Local, part 1 only: python scripts/smoke_c07_1.py --rescore-only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import astuple

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.formats.codecs import codec_from_config
from rvlm.infer.report import load_rows, rescore, save_run

OLD = [("b0_json_v1", "json"), ("b0_json_v2", "json"), ("b0_toon_v1", "toon")]
COLS = ["f1", "precision", "recall", "ted", "exact", "parse_failure_rate", "recovered_rate",
        "mean_output_tokens", "placeholder_zeros_per_receipt"]  # fmt: skip


def table(rows: dict[str, dict]) -> None:
    print("condition".ljust(22) + "".join(col[:10].rjust(11) for col in COLS))
    for name, s in rows.items():
        print(name.ljust(22) + "".join(f"{s[col]!s:>11}" for col in COLS))


def pick(summaries: dict[str, dict], names: list[str]) -> str:
    """Higher F1, then fewer output tokens; a full tie keeps the first (incumbent) name."""
    return max(names, key=lambda n: (summaries[n]["f1"], -summaries[n]["mean_output_tokens"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore-only", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    inf, c = cfg.inference, cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("validation",))  # fmt: skip
    records = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in records}
    res = cfg.resolve(cfg.paths.results_dir)
    out_dir = res / "c07_1"
    ok = True

    # ---- part 1: re-score C7 with the C7.1 decoder ----------------------------------
    old_s, new_s = {}, {}
    for name, fmt in OLD:
        old_s[name] = json.loads((res / "c07" / f"{name}.json").read_text())
        rows = load_rows(res / "c07" / f"preds_{name}.jsonl")
        codec = codec_from_config(fmt, cfg.formats)
        rep = rescore(rows, golds, codec, cfg.eval.item_match_min_name_sim)
        meta = {k: old_s[name][k] for k in ("format", "codec", "prompt", "prompt_hash", "split",
                                            "max_pixels", "model", "backend")}  # fmt: skip
        meta |= {"decoder": "C7.1", "rescored_from": f"c07/preds_{name}.jsonl"}
        new_s[name] = save_run(rep, golds, out_dir, f"{name}_rescored", meta)
        pairs = list(zip(rows, rep.predictions, strict=True))
        changed = [
            (r["id"], r["f1"], round(p.score.counts.f1, 4)) for r, p in pairs
            if r["parsed"] and (r["tp"], r["fp"], r["fn"]) != astuple(p.score.counts)
        ]  # fmt: skip
        newly = sum(p.score.parsed and not r["parsed"] for r, p in pairs)
        extra = sum(1 for p in rep.predictions if p.decoded and "extra" in p.decoded)
        print(
            f"{name}: {newly} receipts now parse, {extra} with stray top-level keys; "
            f"previously parsed receipts whose score changed: {len(changed)}"
        )
        if changed:
            ok = False
            print("  UNEXPECTED:", changed[:5])
    print("\nC7 decoder:")
    table(old_s)
    print("\nC7.1 decoder (same outputs):")
    table({f"{n}_rescored": s for n, s in new_s.items()})

    summaries = {f"{n}_rescored": s for n, s in new_s.items()}
    json_c7 = "b0_json_v2"  # C7's DECISION line
    json_new = pick(new_s, [json_c7, "b0_json_v1"])
    decision = {"b0_json_prompt": old_s[json_new]["prompt"],
                "b0_json_prompt_c7": old_s[json_c7]["prompt"],
                "json_decision_flipped": json_new != json_c7}  # fmt: skip

    # ---- part 2: TOON prompt v2 on vLLM ----------------------------------------------
    if not args.rescore_only:
        from rvlm.infer import vllm_server
        from rvlm.infer.backends import OpenAIServerBackend
        from rvlm.infer.cache import PredictionCache
        from rvlm.infer.prompts import load_prompt
        from rvlm.infer.runner import run_condition

        spec = cfg.vision.spec()
        t0 = time.perf_counter()
        proc = vllm_server.start(inf.vllm_env, cfg.model.base_id, inf.port, inf.dtype,
                                 inf.max_model_len, inf.gpu_memory_utilization, gpu=0,
                                 log_path=out_dir / "vllm_server.log")  # fmt: skip
        try:
            backend = OpenAIServerBackend(f"http://127.0.0.1:{inf.port}", cfg.model.base_id,
                                          concurrency=inf.concurrency)  # fmt: skip
            if not backend.wait_until_ready(timeout_s=1200) or proc.poll() is not None:
                print("vLLM did not start; last log lines:")
                print("".join(open(out_dir / "vllm_server.log").readlines()[-40:]))
                return 1
            print(f"\nvLLM ready in {time.perf_counter() - t0:.0f} s")
            prompt, h = load_prompt("zeroshot_toon_v2")
            codec = codec_from_config("toon", cfg.formats)
            print(f"== b0_toon_v2 (prompt zeroshot_toon_v2 {h}, codec {codec.name})")
            rep = run_condition(records, backend, codec, prompt, spec,
                                PredictionCache(cfg.resolve(inf.cache_file)),
                                f"{cfg.model.base_id}@zeroshot", inf.max_new_tokens, inf.chunk,
                                cfg.eval.item_match_min_name_sim)  # fmt: skip
            meta = {"format": "toon", "codec": codec.name, "prompt": "zeroshot_toon_v2",
                    "prompt_hash": h, "split": "validation", "max_pixels": spec.max_pixels,
                    "model": cfg.model.base_id, "backend": f"vllm {inf.vllm_version}",
                    "decoder": "C7.1"}  # fmt: skip
            summaries["b0_toon_v2"] = save_run(rep, golds, out_dir, "b0_toon_v2", meta)
        finally:
            vllm_server.stop(proc)
        print()
        table({n: summaries[n] for n in ("b0_toon_v1_rescored", "b0_toon_v2")})
        rows = load_rows(out_dir / "preds_b0_toon_v2.jsonl")
        errs: dict[str, int] = {}
        for r in rows:
            if not r["parsed"]:
                errs[(r["error"] or "")[:60]] = errs.get((r["error"] or "")[:60], 0) + 1
        print("TOON v2 parse failures by cause:", json.dumps(dict(sorted(
            errs.items(), key=lambda kv: -kv[1])[:6])))  # fmt: skip
        print(
            "TOON v2 outputs at the token limit:",
            sum((r["output_tokens"] or 0) >= inf.max_new_tokens for r in rows),
        )
        toon_best = pick({"v1": new_s["b0_toon_v1"], "v2": summaries["b0_toon_v2"]}, ["v1", "v2"])
        decision["b0_toon_prompt"] = f"zeroshot_toon_{toon_best}"
        ok = ok and summaries["b0_toon_v2"]["receipts"] == len(records)

    decision["chosen_on"] = "validation micro F1 under the C7.1 decoder (ties: fewer tokens)"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(
        {"conditions": summaries, "c7_decoder": old_s and {n: {c: s[c] for c in COLS}
         for n, s in old_s.items()}, "decision": decision}, indent=1) + "\n")  # fmt: skip
    print(f"\nDECISION: {json.dumps(decision)}")
    if decision["json_decision_flipped"]:
        print("NOTE: the JSON prompt choice changed under the C7.1 decoder; report both.")
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        archive = shutil.make_archive("/kaggle/working/results_c07_1", "zip",
                                      cfg.resolve("."), "results/c07_1")  # fmt: skip
        print(f"ARCHIVE: {archive} (download from the Output panel)")
    print("C7.1 SMOKE PASSED" if ok else "C7.1 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
