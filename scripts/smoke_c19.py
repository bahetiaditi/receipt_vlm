"""C19 (Kaggle, T4 x2): the test run. All conditions, once, on the untouched test splits.

CORD test (100 receipts) and SROIE test (347). Conditions, each the exact system that
validation chose (rvlm.eval.testrun checks prompt hash, resolution, codec and adapter
weights against the validation run it repeats, before any GPU work):

  B0-JSON, B0-TOON, B2 (OCR text), B1 (4B)            zero-shot baselines
  F-JSON seeds 0, 1, 2 and F-TOON seed 0               claims 1 and 2, at R2
  F-JSON seed 1 at R1, R3, R4, R5 (R2 = seed 1)        claim 3, the resolution sweep
  F-JSON seed 1 constrained at R4                       constrained decoding (C16)
  A4 (fp16 LoRA) and A1 (trained at R4), if attached   ablations, reported, no claim
  B0-SROIE and F-SROIE on SROIE test                   the second dataset

Kaggle inputs: the adapters dataset holding the original zips of f_json_s0, f_json_s1,
f_json_s2, f_toon_s0 and f_sroie_json_s1 (required; found by weight hash); optionally the
C18 part b notebook output (a4_fp16, a1_r4); urbikn/sroie-datasetv2. SMOKE =
"smoke_c19.py", NEED_VLLM = True, NEED_OCR = True (B2 needs PaddleOCR on CORD test, about
25 minutes on CPU while the GPUs work), T4 x2, commit mode, about 1.5 hours.
Download results_c19.zip (results/c19 and the cached OCR of CORD test).

No verdicts here: claims are decided in C21 from these files by the rules in config.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}
PORTS = {"lora": 8001, "base4b": 8002}


def main() -> int:
    from PIL import Image

    from rvlm.config import load_config
    from rvlm.data import cord, sroie
    from rvlm.data import splits as cord_splits
    from rvlm.deploy.merge import find_adapter
    from rvlm.eval import testrun
    from rvlm.formats.json_schema import response_format
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend
    from rvlm.infer.cache import PredictionCache
    from rvlm.infer.prompts import load_prompt
    from rvlm.infer.report import save_run
    from rvlm.infer.runner import run_condition
    from rvlm.ocr.layout import ocr_text, read_pages
    from rvlm.train.experiment import gpu_count

    cfg = load_config()
    inf, oc = cfg.inference, cfg.ocr
    res = cfg.resolve(cfg.paths.results_dir)
    out_dir = res / "c19"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = cfg.resolve("..")
    t0 = time.perf_counter()

    # ---- 1. Frozen? (no GPU yet) ---------------------------------------------------------
    conds = testrun.conditions(cfg)
    problems = testrun.check_frozen(cfg, res, conds)
    if problems:
        print("Not frozen: the test run would not repeat validation exactly:")
        for p in problems:
            print("  ", p)
        print("C19 SMOKE FAILED")
        return 1
    found = {}
    for tag, (_, required) in testrun.ADAPTERS.items():
        try:
            roots = [Path("/kaggle/input"), work / "adapters"]
            sha = testrun.adapter_sha(res, tag)
            found[tag] = find_adapter(roots, tag, sha, work / "adapter_in")
            print(f"adapter {tag}: {found[tag]}")
        except FileNotFoundError as exc:
            if required:
                print(f"Required adapter missing: {exc}")
                print("C19 SMOKE FAILED")
                return 1
            print(f"adapter {tag}: not attached, its condition is skipped")
    conds = [c for c in conds if not c.adapter or c.adapter in found]
    (out_dir / "frozen.json").write_text(
        json.dumps(testrun.freeze_record(cfg, res, conds, found), indent=1) + "\n"
    )

    # ---- 2. Test data, checked against the frozen splits ---------------------------------
    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("test",))  # fmt: skip
    cord_test = list(cord.iter_split("test", paths["test"]))
    frozen_cord = cord_splits.read(cfg.resolve(c.splits_file))["splits"]["test"]
    now = {r.receipt_id: cord_splits.fingerprint(r.image_bytes, r.raw_gt) for r in cord_test}
    s = cfg.data.sroie
    sroie_roots = sroie.find_roots(Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")),
                                   s.input_glob)  # fmt: skip
    sroie_all, _ = sroie.load(sroie_roots, s.val_fraction, s.split_seed)
    frozen_sroie = json.loads(cfg.resolve(s.splits_file).read_text())["splits"]
    sroie_now = sroie.splits_file(sroie_all, s.source, s.val_fraction, s.split_seed)["splits"]
    if now != frozen_cord or sroie_now != frozen_sroie:
        print(f"Test data differs from the frozen splits (CORD same: {now == frozen_cord}, "
              f"SROIE same: {sroie_now == frozen_sroie}).")  # fmt: skip
        print("C19 SMOKE FAILED")
        return 1
    sroie_test = sroie_all["test"]
    data = {"cord": cord_test, "sroie": sroie_test}
    golds = {k: {r.receipt_id: r.label for r in v} for k, v in data.items()}
    print(f"test data: CORD {len(cord_test)}, SROIE {len(sroie_test)} (both match frozen splits)")

    # ---- 3. OCR of CORD test on the CPU, in the background -------------------------------
    ocr_file = cfg.resolve(oc.cache_dir) / "cord_test.jsonl"
    have = read_pages(ocr_file) if ocr_file.exists() else {}
    need = [r for r in cord_test if r.receipt_id not in have or have[r.receipt_id].error]
    ocr_proc = None
    if need:
        img_dir = cfg.resolve(cfg.paths.data_dir) / "ocr_in" / "test"
        img_dir.mkdir(parents=True, exist_ok=True)
        for r in need:
            fmt = Image.open(io.BytesIO(r.image_bytes)).format
            (img_dir / f"{r.receipt_id}{EXT.get(fmt, '.png')}").write_bytes(r.image_bytes)
        cmd = [str(Path(oc.env) / "bin" / "python"), str(cfg.resolve("scripts/ocr_paddle.py")),
               str(img_dir), str(ocr_file), "--det", oc.det_model, "--rec", oc.rec_model,
               "--device", oc.device, "--cpu-threads", str(oc.cpu_threads)] + (
            ["--enable-mkldnn"] if oc.enable_mkldnn else [])  # fmt: skip
        ocr_log = (out_dir / "ocr.log").open("w")
        ocr_proc = subprocess.Popen(cmd, stdout=ocr_log, stderr=subprocess.STDOUT)
        print(f"OCR: {len(need)} CORD test receipts started in the background")

    # ---- 4. Servers ------------------------------------------------------------------------
    two = gpu_count() >= 2
    lora = {tag: str(p) for tag, p in found.items()}
    procs = {}

    def start(which):
        model = cfg.model.reference_id if which == "base4b" else cfg.model.base_id
        procs[which] = vllm_server.start(
            inf.vllm_env, model, PORTS[which], inf.dtype, inf.max_model_len,
            inf.gpu_memory_utilization, gpu="0" if which == "base4b" or not two else "1",
            log_path=out_dir / f"vllm_server_{which}.log",
            lora=lora if which == "lora" else None, max_lora_rank=cfg.training.lora_r)  # fmt: skip

    def ready(which) -> bool:
        b = OpenAIServerBackend(f"http://127.0.0.1:{PORTS[which]}", "x")
        ok = b.wait_until_ready(timeout_s=1500) and procs[which].poll() is None
        print(f"vLLM {which}: {'ready' if ok else 'FAILED'} at {time.perf_counter() - t0:.0f} s")
        for line in vllm_server.log_facts(out_dir / f"vllm_server_{which}.log"):
            print(f"   log: {line}")
        return ok

    cache = PredictionCache(cfg.resolve(inf.cache_file))
    results, errors = {}, {}

    def run(cond, texts=None):
        codec = testrun.codec_for(cfg, cond)
        prompt, h = load_prompt(cond.prompt)
        spec = cfg.vision.spec(cond.max_pixels)
        extra = {"response_format": response_format()} if cond.constrained else None
        backend = OpenAIServerBackend(f"http://127.0.0.1:{PORTS[cond.server]}", cond.model,
                                      concurrency=inf.concurrency, extra_body=extra)  # fmt: skip
        sha = testrun.adapter_sha(res, cond.adapter) if cond.adapter else "zeroshot"
        version = f"{cond.model}@{sha}" + ("+cd" if cond.constrained else "")
        print(f"== {cond.name} ({cond.dataset} test, {cond.model}, {cond.prompt} {h}, "
              f"max_pixels {cond.max_pixels}{', constrained' if cond.constrained else ''}"
              f"{', OCR text' if cond.ocr else ''})", flush=True)  # fmt: skip
        try:
            rep = run_condition(data[cond.dataset], backend, codec, prompt, spec, cache, version,
                                inf.max_new_tokens, inf.chunk, cfg.eval.item_match_min_name_sim,
                                texts=texts)  # fmt: skip
            meta = {"format": cond.fmt, "codec": codec.name, "dataset": cond.dataset,
                    "split": "test", "prompt": cond.prompt, "prompt_hash": h,
                    "max_pixels": cond.max_pixels, "model": cond.model,
                    "adapter_sha": sha if cond.adapter else None,
                    "constrained": cond.constrained, "input": "ocr_text" if cond.ocr else "image",
                    "validation_run": cond.val_run,
                    "backend": f"vllm {inf.vllm_version}"}  # fmt: skip
            results[cond.name] = save_run(rep, golds[cond.dataset], out_dir, cond.name, meta)
        except Exception as exc:  # keep going: one failed condition must not lose the rest
            errors[cond.name] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    try:
        start("base4b")
        if two:
            start("lora")
        if ready("base4b"):
            for cond in (x for x in conds if x.server == "base4b"):
                run(cond)
        vllm_server.stop(procs.pop("base4b"))
        if not two:
            start("lora")
        if not ready("lora"):
            print("C19 SMOKE FAILED (LoRA server)")
            return 1
        for cond in (x for x in conds if x.server == "lora" and not x.ocr):
            run(cond)
        # B2 last: it needs the OCR text.
        if ocr_proc is not None:
            print(f"waiting for OCR (pid {ocr_proc.pid})", flush=True)
            if ocr_proc.wait() != 0:
                print("OCR script failed; see results/c19/ocr.log")
        pages = read_pages(ocr_file) if ocr_file.exists() else {}
        missing = [r.receipt_id for r in cord_test
                   if r.receipt_id not in pages or pages[r.receipt_id].error]  # fmt: skip
        if missing:
            errors["b2"] = f"OCR missing or failed for {len(missing)} receipts, e.g. {missing[:3]}"
        else:
            texts = {rid: ocr_text(p, oc.min_score) for rid, p in pages.items()}
            for cond in (x for x in conds if x.ocr):
                run(cond, texts=texts)
    finally:
        for p in procs.values():
            vllm_server.stop(p)
        if ocr_proc is not None and ocr_proc.poll() is None:
            ocr_proc.kill()

    # ---- 5. Table ----------------------------------------------------------------------------
    rows = []
    for cond in conds:
        x = results.get(cond.name)
        v = json.loads((res / f"{cond.val_run}.json").read_text())
        rows.append({"name": cond.name, "dataset": cond.dataset, "val_f1": v.get("f1"),
                     **({k: x[k] for k in ("f1", "exact", "parse_failure_rate",
                                           "mean_output_tokens", "wall_s")} if x else {}),
                     "error": errors.get(cond.name)})  # fmt: skip
    print(f"\n==== C19 test run ({time.perf_counter() - t0:.0f} s) ====")
    print(
        f"  {'condition':18s} {'data':6s} {'val F1':>7s} {'test F1':>8s} {'exact':>6s} "
        f"{'parse':>6s} {'out tok':>8s} {'wall s':>7s}"
    )
    for r in rows:
        if r.get("f1") is None:
            print(f"  {r['name']:18s} {r['dataset']:6s} {r['val_f1']!s:>7s}  FAILED: {r['error']}")
            continue
        print(f"  {r['name']:18s} {r['dataset']:6s} {r['val_f1']!s:>7s} {r['f1']!s:>8s} "
              f"{r['exact']!s:>6s} {r['parse_failure_rate']!s:>6s} "
              f"{r['mean_output_tokens']!s:>8s} {r['wall_s']!s:>7s}")  # fmt: skip
    summary = {"rows": rows, "errors": errors, "adapters_found": sorted(found),
               "seconds": round(time.perf_counter() - t0)}  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    required = {x.name for x in conds if not x.adapter or testrun.ADAPTERS[x.adapter][1]}
    ok = required <= set(results)
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        import shutil

        stage = work / "results_c19_stage"
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c19",
                        ignore=shutil.ignore_patterns("*.log"))  # fmt: skip
        (stage / "results" / "ocr").mkdir(parents=True)
        for f in (ocr_file, ocr_file.with_suffix(".meta.json")):
            if f.exists():
                shutil.copy(f, stage / "results" / "ocr" / f.name)
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c19", "zip", stage))
    print(
        "C19 SMOKE PASSED"
        if ok
        else f"C19 SMOKE FAILED (missing: {sorted(required - set(results))})"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
