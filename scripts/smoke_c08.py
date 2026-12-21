"""C8 (Kaggle, T4): B2 = PaddleOCR text in reading order, then Qwen3-VL-2B without the image.

B2 gets the frozen B0-JSON prompt (zeroshot_json_v2) with only its opening changed to
present the OCR text (configs/prompts/ocr_json_v1.txt, test-checked). Same rules as C7:
at most 3 prompt versions, no post-processing beyond the shared C7.1 decoder, validation
used only for decisions; reported numbers come from the test run.

Steps: write the original validation images to disk; start vLLM (GPU) and, at the same
time, PaddleOCR (CPU, own virtualenv) unless results/ocr already holds every receipt;
report OCR speed and how many gold values appear verbatim in the OCR text (an upper bound
for any reader of that text); run B2 on the 100 receipts; compare with B0-JSON from
C7.1 with a paired bootstrap.

Run via notebooks/kaggle_driver.ipynb with SMOKE = "smoke_c08.py", NEED_VLLM = True,
NEED_OCR = True. Download /kaggle/working/results_c08.zip from the Output panel.
"""

from __future__ import annotations

import io
import json
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.data.schema import field_name, iter_leaves
from rvlm.eval.stats import paired_bootstrap
from rvlm.formats.codecs import JsonCodec
from rvlm.infer import vllm_server
from rvlm.infer.backends import OpenAIServerBackend
from rvlm.infer.cache import PredictionCache
from rvlm.infer.prompts import load_prompt
from rvlm.infer.report import load_rows, save_run
from rvlm.infer.runner import run_condition
from rvlm.ocr.layout import gold_value_coverage, ocr_text, read_pages

EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}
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


def main() -> int:
    cfg = load_config()
    inf, oc, c = cfg.inference, cfg.ocr, cfg.data.cord
    paths = cord.download(
        c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache", splits=("validation",)
    )
    records = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in records}
    res_dir = cfg.resolve(cfg.paths.results_dir)
    out_dir = res_dir / "c08"
    ocr_file = cfg.resolve(oc.cache_dir) / "cord_validation.jsonl"
    ok = True

    have = read_pages(ocr_file) if ocr_file.exists() else {}
    need_ocr = [r for r in records if r.receipt_id not in have or have[r.receipt_id].error]
    img_dir = cfg.resolve(cfg.paths.data_dir) / "ocr_in" / "validation"
    if need_ocr:
        img_dir.mkdir(parents=True, exist_ok=True)
        for r in need_ocr:
            fmt = Image.open(io.BytesIO(r.image_bytes)).format
            (img_dir / f"{r.receipt_id}{EXT.get(fmt, '.png')}").write_bytes(r.image_bytes)

    t0 = time.perf_counter()
    proc = vllm_server.start(
        inf.vllm_env,
        cfg.model.base_id,
        inf.port,
        inf.dtype,
        inf.max_model_len,
        inf.gpu_memory_utilization,
        gpu=0,
        log_path=out_dir / "vllm_server.log",
    )
    try:
        # ---- OCR (CPU) while vLLM loads (GPU) ------------------------------------------
        if need_ocr:
            # Re-OCR only the missing or failed receipts: point the script at a folder
            # holding just those images (the script skips ids already in the file, so
            # failed ones are removed from the file first).
            if ocr_file.exists():
                keep = [
                    ln
                    for ln in ocr_file.read_text().splitlines()
                    if ln and json.loads(ln)["id"] not in {r.receipt_id for r in need_ocr}
                ]
                ocr_file.write_text("".join(k + "\n" for k in keep))
            print(
                f"OCR: {len(need_ocr)} receipts with PaddleOCR {oc.paddleocr_version} "
                f"({oc.det_model} + {oc.rec_model}, {oc.device})",
                flush=True,
            )
            cmd = [
                str(Path(oc.env) / "bin" / "python"),
                str(cfg.resolve("scripts/ocr_paddle.py")),
                str(img_dir),
                str(ocr_file),
                "--det",
                oc.det_model,
                "--rec",
                oc.rec_model,
                "--device",
                oc.device,
                "--cpu-threads",
                str(oc.cpu_threads),
            ] + (["--enable-mkldnn"] if oc.enable_mkldnn else [])
            if subprocess.run(cmd).returncode != 0:
                print("OCR script failed; first errors recorded in", ocr_file)
                for ln in ocr_file.read_text().splitlines()[:3] if ocr_file.exists() else []:
                    print("  ", json.loads(ln).get("error", "")[:300])
                return 1
        else:
            print(f"OCR: all {len(records)} receipts already in {ocr_file.name} (cached)")
        pages = read_pages(ocr_file)
        missing = [
            r.receipt_id for r in records if r.receipt_id not in pages or pages[r.receipt_id].error
        ]
        if missing:
            ok = False
            print(f"OCR missing or failed for {len(missing)} receipts, e.g. {missing[:3]}")
        texts = {rid: ocr_text(p, oc.min_score) for rid, p in pages.items()}

        # OCR statistics and how much of the gold the OCR text contains verbatim.
        secs = [pages[r.receipt_id].seconds or 0 for r in records if r.receipt_id in pages]
        nbox = [len(pages[r.receipt_id].texts) for r in records if r.receipt_id in pages]
        cov = [0, 0]
        found_f, total_f = Counter(), Counter()
        for r in records:
            t = texts.get(r.receipt_id, "")
            f, n = gold_value_coverage(r.label, t)
            cov[0] += f
            cov[1] += n
            hay = " ".join(t.casefold().split())
            for path, value in iter_leaves(r.label):
                name = field_name(path)
                total_f[name] += 1
                found_f[name] += " ".join(value.casefold().split()) in hay
        meta_file = ocr_file.with_suffix(".meta.json")
        ocr_meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        cov_rate = round(cov[0] / cov[1], 4)
        print(
            f"OCR: median {statistics.median(secs):.2f} s/receipt on {oc.device}, "
            f"{statistics.mean(nbox):.1f} text boxes per receipt; gold values found verbatim "
            f"in the OCR text: {cov[0]}/{cov[1]} = {cov_rate:.1%}"
        )
        top = sorted(total_f, key=lambda k: -total_f[k])[:8]
        print("  by field:", ", ".join(f"{k} {found_f[k] / total_f[k]:.0%}" for k in top))
        print("Example OCR text (first receipt):\n" + texts[records[0].receipt_id][:600])

        # ---- B2 on vLLM -----------------------------------------------------------------
        backend = OpenAIServerBackend(
            f"http://127.0.0.1:{inf.port}", cfg.model.base_id, concurrency=inf.concurrency
        )
        if not backend.wait_until_ready(timeout_s=1200) or proc.poll() is not None:
            print("vLLM did not start; last log lines:")
            print("".join(open(out_dir / "vllm_server.log").readlines()[-40:]))
            return 1
        print(f"\nvLLM ready {time.perf_counter() - t0:.0f} s after start (OCR ran meanwhile)")
        prompt, h = load_prompt("ocr_json_v1")
        print(f"== b2_json_v1 (prompt ocr_json_v1 {h}, text only)")
        rep = run_condition(
            records,
            backend,
            JsonCodec(),
            prompt,
            cfg.vision.spec(),
            PredictionCache(cfg.resolve(inf.cache_file)),
            f"{cfg.model.base_id}@zeroshot",
            inf.max_new_tokens,
            inf.chunk,
            cfg.eval.item_match_min_name_sim,
            texts=texts,
        )
    finally:
        vllm_server.stop(proc)

    meta = {
        "format": "json",
        "codec": "json",
        "prompt": "ocr_json_v1",
        "prompt_hash": h,
        "split": "validation",
        "input": "ocr_text",
        "model": cfg.model.base_id,
        "backend": f"vllm {inf.vllm_version}",
        "decoder": "C7.1",
        "ocr": ocr_meta | {"min_score": oc.min_score},
        "ocr_gold_value_coverage": cov_rate,
        "ocr_median_s": round(statistics.median(secs), 3),
    }
    b2 = save_run(rep, golds, out_dir, "b2_json_v1", meta)
    b0 = json.loads((res_dir / "c07_1" / "b0_json_v2_rescored.json").read_text())
    print("\n" + "condition".ljust(16) + "".join(col[:10].rjust(11) for col in COLS))
    for name, s in (("B0-JSON (image)", b0), ("B2 (OCR text)", b2)):
        print(name.ljust(16) + "".join(f"{s[col]!s:>11}" for col in COLS))
    print("F1 by group:", json.dumps({"B0": b0["by_group"], "B2": b2["by_group"]}))
    tok = [p.prompt_tokens for p in rep.predictions if p.prompt_tokens]
    if tok:
        print(
            f"B2 prompt tokens: mean {statistics.mean(tok):.0f} (B0 sends the image: "
            f"~1,500-1,600 for a full-size receipt)"
        )

    rows_b0 = load_rows(res_dir / "c07_1" / "preds_b0_json_v2_rescored.jsonl")
    rows_b2 = load_rows(out_dir / "preds_b2_json_v1.jsonl")
    boot = paired_bootstrap(rows_b0, rows_b2, cfg.eval.bootstrap_resamples, cfg.eval.ci_level)
    wins = Counter(
        (b["f1"] > a["f1"]) - (b["f1"] < a["f1"])
        for a, b in zip(
            sorted(rows_b0, key=lambda r: r["id"]),
            sorted(rows_b2, key=lambda r: r["id"]),
            strict=True,
        )
    )
    print(
        f"B2 - B0 micro F1: {boot['diff']:+.4f}, 95% paired bootstrap "
        f"[{boot['lo']:+.4f}, {boot['hi']:+.4f}], B2 better in {boot['p_b_better']:.0%} of "
        f"resamples; per receipt B2 better {wins[1]}, worse {wins[-1]}, tied {wins[0]}"
    )
    summary = {
        "b2": b2,
        "b0_json_v2_rescored": {k: b0[k] for k in COLS},
        "b2_minus_b0": boot,
        "per_receipt": {"b2_better": wins[1], "b2_worse": wins[-1], "tied": wins[0]},
        "ocr_gold_value_coverage": cov_rate,
        "ocr_coverage_by_field": {k: round(found_f[k] / total_f[k], 4) for k in total_f},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(
        "Validation numbers decide nothing here beyond B2's prompt; reported B2 comes "
        "from the test run."
    )

    ok = ok and b2["receipts"] == len(records) and rep.generated + rep.cached == len(records)
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = Path("/kaggle/working/results_c08_stage")
        shutil.rmtree(stage, ignore_errors=True)
        for sub in ("results/c08", "results/ocr"):
            shutil.copytree(
                cfg.resolve(sub), stage / sub, ignore=shutil.ignore_patterns("vllm_server.log")
            )
        archive = shutil.make_archive("/kaggle/working/results_c08", "zip", stage)
        print(f"ARCHIVE: {archive} (download from the Output panel)")
    print("C8 SMOKE PASSED" if ok else "C8 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
