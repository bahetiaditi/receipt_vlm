"""C18.2 (Kaggle, T4 x2): SROIE loader, zero-shot baseline and F-SROIE.

Kaggle: Add Input -> Datasets -> urbikn/sroie-datasetv2. SMOKE = "smoke_c18_2.py",
NEED_VLLM = True, NEED_OCR = False, T4 x2, commit mode ("Save & Run All"), about 1.3 hours.
Download results_c18_2.zip (it holds results/c18_2/ and splits/sroie.json).

1. Find the dataset under /kaggle/input (folders matching data.sroie.input_glob), pair
   each image with its Task 3 key file, carve 10% of train as validation (seed 0), and
   write the frozen splits file. Prints what it found, so a layout surprise shows here.
2. Label tokens, JSON against TOON, on the training labels. Rule fixed before running:
   F-SROIE-TOON is trained later only if TOON saves at least 15% of tokens (claim 2b's
   falsification bar); otherwise SROIE stays JSON only.
3. B0-SROIE: the 2B base model zero-shot on SROIE validation (prompt
   zeroshot_sroie_json_v1), served by vLLM at R2.
4. F-SROIE: QLoRA, seed 1, the release recipe, trained on SROIE train (prompt
   train_sroie_json_v1), evaluated on SROIE validation. Compared with B0-SROIE receipt by
   receipt. Test numbers come from C19.

Pass: at least 600 train+validation and 300 test receipts with labels, and both runs
scored. SROIE has no stated licence here: images stay on Kaggle, nothing SROIE-trained
is published.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # training on GPU 0, vLLM on GPU 1
    from rvlm.config import load_config
    from rvlm.data import sroie
    from rvlm.deploy.release import serve_and_score
    from rvlm.eval.stats import paired_bootstrap
    from rvlm.formats.codecs import SroieJsonCodec
    from rvlm.infer.prompts import load_prompt
    from rvlm.infer.report import load_rows, save_run
    from rvlm.train import experiment
    from rvlm.vision.tokens import visual_tokens

    cfg = load_config()
    s = cfg.data.sroie
    res = cfg.resolve(cfg.paths.results_dir)
    out_dir = res / "c18_2"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Data
    roots = sroie.find_roots(Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input")), s.input_glob)
    if not roots:
        print(f"No folder matching {s.input_glob!r} under /kaggle/input: attach {s.source}.")
        print("C18.2 SMOKE FAILED")
        return 1
    splits, disc = sroie.load(roots, s.val_fraction, s.split_seed)
    summary = {"discovery": disc.summary()}
    print("SROIE discovery:", json.dumps(disc.summary(), indent=1))
    for split, recs in splits.items():
        print(f"  {split}: {len(recs)} receipts")
    if splits["train"]:
        ex = splits["train"][0]
        print(f"  example {ex.receipt_id}: {ex.image_path} + {ex.label_path.name} -> {ex.label}")
    data_ok = len(splits["train"]) + len(splits["validation"]) >= 600 and len(splits["test"]) >= 300
    if not data_ok:
        print("Fewer receipts than SROIE has (626 train, 347 test): check the discovery above.")
        print("C18.2 SMOKE FAILED")
        return 1
    frozen = sroie.splits_file(splits, s.source, s.val_fraction, s.split_seed)
    sf = cfg.resolve(s.splits_file)
    if sf.exists() and json.loads(sf.read_text())["splits"] != frozen["splits"]:
        print(f"{s.splits_file} differs from the data found: refusing to continue.")
        print("C18.2 SMOKE FAILED")
        return 1
    sf.parent.mkdir(parents=True, exist_ok=True)
    sf.write_text(json.dumps(frozen, indent=1) + "\n")

    spec = cfg.vision.spec()
    sizes = [r.image().size for r in splits["train"][:200]]
    toks = [visual_tokens(h, w, spec) for w, h in sizes]
    summary["images"] = {"median_wh": [statistics.median(w for w, _ in sizes),
                                       statistics.median(h for _, h in sizes)],
                         "median_visual_tokens_r2": statistics.median(toks),
                         "sampled": len(sizes)}  # fmt: skip
    print(f"  images (first 200 train): median {summary['images']['median_wh']} px, "
          f"{summary['images']['median_visual_tokens_r2']} visual tokens at R2")  # fmt: skip

    # 2. Label tokens, JSON vs TOON
    import toon_format

    from rvlm.formats.tokens import count_tokens, load_tokenizer

    tok = load_tokenizer(cfg.model.base_id, cfg.resolve(cfg.paths.data_dir) / "tokenizer")
    codec = SroieJsonCodec()
    j = [count_tokens(tok, codec.encode(r.label)) for r in splits["train"]]
    t = [count_tokens(tok, toon_format.encode(r.label[sroie.GROUP])) for r in splits["train"]]
    saving = round(1 - sum(t) / sum(j), 4)
    toon_gate = saving >= 0.15
    summary["label_tokens"] = {"json_mean": round(sum(j) / len(j), 1),
                               "toon_mean": round(sum(t) / len(t), 1), "toon_saving": saving,
                               "train_f_sroie_toon": toon_gate}  # fmt: skip
    print(f"Label tokens (train): JSON {summary['label_tokens']['json_mean']}, TOON "
          f"{summary['label_tokens']['toon_mean']} -> TOON saves {100 * saving:.1f}%; "
          f"F-SROIE-TOON {'WILL' if toon_gate else 'will NOT'} be trained (bar 15%)")  # fmt: skip

    # 3. B0-SROIE
    val, golds = splits["validation"], {r.receipt_id: r.label for r in splits["validation"]}
    prompt, ph = load_prompt(s.prompt_zeroshot)
    reps = serve_and_score(cfg, cfg.model.base_id, {"r2": spec}, val, prompt, "1",
                           out_dir / "vllm_server_b0.log", f"base:{cfg.model.base_id}",
                           codec=codec)  # fmt: skip
    if reps is None:
        print("C18.2 SMOKE FAILED (vLLM)")
        return 1
    b0 = save_run(reps["r2"], golds, out_dir, "b0_sroie",
                  {"format": "json", "codec": codec.name, "dataset": "sroie",
                   "prompt": s.prompt_zeroshot, "prompt_hash": ph, "split": "validation",
                   "model": cfg.model.base_id, "max_pixels": spec.max_pixels,
                   "backend": f"vllm {cfg.inference.vllm_version}"})  # fmt: skip

    # 4. F-SROIE
    plan = experiment.Plan("json", 1, "f_sroie_json_s1", dataset="sroie",
                           extra={"condition": "F-SROIE"})  # fmt: skip
    result = experiment.run(cfg, plan, splits["train"], val, out_dir, cfg.resolve("../adapters"))
    f = json.loads((out_dir / "f_sroie_json_s1.json").read_text())
    boot = paired_bootstrap(load_rows(out_dir / "preds_b0_sroie.jsonl"),
                            load_rows(out_dir / "preds_f_sroie_json_s1.jsonl"),
                            cfg.eval.bootstrap_resamples, cfg.eval.ci_level)  # fmt: skip

    def fields(x):
        return {k.split(".", 1)[1]: v["f1"] for k, v in x["metrics"]["by_field"].items()}

    b0_full = json.loads((out_dir / "b0_sroie.json").read_text())
    print(f"\n==== SROIE validation ({len(val)} receipts) ====")
    for name, x in (("B0-SROIE (2B zero-shot)", b0_full), ("F-SROIE (QLoRA, seed 1)", f)):
        print(f"  {name:26s} F1 {x['f1']} exact {x['exact']} parse {x['parse_failure_rate']} "
              f"out {x['mean_output_tokens']}  fields {fields(x)}")  # fmt: skip
    print(f"  F-SROIE - B0: {boot['diff']:+.4f} [{boot['lo']:+.4f}, {boot['hi']:+.4f}]")
    tl = result["train_log"]
    print(f"  F-SROIE training: {tl['n_train']} receipts, {tl['train_s'] / 60:.1f} min, "
          f"peak {tl['peak_gib']} GiB, adapter sha {tl['adapter_sha']}")  # fmt: skip

    summary |= {"b0": b0, "f_sroie": {k: f[k] for k in ("f1", "exact", "parse_failure_rate",
                                                        "mean_output_tokens")},
                "f_sroie_minus_b0": boot, "adapter_sha": tl["adapter_sha"]}  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(f"script {(time.perf_counter() - t0) / 60:.0f} min. Validation only.")
    ok = data_ok and f["f1"] is not None and b0["f1"] is not None
    if cfg.resolve(".").as_posix().startswith("/kaggle"):
        stage = cfg.resolve("../results_c18_2_stage")
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(out_dir, stage / "results" / "c18_2",
                        ignore=shutil.ignore_patterns("*.log"))  # fmt: skip
        (stage / "splits").mkdir()
        shutil.copy(sf, stage / "splits" / sf.name)
        print("ARCHIVE:", shutil.make_archive("/kaggle/working/results_c18_2", "zip", stage))
    print("C18.2 SMOKE PASSED" if ok else "C18.2 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
