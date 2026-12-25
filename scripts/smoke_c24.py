"""C24 (Mac): GGUF export, quantization and the llama.cpp backend.

    bash scripts/setup_gguf_env.sh         # llama.cpp at a pinned commit: converter + build
    python scripts/smoke_c24.py
    python scripts/clean_gguf.py --yes     # afterwards: frees about 10 GB

1. Download the release from Hugging Face (Aditibaheti/receipt-vlm-qwen3vl-2b; its
   revision must be the C14 release, 4a820b8e) to data/merged/.
2. Convert to GGUF with llama.cpp's converter (reading a symlinked view of the download
   whose tokenizer_config.json transformers 4.57 can read; see gguf.prepare_source):
   language model F16 + vision projector F16;
   quantize the language model to Q8_0 and Q4_K_M. Files in data/gguf/ (about 7 GB).
3. For each quantization: llama-server (Metal if it starts, else CPU; one slot), the 100
   CORD validation receipts at the serving resolution R4 through the evaluation harness; F1,
   exact match, parse failures, seconds per receipt, file size, device. Validation only:
   the test set was used once, in C19. Reference: vLLM fp16 at R4 on the same receipts
   (C16, 0.885).
   Rule fixed before running (rvlm.deploy.gguf.choose_quant): the Space ships the
   smallest quantization within 1.0 F1 point of F16 GGUF.
4. With the chosen quantization: the API (python -m rvlm.serving pointed at llama-server)
   on 20 validation receipts must return the same receipt as the harness for each one,
   and one constrained request (JSON Schema grammar) must come back readable. Photos with
   an EXIF rotation are left out of that comparison and counted: the API turns them
   upright, as a phone photo needs, while training and the harness used stored pixels.
Writes results/c24/. Needs about 12 GB of free disk; about 45 minutes on an M-series Air.
llama-server and llama-quantize are built from the pinned commit by setup_gguf_env.sh
(Homebrew has no bottles for macOS 14, and a build from the same commit as the converter
keeps the two in step); binaries on PATH are the fallback.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request

PORT, API_PORT = 8090, 8766
PART = ".part"
MAX_LOSS = 1.0
EXPECTED_REVISION = "4a820b8e"
VLLM_R4 = "c16/f_json_free_r4"


def orientation(data: bytes) -> int:
    """EXIF orientation (1 = upright). The API applies it, as a phone photo needs; the
    harness, like training, used the stored pixels as they are."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return int(im.getexif().get(0x0112, 1))


def wait_http(url: str, timeout_s: float, proc=None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False


def main() -> int:
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.deploy import gguf
    from rvlm.formats.codecs import JsonCodec
    from rvlm.infer import vllm_server
    from rvlm.infer.backends import OpenAIServerBackend
    from rvlm.infer.cache import PredictionCache
    from rvlm.infer.prompts import load_prompt
    from rvlm.infer.report import load_rows, save_run
    from rvlm.infer.runner import run_condition
    from rvlm.serving.client import post_image

    cfg = load_config()
    res = cfg.resolve(cfg.paths.results_dir)
    out = res / "c24"
    out.mkdir(parents=True, exist_ok=True)
    data = cfg.resolve(cfg.paths.data_dir)
    tools = data / "tools"
    llama_dir, py = tools / "llama.cpp", tools / "gguf-env" / "bin" / "python"
    bins = gguf.find_binaries(tools)
    server_bin, quant_bin = bins["llama-server"], bins["llama-quantize"]
    if not (py.exists() and llama_dir.exists() and server_bin and quant_bin):
        print("Run `bash scripts/setup_gguf_env.sh` first (it ends with SETUP OK).")
        print("C24 SMOKE FAILED")
        return 1
    version = subprocess.run([server_bin, "--version"], capture_output=True, text=True)
    version = (version.stdout + version.stderr).strip().splitlines()[-1:]
    t0 = time.perf_counter()

    # 1. The release, at its C14 revision
    from huggingface_hub import HfApi, snapshot_download

    repo = cfg.deploy.hf_repo
    rev = HfApi().model_info(repo).sha
    if not rev.startswith(EXPECTED_REVISION):
        print(f"{repo} is at {rev[:8]}, not the C14 release {EXPECTED_REVISION}: stopping.")
        print("C24 SMOKE FAILED")
        return 1
    model_dir = data / "merged" / repo.split("/")[-1]
    snapshot_download(repo, revision=rev, local_dir=model_dir,
                      ignore_patterns=["adapter/*", "README.md"])  # fmt: skip
    print(f"release {repo}@{rev[:8]} in {model_dir}")

    # 2. Convert and quantize
    gdir = data / "gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    # Each file is written as <name>.part and renamed only when its tool exits cleanly, so
    # a crash (C24.2: llama-quantize SIGILL) never leaves a file a rerun takes as finished.
    for stale in gdir.glob(f"*{PART}"):
        stale.unlink()
    finals = [gdir / gguf.gguf_name("F16"), gdir / gguf.MMPROJ]
    if not all(f.exists() for f in finals):
        src = model_dir.with_name(model_dir.name + "-gguf-src")
        print(f"converter source {src}: {gguf.prepare_source(model_dir, src) or 'unchanged'}")
        cmds = gguf.convert_commands(str(py), llama_dir, src, gdir, PART)
        for cmd, final in zip(cmds, finals, strict=True):
            subprocess.run(cmd, check=True)
            final.with_name(final.name + PART).replace(final)
    for q in gguf.QUANTS[1:]:
        final = gdir / gguf.gguf_name(q)
        if not final.exists():
            subprocess.run(gguf.quantize_command(quant_bin, gdir, q, PART), check=True,
                           stdout=subprocess.DEVNULL)  # fmt: skip
            final.with_name(final.name + PART).replace(final)
    sizes = {q: round((gdir / gguf.gguf_name(q)).stat().st_size / 1e9, 2) for q in gguf.QUANTS}
    sizes["mmproj"] = round((gdir / gguf.MMPROJ).stat().st_size / 1e9, 2)
    print(f"GGUF files (GB): {sizes}")

    # 3. Each quantization on CORD validation at R4
    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, data / "hf_cache", splits=("validation",))
    val = list(cord.iter_split("validation", paths["validation"]))
    golds = {r.receipt_id: r.label for r in val}
    prompt, h = load_prompt(cfg.training.prompt_json)
    spec = cfg.vision.spec(cfg.vision.serving_max_pixels)
    cache = PredictionCache(cfg.resolve(cfg.inference.cache_file))
    url = f"http://127.0.0.1:{PORT}"
    runs = {}
    for q in gguf.QUANTS:
        cmd = gguf.server_command(server_bin, gdir / gguf.gguf_name(q), gdir / gguf.MMPROJ, PORT)
        proc = gguf.start_server(cmd, out / f"llama_server_{q}.log")
        try:
            if not wait_http(f"{url}/v1/models", 300, proc):
                print(f"llama-server {q} did not start; see {out / f'llama_server_{q}.log'}")
                print("C24 SMOKE FAILED")
                return 1
            log = out / f"llama_server_{q}.log"
            device = gguf.server_device(log.read_text(errors="replace") if log.exists() else "")
            print(f"  {q}: llama-server on {device}", flush=True)
            backend = OpenAIServerBackend(url, gguf.gguf_name(q), concurrency=1, timeout_s=600)
            rep = run_condition(val, backend, JsonCodec(), prompt, spec, cache,
                                f"llamacpp:{gguf.gguf_name(q)}@{rev[:8]}",
                                cfg.inference.max_new_tokens, cfg.inference.chunk,
                                cfg.eval.item_match_min_name_sim)  # fmt: skip
            runs[q] = save_run(rep, golds, out, f"gguf_{q}_r4",
                               {"format": "json", "codec": "json", "split": "validation",
                                "prompt": cfg.training.prompt_json, "prompt_hash": h,
                                "max_pixels": spec.max_pixels, "model": gguf.gguf_name(q),
                                "mmproj": gguf.MMPROJ, "hub_revision": rev,
                                "llama_cpp": version,
                                "backend": f"llama-server ({device}, 1 slot)"})  # fmt: skip
            runs[q]["device"] = device
            print(f"  {q}: F1 {runs[q]['f1']} exact {runs[q]['exact']} parse "
                  f"{runs[q]['parse_failure_rate']} {runs[q]['wall_s'] / len(val):.2f} s/receipt",
                  flush=True)  # fmt: skip
        finally:
            vllm_server.stop(proc)

    ref = json.loads((res / f"{VLLM_R4}.json").read_text())
    decision = gguf.choose_quant({q: r["f1"] for q, r in runs.items()}, MAX_LOSS)
    chosen = decision["chosen"]

    # 4. The API in front of llama-server: same receipts as the harness
    harness = {r["id"]: JsonCodec().decode(r["text"]).receipt
               for r in load_rows(out / f"preds_gguf_{chosen}_r4.jsonl")}  # fmt: skip
    proc = gguf.start_server(gguf.server_command(server_bin, gdir / gguf.gguf_name(chosen),
                                                 gdir / gguf.MMPROJ, PORT),
                             out / "llama_server_api.log")  # fmt: skip
    env = os.environ | {"RVLM_BACKEND": "openai", "RVLM_BASE_URL": url,
                        "RVLM_MODELS": json.dumps({"json": gguf.gguf_name(chosen), "toon": None}),
                        "RVLM_TIMEOUT_S": "600"}  # fmt: skip
    env.pop("RVLM_API_KEY", None)
    api = subprocess.Popen([sys.executable, "-m", "rvlm.serving", "--host", "127.0.0.1",
                            "--port", str(API_PORT)], env=env, stdout=subprocess.DEVNULL,
                           stderr=subprocess.STDOUT)  # fmt: skip
    same, diffs, cd, rotated = 0, [], {}, []
    try:
        api_url = f"http://127.0.0.1:{API_PORT}"
        if not (wait_http(f"{url}/v1/models", 300, proc) and wait_http(f"{api_url}/readyz", 60)):
            print("API or llama-server did not come up for the API check")
            print("C24 SMOKE FAILED")
            return 1
        rotated = [r.receipt_id for r in val if orientation(r.image_bytes) != 1]
        check = [r for r in val if r.receipt_id not in rotated][:20]
        for r in check:
            code, body, _ = post_image(api_url, r.image_bytes, timeout=600)
            if code == 200 and body.get("receipt") == harness[r.receipt_id]:
                same += 1
            else:
                diffs.append((r.receipt_id, code, body.get("status")))
        code, body, _ = post_image(api_url, val[0].image_bytes, {"constrained": "true"}, 600)
        cd = {"http": code, "status": body.get("status"), "constrained": body.get("constrained")}
    finally:
        api.terminate()
        vllm_server.stop(proc)

    summary = {"hub_revision": rev, "llama_cpp_converter": gguf.LLAMA_CPP_COMMIT,
               "llama_server": version, "sizes_gb": sizes,
               "runs": {q: {k: r[k] for k in ("f1", "exact", "parse_failure_rate",
                                                "mean_output_tokens", "wall_s", "device")}
                        for q, r in runs.items()},
               "vllm_fp16_r4": {"f1": ref["f1"], "exact": ref["exact"]},
               "decision": decision, "space_gguf": gguf.gguf_name(chosen),
               "api_same_as_harness": same, "api_diffs": diffs, "constrained_check": cd,
               "validation_images_with_exif_rotation": rotated,
               "minutes": round((time.perf_counter() - t0) / 60, 1)}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\n==== C24: GGUF on CORD validation at R4 ({len(val)} receipts) ====")
    print(f"  vLLM fp16 (C16)  F1 {ref['f1']}  exact {ref['exact']}")
    for q, r in runs.items():
        print(f"  {q:7s} {sizes[q]:5.2f} GB  F1 {r['f1']}  exact {r['exact']}  parse "
              f"{r['parse_failure_rate']}  {r['wall_s'] / len(val):.2f} s/receipt  loss vs F16 "
              f"{decision['loss_points_vs_f16'][q]:+.2f}")  # fmt: skip
    print(f"  mmproj F16 {sizes['mmproj']} GB")
    print(f"Decision (within {MAX_LOSS} point of F16): the Space ships {gguf.gguf_name(chosen)}")
    print(f"API vs harness on 20 upright receipts: {same}/20 identical; constrained request: {cd}")
    print(
        f"Validation photos with an EXIF rotation (the API turns them, training did not): "
        f"{len(rotated)} {rotated[:5]}"
    )
    ok = same == 20 and cd.get("http") == 200 and cd.get("status") != "failed"
    print("C24 SMOKE PASSED" if ok else "C24 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
