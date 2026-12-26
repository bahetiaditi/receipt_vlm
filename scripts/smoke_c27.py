"""C27 smoke (Mac): deploy the public demo to a Hugging Face ZeroGPU Space and check it.

    pip install -r requirements-space.txt          (once; gradio_client)
    hf auth login                                  (once; a token with write access)
    python scripts/smoke_c27.py [--space USER/receipt-vlm-demo] [--skip-deploy] [--n 20]

Why ZeroGPU: since July 2026 Hugging Face requires a paid plan for new Gradio and Docker
Spaces on CPU hardware, so the planned free CPU demo (llama.cpp, C24's Q8_0 GGUF) cannot
be hosted for free. Free accounts can still host Gradio Spaces on ZeroGPU, which lend a
GPU to one function call at a time; the Space runs the released merged model with
transformers in fp16 (decided with Aditi, 2026-12-26). The CPU load test of REFERENCE 8.7
is dropped with it (no CPU endpoint), and so is TOON on the CPU.

1. Builds the Space folder in data/c27/space: space/app.py and space/requirements.txt,
   src/rvlm, configs/, the C17 rule settings, three CORD test photos as examples, the
   about text (every number read from results/c19, c24 and c26) and README.md.
2. Creates the Space (Gradio SDK, ZeroGPU hardware, public) and uploads the folder.
3. Waits until it is RUNNING (the first build installs torch: about 5-10 minutes).
4. Parity check: the first N CORD test receipts through the Space's API (gradio_client,
   your token, so your daily ZeroGPU allowance: a few seconds each). Rule fixed before
   running: the Space's field F1 on these receipts is within 2.0 points of what the
   vLLM deployment returned for the same receipts in C25 (results/c25). Reported: identical
   receipts, statuses, latency. Answers are cached in data/c27/space_preds.jsonl, so a run
   stopped by the daily allowance resumes where it stopped.

Writes results/c27/{summary.json, preds_space.jsonl}.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

SPACE_NAME = "receipt-vlm-demo"
HARDWARE = "zero-a10g"  # huggingface_hub's name for ZeroGPU
SDK_VERSION = "6.34.0"
EXAMPLES = ("cord_test_0075", "cord_test_0000", "cord_test_0024")  # accepted, review, accepted
N_PARITY, MAX_DIFF_POINTS = 20, 2.0
GITHUB = "https://github.com/bahetiaditi/receipt_vlm"
EXT = {"JPEG": ".jpg", "PNG": ".png"}
VIDEO_LINE = "\nA recorded demo video is in the app's **Demo video** tab.\n"
STALE = ["src/**", "configs/**", "examples/**", "results/**"]  # replaced on every upload
BAD_STAGES = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}


def readme(model_repo: str, about: str, video: bool = False) -> str:
    return f"""---
title: Receipt Photo to JSON
emoji: 🧾
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {SDK_VERSION}
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Fine-tuned Qwen3-VL-2B reads receipts into validated JSON
models:
  - {model_repo}
suggested_hardware: {HARDWARE}
---

# Receipt photo to JSON

Code, evaluation and the full write-up: [{GITHUB.split("github.com/")[1]}]({GITHUB}).
{VIDEO_LINE if video else ""}
{about}"""


def build_space(root: Path, out: Path, records: dict, model_repo: str, revision: str,
                video: Path | None = None, video_on_space: bool = False) -> Path:  # fmt: skip
    """Everything the Space needs, in one folder (replaced on every run); ``video`` is
    the recorded demo as MP4 (scripts/make_demo_video.py), copied as demo.mp4."""
    from PIL import Image

    from rvlm.serving.space import about_markdown

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("app.py", "requirements.txt"):
        shutil.copy2(root / "space" / name, out / name)
    shutil.copytree(root / "src" / "rvlm", out / "src" / "rvlm",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "testing"))  # fmt: skip
    shutil.copytree(root / "configs", out / "configs")
    (out / "results" / "c17").mkdir(parents=True)
    shutil.copy2(root / "results" / "c17" / "rule_settings.json", out / "results" / "c17")
    (out / "examples").mkdir()
    for rid in EXAMPLES:
        data = records[rid].image_bytes
        fmt = Image.open(io.BytesIO(data)).format
        (out / "examples" / f"{rid}{EXT.get(fmt, '.jpg')}").write_bytes(data)
    about = about_markdown(root / "results", model_repo, revision)
    (out / "about.md").write_text(about)
    (out / "space.json").write_text(json.dumps({"model_repo": model_repo, "revision": revision},
                                               indent=2) + "\n")  # fmt: skip
    if video:
        shutil.copy2(video, out / "demo.mp4")
    (out / "README.md").write_text(readme(model_repo, about, video=bool(video) or video_on_space))
    return out


def git_sha(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                              capture_output=True, text=True).stdout.strip() or "?"  # fmt: skip
    except OSError:
        return "?"


def deploy(api, space_id: str, folder: Path, message: str) -> None:
    """Upload the folder. A demo.mp4 already on the Space stays unless a new one is sent
    (a release from CI has no recording)."""
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", space_hardware=HARDWARE,
                    private=False, exist_ok=True)  # fmt: skip
    stale = STALE + (["demo.mp4"] if (folder / "demo.mp4").exists() else [])
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(folder),
                      commit_message=message, delete_patterns=stale)  # fmt: skip
    rt = api.get_space_runtime(space_id)
    if rt.requested_hardware != HARDWARE and rt.hardware != HARDWARE:
        api.request_space_hardware(space_id, HARDWARE)


def wait_running(api, space_id: str, timeout_s: float = 2400, poll_s: float = 15) -> str:
    t0, last = time.monotonic(), None
    while time.monotonic() - t0 < timeout_s:
        stage = str(api.get_space_runtime(space_id).stage)
        stage = stage.split(".")[-1]
        if stage != last:
            print(f"  {time.monotonic() - t0:5.0f} s  {stage}", flush=True)
            last = stage
        if stage == "RUNNING" or stage in BAD_STAGES:
            return stage
        time.sleep(poll_s)
    return f"TIMEOUT ({last})"


def print_logs(api, space_id: str, build: bool, n: int = 40) -> None:
    try:
        lines = list(api.fetch_space_logs(space_id, build=build))
    except Exception as exc:  # logs are a convenience; never mask the real failure
        print(f"  (could not fetch logs: {type(exc).__name__}: {exc})")
        return
    print(f"---- last {n} {'build' if build else 'run'} log lines ----")
    for line in lines[-n:]:
        print("  " + str(line).rstrip())


def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return {r["id"]: r for r in rows}


def ask_space(client, photo: Path) -> tuple[dict, float]:
    from gradio_client import handle_file

    t0 = time.perf_counter()
    out = client.predict(handle_file(str(photo)), api_name="/extract")
    return out[-1], time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import HfApi, get_token

    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.deploy.modal_launch import HUB_REVISION
    from rvlm.eval.score import score_receipt
    from rvlm.eval.stats import micro_f1
    from rvlm.infer.report import load_rows

    ap = argparse.ArgumentParser()
    ap.add_argument("--space", help=f"USER/{SPACE_NAME} (default: your user name)")
    ap.add_argument("--skip-deploy", action="store_true", help="check the running Space only")
    ap.add_argument(
        "--deploy-only",
        action="store_true",
        help="build, upload and wait until running; no parity check (release CI)",
    )
    ap.add_argument("--n", type=int, default=N_PARITY)
    ap.add_argument("--video", type=Path, help="demo MP4 (default: data/c27/demo.mp4 if there)")
    args = ap.parse_args(argv)

    cfg = load_config()
    root = cfg.resolve(".")
    data, res = cfg.resolve(cfg.paths.data_dir), cfg.resolve(cfg.paths.results_dir)
    out = res / "c27"
    out.mkdir(parents=True, exist_ok=True)
    token = get_token()
    if not token:
        print("No Hugging Face token: run `hf auth login` (write access) first.")
        return 1
    api = HfApi(token=token)
    user = api.whoami()["name"]
    space_id = args.space or f"{user}/{SPACE_NAME}"
    model_repo = cfg.deploy.hf_repo
    print(f"user {user}; space {space_id}; model {model_repo}@{HUB_REVISION[:8]}")

    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, data / "hf_cache", splits=("test",))
    records = {r.receipt_id: r for r in cord.iter_split("test", paths["test"])}

    if not args.skip_deploy:
        video = args.video or data / "c27" / "demo.mp4"
        on_space = False
        if not video.exists():
            video = None
            try:
                on_space = api.file_exists(space_id, "demo.mp4", repo_type="space")
            except Exception:  # a new Space, or no access: no video either way
                on_space = False
            print(f"no local demo video; the Space {'keeps its' if on_space else 'has no'} video")
        folder = build_space(root, data / "c27" / "space", records, model_repo, HUB_REVISION,
                             video, on_space)  # fmt: skip
        n_files = sum(1 for p in folder.rglob("*") if p.is_file())
        print(f"Space folder: {folder} ({n_files} files)", flush=True)
        deploy(api, space_id, folder, f"C27 deploy from receipt_vlm {git_sha(root)}")
        print(f"uploaded; https://huggingface.co/spaces/{space_id}", flush=True)
    stage = wait_running(api, space_id)
    rt = api.get_space_runtime(space_id)
    hardware = str(rt.hardware).split(".")[-1]
    print(f"stage {stage}; hardware {hardware}", flush=True)
    if stage != "RUNNING":
        print_logs(api, space_id, build=stage in ("BUILD_ERROR", "CONFIG_ERROR"))
        print(f"logs: https://huggingface.co/spaces/{space_id}?logs=container")
        print("C27 SMOKE FAILED (Space not running)")
        return 1
    if args.deploy_only:
        print("C27 DEPLOY OK (no parity check)")
        return 0

    from gradio_client import Client
    from PIL import Image

    client = Client(space_id, token=token, verbose=False)
    golds = {rid: r.label for rid, r in records.items()}
    ids = sorted(records)[: args.n]
    cache_file = data / "c27" / "space_preds.jsonl"
    cache = load_cache(cache_file)
    photos = data / "c27" / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    stopped = None
    for rid in ids:
        if rid in cache:
            continue
        fmt = Image.open(io.BytesIO(records[rid].image_bytes)).format
        photo = photos / f"{rid}{EXT.get(fmt, '.jpg')}"
        photo.write_bytes(records[rid].image_bytes)
        try:
            body, secs = ask_space(client, photo)
        except Exception as exc:  # most likely the daily ZeroGPU allowance
            stopped = f"{type(exc).__name__}: {str(exc)[:300]}"
            print(f"  stopped at {rid}: {stopped}", flush=True)
            break
        s = score_receipt(body.get("receipt"), golds[rid], cfg.eval.item_match_min_name_sim)
        row = {"id": rid, "status": body.get("status"), "receipt": body.get("receipt"),
               "usage": body.get("usage"), "seconds": round(secs, 2), "tp": s.counts.tp,
               "fp": s.counts.fp, "fn": s.counts.fn, "exact": s.exact,
               "parsed": s.parsed}  # fmt: skip
        cache[rid] = row
        with cache_file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  {rid}: {row['status']:<13} {secs:5.1f} s  F1 tp/fp/fn "
              f"{s.counts.tp}/{s.counts.fp}/{s.counts.fn}", flush=True)  # fmt: skip

    done = [cache[rid] for rid in ids if rid in cache]
    if len(done) < len(ids):
        print(f"\n{len(done)} of {len(ids)} receipts done; rerun with --skip-deploy (after the "
              "allowance resets) to finish.")  # fmt: skip
        print("C27 SMOKE INCOMPLETE")
        return 1
    with (out / "preds_space.jsonl").open("w") as f:
        for r in done:
            f.write(json.dumps(r) + "\n")
    c25 = {r["id"]: r for r in load_rows(res / "c25" / "preds_live_json.jsonl")}
    vllm = []  # C25's answers, scored again with the same scorer and labels
    for r in done:
        v = c25[r["id"]]
        sc = score_receipt(v["receipt"], golds[r["id"]], cfg.eval.item_match_min_name_sim)
        vllm.append(v | {"tp": sc.counts.tp, "fp": sc.counts.fp, "fn": sc.counts.fn})
    f1_space, f1_vllm = round(micro_f1(done), 4), round(micro_f1(vllm), 4)
    diff = round(100 * (f1_space - f1_vllm), 2)
    same = sum(r["receipt"] == c25[r["id"]]["receipt"] for r in done)
    secs = [r["seconds"] for r in done]
    model_s = [r["usage"]["model_ms"] / 1000 for r in done if r.get("usage")]
    checks = {
        "space_running_on_zerogpu": hardware == HARDWARE,
        "every_receipt_answered": all(r["status"] in ("accepted", "needs_review") for r in done),
        "f1_within_rule": abs(diff) <= MAX_DIFF_POINTS,
    }
    summary = {
        "space": space_id, "url": f"https://huggingface.co/spaces/{space_id}",
        "hardware": hardware, "model": f"{model_repo}@{HUB_REVISION}", "dtype": "float16",
        "sdk": f"gradio {SDK_VERSION}", "n": len(done), "f1_space": f1_space,
        "f1_vllm_c25_same_receipts": f1_vllm, "diff_points": diff,
        "max_diff_points": MAX_DIFF_POINTS, "identical_receipts": same,
        "vllm_retries_on_these": sum(bool(r.get("retry")) for r in vllm),
        "statuses": {s: sum(r["status"] == s for r in done) for s in {r["status"] for r in done}},
        "latency_p50_s": round(statistics.median(secs), 2),
        "latency_max_s": round(max(secs), 2),
        "model_p50_s": round(statistics.median(model_s), 2) if model_s else None,
        "checks": checks,
    }  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n==== C27: {space_id} ({hardware}) vs the vLLM deployment (C25) ====")
    print(f"  {len(done)} CORD test receipts: Space F1 {f1_space}  vLLM {f1_vllm}  "
          f"diff {diff:+.2f} points (rule: within {MAX_DIFF_POINTS})")  # fmt: skip
    print(f"  identical receipts {same}/{len(done)}; statuses {summary['statuses']}")
    print(f"  latency per receipt (incl. queue and GPU attach): p50 {summary['latency_p50_s']} s, "
          f"max {summary['latency_max_s']} s; model p50 {summary['model_p50_s']} s")  # fmt: skip
    print(f"  checks: {checks}")
    ok = all(checks.values())
    print("C27 SMOKE PASSED" if ok else "C27 SMOKE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
