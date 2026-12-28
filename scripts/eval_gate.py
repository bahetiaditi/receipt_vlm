"""Accuracy gate (C28; REFERENCE 8.6): score a model on the 50 golden receipts and block
a release that is more than 1 F1 point below the last one in results/releases.json.

    python scripts/eval_gate.py --space Aditibaheti/receipt-vlm-demo [--record v1.0.0]
    python scripts/eval_gate.py --url https://.../  (the FastAPI service; key in RVLM_API_KEY)
    python scripts/eval_gate.py --preds results/c07_1/preds_b0_json_v2_rescored.jsonl

--space and --url send the original golden photos (CORD validation, downloaded at the
pinned revision) to a deployed endpoint; --preds scores saved model outputs instead.
Writes results/c28/gate_<target>.json. --record VERSION appends the result to
results/releases.json, only if the gate passed and
only for a deployed endpoint. Answers are cached under data/c28/, so a run stopped by a
ZeroGPU daily allowance resumes. Exit 0 = passed, 1 = blocked or incomplete.
Also run by .github/workflows/eval-gate.yml (manual trigger).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

EXT = {"JPEG": ".jpg", "PNG": ".png"}


def slug(text: str) -> str:
    # A saved-outputs file is named by its stem (gate_preds_f_json_free_r4.json), not by
    # the tail of its absolute path.
    if text.endswith(".jsonl"):
        text = Path(text).stem
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[-60:]


def repo_relative(path: Path, root: Path) -> str:
    """The path as written in result files: relative to the repository when inside it, so
    committed results do not carry a local home directory."""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def ask_space(space: str, token: str | None):
    import httpx
    from gradio_client import Client, handle_file

    # gradio_client uploads the photo with httpx's default 5 s timeout; a full-size CORD
    # photo (several MB) on a home connection takes longer (C28: WriteTimeout at
    # cord_validation_0085). Allow 5 minutes per call.
    client = Client(
        space,
        token=token,
        verbose=False,
        httpx_kwargs={"timeout": httpx.Timeout(300.0, connect=30.0)},
    )

    def ask(photo: Path) -> dict:
        return client.predict(handle_file(str(photo)), api_name="/extract")[-1]

    return ask


def ask_url(url: str, key: str | None):
    from rvlm.serving.client import post_image

    def ask(photo: Path) -> dict:
        code, body, _ = post_image(url.rstrip("/"), photo.read_bytes(), {"format": "json"},
                                   timeout=600, api_key=key)  # fmt: skip
        if code != 200:
            raise RuntimeError(f"HTTP {code}: {body}")
        return body

    return ask


def from_endpoint(ask, records: dict, ids: list[str], cache: Path, photos: Path) -> tuple:
    """(receipts by id, first model_version, stop reason or None)."""
    from PIL import Image

    cache.parent.mkdir(parents=True, exist_ok=True)
    photos.mkdir(parents=True, exist_ok=True)
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    stopped = None
    for rid in ids:
        if rid in done:
            continue
        data = records[rid].image_bytes
        photo = photos / f"{rid}{EXT.get(Image.open(io.BytesIO(data)).format, '.jpg')}"
        photo.write_bytes(data)
        t0 = time.perf_counter()
        try:
            body = ask(photo)
        except Exception as exc:  # most likely the daily ZeroGPU allowance
            stopped = f"{type(exc).__name__}: {str(exc)[:300]}"
            print(f"  stopped at {rid}: {stopped}", flush=True)
            break
        row = {"id": rid, "receipt": body.get("receipt"), "status": body.get("status"),
               "model_version": body.get("model_version"),
               "seconds": round(time.perf_counter() - t0, 2)}  # fmt: skip
        done[rid] = row
        with cache.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  {rid}: {row['status']:<13} {row['seconds']:5.1f} s", flush=True)
    receipts = {rid: done[rid]["receipt"] for rid in ids if rid in done}
    versions = [done[rid].get("model_version") for rid in ids if rid in done]
    return receipts, next((v for v in versions if v), None), stopped


def from_preds(path: Path, ids: list[str]) -> dict:
    from rvlm.eval.golden import decode_texts

    rows = {r["id"]: r for r in (json.loads(x) for x in path.read_text().splitlines() if x)}
    missing = [rid for rid in ids if rid not in rows]
    if missing:
        raise SystemExit(f"{path} lacks golden receipts: {missing[:5]}")
    return decode_texts({rid: rows[rid].get("text") for rid in ids})


def git_sha(root: Path) -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                         capture_output=True, text=True)  # fmt: skip
    return out.stdout.strip() or os.environ.get("GITHUB_SHA", "?")[:7]


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config
    from rvlm.eval import golden
    from rvlm.validate.layer import Settings

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--space", help="Hugging Face Space id, e.g. USER/receipt-vlm-demo")
    target.add_argument("--url", help="base URL of the FastAPI service")
    target.add_argument("--preds", type=Path, help="saved outputs (results/*/preds_*.jsonl)")
    ap.add_argument("--record", metavar="VERSION", help="append to releases.json if passed")
    ap.add_argument("--out", type=Path, help="result JSON (default results/c28/gate_<target>.json)")
    args = ap.parse_args(argv)

    cfg = load_config()
    root = cfg.resolve(".")
    data = cfg.resolve(cfg.paths.data_dir)
    labels = golden.load_golden(root / golden.GOLDEN_DIR)
    ids = sorted(labels)
    name = args.space or args.url or repo_relative(args.preds, root)
    print(f"gate: {name} on {len(ids)} golden receipts", flush=True)
    model, stopped = None, None
    if args.preds:
        receipts = from_preds(args.preds, ids)
        endpoint = f"preds:{name}"
    else:
        from rvlm.data import cord

        c = cfg.data.cord
        paths = cord.download(c.hf_id, c.revision, data / "hf_cache", splits=("validation",))
        records = {r.receipt_id: r for r in cord.iter_split("validation", paths["validation"])
                   if r.receipt_id in labels}  # fmt: skip
        if args.space:
            from huggingface_hub import get_token

            ask, endpoint = ask_space(args.space, get_token()), f"space:{args.space}"
        else:
            ask = ask_url(args.url, os.environ.get("RVLM_API_KEY"))
            endpoint = f"url:{args.url}"
        cache = data / "c28" / f"gate_{slug(name)}.jsonl"
        receipts, model, stopped = from_endpoint(ask, records, ids, cache, data / "c28" / "photos")
    if len(receipts) < len(ids):
        print(f"{len(receipts)} of {len(ids)} answered ({stopped}); rerun to resume")
        print("GATE INCOMPLETE")
        return 1

    settings = Settings.load(cfg.resolve(cfg.rules.settings_file))
    result = golden.evaluate(receipts, labels, settings, cfg.eval.item_match_min_name_sim)
    releases = golden.load_releases(root / golden.RELEASES)
    verdict = golden.gate(result["f1"], releases)
    out = args.out or cfg.resolve(cfg.paths.results_dir) / "c28" / f"gate_{slug(name)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"target": endpoint, "model": model, "verdict": verdict,
                               **{k: v for k, v in result.items() if k != "rows"},
                               "rows": result["rows"]}, indent=1) + "\n")  # fmt: skip
    print(f"  F1 {result['f1']}  exact {result['exact']}  statuses {result['statuses']}")
    if verdict["last"]:
        print(f"  last release {verdict['last']}: F1 {verdict['last_f1']}; floor "
              f"{verdict['min_f1']} (at most {golden.GATE_MAX_DROP_POINTS} point "
              "below)")  # fmt: skip
    print(f"  {verdict['reason']}; result in {out}")
    if verdict["passed"] and args.record:
        if args.preds:
            print("not recorded: a release must be measured on a deployed endpoint")
        else:
            entry = golden.record_release(root / golden.RELEASES, args.record, result,
                                          model or "?", endpoint, git_sha(root),
                                          verdict)  # fmt: skip
            print(f"  recorded {entry['version']} in {golden.RELEASES}")
    print("GATE PASSED" if verdict["passed"] else "GATE BLOCKED")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
