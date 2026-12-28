"""C32 smoke (Mac): tidy the saved-output gate results, then rebuild the project from a
fresh clone of GitHub.

    python scripts/smoke_c32.py gates     before committing (seconds, no network)
    python scripts/smoke_c32.py clone     after committing and pushing (about 5 minutes)

gates
  Re-runs the accuracy gate on the two saved-output files of C28 (the vLLM deployment's
  validation outputs must pass, the zero-shot model's must be blocked). The results are
  now named after the outputs file (gate_preds_*.json) and record repo-relative paths;
  the C28 files with long path-derived names are removed.
clone
  Clones origin's main into a temporary folder; its commit must equal your HEAD (so push
  first). In a new virtualenv made with this Python it installs requirements.txt,
  requirements-serve.txt and the package, then runs the test suite, the replay test and
  the docs check: the three things anyone can run from the README with no data and no
  GPU. Writes results/c32/clean_clone.json; commit it afterwards.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAVED = ("results/c16/preds_f_json_free_r4.jsonl", "results/c07_1/preds_b0_json_v2_rescored.jsonl")
OLD = ("gate_ceipt_vlm_receipt_vlm_results_c16_preds_f_json_free_r4_jsonl.json",
       "gate_lm_receipt_vlm_results_c07_1_preds_b0_json_v2_rescored_jsonl.json")  # fmt: skip


def load_script(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gates(root: Path = ROOT) -> int:
    gate = load_script("eval_gate")
    codes = [gate.main(["--preds", str(root / p)]) for p in SAVED]
    for name in OLD:
        (root / "results" / "c28" / name).unlink(missing_ok=True)
    ok = codes == [0, 1]
    for p in SAVED:
        out = root / "results" / "c28" / f"gate_{gate.slug(p)}.json"
        target = json.loads(out.read_text())["target"]
        ok = ok and target == f"preds:{p}"
        print(f"  {out.relative_to(root)}  target {target}")
    print("C32 GATES OK" if ok else f"C32 GATES FAILED (exit codes {codes}, expected [0, 1])")
    return 0 if ok else 1


def _run(cmd: list[str], cwd: Path, log: list) -> subprocess.CompletedProcess:
    t0 = time.monotonic()
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    log.append({"cmd": " ".join(cmd[1:] if cmd[0] == sys.executable else cmd),
                "code": out.returncode, "seconds": round(time.monotonic() - t0, 1)})  # fmt: skip
    print(f"  [{out.returncode}] {log[-1]['cmd']}  ({log[-1]['seconds']} s)", flush=True)
    return out


def pytest_counts(text: str) -> dict:
    return {k: int(v) for v, k in re.findall(r"(\d+) (passed|skipped|failed|errors?)", text)}


def clean_clone(url: str, head: str, workdir: Path, run=_run, python: str = sys.executable) -> dict:
    log: list = []
    repo, env = workdir / "repo", workdir / "venv"
    steps = {}
    run(["git", "clone", "--depth", "1", url, str(repo)], workdir, log)
    cloned = run(["git", "rev-parse", "HEAD"], repo, log).stdout.strip()
    steps["same_commit"] = cloned == head
    run([python, "-m", "venv", str(env)], workdir, log)
    py = str(env / ("Scripts" if sys.platform == "win32" else "bin") / "python")
    inst = run([py, "-m", "pip", "install", "-q", "-r", "requirements.txt",
                "-r", "requirements-serve.txt"], repo, log)  # fmt: skip
    inst2 = run([py, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"], repo, log)
    steps["install"] = inst.returncode == 0 and inst2.returncode == 0
    tests = run([py, "-m", "pytest", "-p", "no:cacheprovider"], repo, log)  # addopts has -q
    counts = pytest_counts(tests.stdout[-2000:])
    steps["tests"] = tests.returncode == 0 and counts.get("passed", 0) > 0
    replay = run([py, "scripts/ci_replay.py"], repo, log)
    steps["replay"] = replay.returncode == 0 and "REPLAY OK" in replay.stdout
    docs = run([py, "scripts/write_docs.py", "--check"], repo, log)
    steps["docs"] = docs.returncode == 0 and "DOCS UP TO DATE" in docs.stdout
    for entry in log:  # no local temporary paths in a committed file
        entry["cmd"] = entry["cmd"].replace(str(workdir), "<tmp>")
    return {"url": url, "commit": cloned, "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}", "tests": counts,
            "checks": steps, "log": log}  # fmt: skip


def clone(root: Path = ROOT) -> int:
    git = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()  # fmt: skip
    head, url = git("rev-parse", "HEAD"), git("remote", "get-url", "origin")
    git("fetch", "-q", "origin", "main")
    if git("rev-parse", "origin/main") != head:
        print("Push first: origin/main is not your HEAD.")
        return 1
    print(f"clean clone of {url} at {head[:7]}")
    with tempfile.TemporaryDirectory(prefix="rvlm-clone-") as tmp:
        result = clean_clone(url, head, Path(tmp))
        shutil.rmtree(Path(tmp) / "venv", ignore_errors=True)
    out = root / "results" / "c32" / "clean_clone.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    ok = all(result["checks"].values())
    print(f"  tests {result['tests']}; checks {result['checks']}")
    print("C32 CLONE PASSED" if ok else "C32 CLONE FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["gates", "clone"])
    args = ap.parse_args(argv)
    return gates() if args.step == "gates" else clone()


if __name__ == "__main__":
    sys.exit(main())
