"""C32: tidy gate result names, and the clean-clone check."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

from rvlm.config import REPO_ROOT


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_saved_output_results_are_named_by_file_and_carry_no_local_path():
    gate = _script("eval_gate")
    assert (
        gate.slug("/home/x/repo/results/c16/preds_f_json_free_r4.jsonl") == "preds_f_json_free_r4"
    )
    assert gate.slug("Aditibaheti/receipt-vlm-demo") == "Aditibaheti_receipt_vlm_demo"
    p = REPO_ROOT / "results" / "c16" / "preds_f_json_free_r4.jsonl"
    assert gate.repo_relative(p, REPO_ROOT) == "results/c16/preds_f_json_free_r4.jsonl"
    assert gate.repo_relative(Path("/elsewhere/p.jsonl"), REPO_ROOT) == "/elsewhere/p.jsonl"


def test_committed_results_carry_no_home_directory():
    for f in (REPO_ROOT / "results").rglob("*.json"):
        text = f.read_text(errors="ignore")
        assert "/Users/" not in text and "/home/" not in text, f


def test_pytest_counts():
    c32 = _script("smoke_c32")
    assert c32.pytest_counts("878 passed, 23 skipped in 26.3s") == {"passed": 878, "skipped": 23}
    assert c32.pytest_counts("1 failed, 3 passed in 1s") == {"failed": 1, "passed": 3}


def test_clean_clone_runs_the_readme_steps_in_order(tmp_path):
    c32 = _script("smoke_c32")
    seen = []

    def run(cmd, cwd, log):
        seen.append(" ".join(cmd))
        log.append({"cmd": " ".join(cmd), "code": 0, "seconds": 0.0})
        out = {"rev-parse": "abc\n", "pytest": "10 passed, 2 skipped in 1s",
               "ci_replay.py": "REPLAY OK", "write_docs.py": "DOCS UP TO DATE"}  # fmt: skip
        args = [Path(c).name for c in cmd]  # tmp_path itself contains "pytest"
        text = next((v for k, v in out.items() if k in args), "")
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    r = c32.clean_clone("https://example.org/r.git", "abc", tmp_path, run=run, python="py")
    assert r["checks"] == {"same_commit": True, "install": True, "tests": True,
                           "replay": True, "docs": True}  # fmt: skip
    assert r["tests"] == {"passed": 10, "skipped": 2}
    order = [
        "git clone",
        "-m venv",
        "requirements.txt",
        "-e .",
        "-m pytest",
        "ci_replay",
        "write_docs",
    ]
    positions = [next(i for i, c in enumerate(seen) if k in c) for k in order]
    assert positions == sorted(positions)
    assert all(str(tmp_path) not in e["cmd"] for e in r["log"])
    json.dumps(r)  # writable as is


def test_clean_clone_fails_on_a_different_commit(tmp_path):
    c32 = _script("smoke_c32")

    def run(cmd, cwd, log):
        log.append({"cmd": " ".join(cmd), "code": 0, "seconds": 0.0})
        text = "other\n" if "rev-parse" in cmd else "1 passed REPLAY OK DOCS UP TO DATE"
        return subprocess.CompletedProcess(cmd, 0, stdout=text, stderr="")

    r = c32.clean_clone("u", "abc", tmp_path, run=run, python="py")
    assert r["checks"]["same_commit"] is False
