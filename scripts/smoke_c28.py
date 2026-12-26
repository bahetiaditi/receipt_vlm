"""C28 smoke (Mac): golden set, replay test, accuracy gate, then CI and the first release.

    python scripts/smoke_c28.py local      before committing (about 5 minutes)
    python scripts/smoke_c28.py ci         after committing and pushing (about 15 minutes)

local
  1. Golden set: 50 CORD validation receipts (rvlm.eval.golden), labels committed in
     results/golden (CC BY 4.0).
  2. Replay test: writes results/golden/replay_expected.json once, then checks it
     (scripts/ci_replay.py, the step CI runs first on every push).
  3. A deliberately broken rule, in this process (has_total always fails): the replay
     test must catch it.
  4. Gate on the live Space (50 photos through its API, your ZeroGPU allowance; cached and
     resumable): no release yet, so it passes and is recorded as v1.0.0 in
     results/releases.json.
  5. Gate on saved outputs, nothing recorded: the vLLM deployment's validation outputs
     (results/c16) must pass; the zero-shot base model's (B0, results/c07_1) must be
     blocked. That is "the gate blocks a worse model".
ci
  6. Waits for the CI run of your pushed commit on GitHub: must succeed.
  7. Pushes a branch with the broken rule (from a temporary worktree; your files are not
     touched): its CI run must fail at the Replay test step. The branch is then deleted.
  8. Tags the release (v1.0.0) and pushes the tag: the Release workflow must build and
     push the API image to GitHub Container Registry. The Space is redeployed only if the
     repository has an HF_TOKEN secret (not needed now: it already runs this code).
  Writes results/c28/ci.json; commit it afterwards.

GitHub's API is read without a token (public repository; 60 requests an hour), or with
GITHUB_TOKEN from the environment if set.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

SPACE = "Aditibaheti/receipt-vlm-demo"
FIRST_RELEASE = "v1.0.0"
B0_PREDS = Path("results/c07_1/preds_b0_json_v2_rescored.jsonl")  # zero-shot 2B, validation
DEMO_BRANCH = "ci-demo-broken-rule"
BROKEN_RULE = """

# C28 CI demo: a deliberately broken rule (has_total always fails). This code exists only
# on the branch ci-demo-broken-rule, which scripts/smoke_c28.py deletes after the run.
_real_run_checks = run_checks


def run_checks(receipt, tolerances=None):  # noqa: F811
    out = _real_run_checks(receipt, tolerances)
    return [CheckResult(c.check, Outcome.FAIL) if c.check == "has_total" else c for c in out]
"""
POLL_S, WAIT_S = 30, 1800


def load_script(root: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, root / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def broken_rule():
    """The BROKEN_RULE change, applied in this process only."""
    from rvlm.validate import layer

    real = layer.run_checks

    def run_checks(receipt, tolerances=None):
        out = real(receipt, tolerances)
        return [layer.CheckResult(c.check, layer.Outcome.FAIL) if c.check == "has_total" else c
                for c in out]  # fmt: skip

    layer.run_checks = run_checks
    try:
        yield
    finally:
        layer.run_checks = real


def gate_json(root: Path, res: Path, name: str) -> dict:
    slug = load_script(root, "eval_gate").slug(name)
    return json.loads((res / "c28" / f"gate_{slug}.json").read_text())


# ---- local -----------------------------------------------------------------------------
def cmd_local(cfg, root: Path, res: Path) -> int:
    from rvlm.data import cord
    from rvlm.eval import golden
    from rvlm.validate.layer import Settings

    gdir = root / golden.GOLDEN_DIR
    if not (gdir / "labels.jsonl").exists():
        c = cfg.data.cord
        paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                              splits=("validation",))  # fmt: skip
        records = list(cord.iter_split("validation", paths["validation"]))
        ids = golden.save_golden(gdir, records, c.revision)
        print(f"1. golden set written: {len(ids)} receipts ({ids[0]} ... {ids[-1]})")
    else:
        print(f"1. golden set present: {len(golden.load_golden(gdir))} receipts")

    replay = load_script(root, "ci_replay")
    if not (gdir / "replay_expected.json").exists():
        replay.main(["--write"])
    ok_replay = replay.main([]) == 0
    print(f"2. replay test: {'OK' if ok_replay else 'FAILED'}", flush=True)

    settings = Settings.load(cfg.resolve(cfg.rules.settings_file))
    expected = json.loads((gdir / "replay_expected.json").read_text())
    with broken_rule():
        broken = golden.replay(root, settings, cfg.eval.item_match_min_name_sim)
    caught = golden.diff_replay(expected, broken)
    print(f"3. broken rule (has_total always fails): replay finds {len(caught)} differences; "
          f"statuses {expected['statuses']} -> {broken['statuses']}", flush=True)  # fmt: skip

    gate = load_script(root, "eval_gate")
    releases = golden.load_releases(root / golden.RELEASES)
    done = any(r["version"] == FIRST_RELEASE for r in releases)
    record = [] if done else ["--record", FIRST_RELEASE]
    note = "already recorded" if done else f"recording {FIRST_RELEASE}"
    print(f"4. gate on the live Space {SPACE} ({note})", flush=True)
    rc_space = gate.main(["--space", SPACE, *record])
    if rc_space != 0:
        print("C28 LOCAL INCOMPLETE: the Space gate did not pass (see above); rerun to resume")
        return 1
    print("5. gate on saved outputs (nothing recorded)", flush=True)
    vllm_preds, b0 = str(root / golden.SERVED_PREDS), str(root / B0_PREDS)
    rc_vllm = gate.main(["--preds", vllm_preds])
    rc_b0 = gate.main(["--preds", b0])

    space_res, vllm_res, b0_res = (gate_json(root, res, n) for n in (SPACE, vllm_preds, b0))
    rel = golden.load_releases(root / golden.RELEASES)
    checks = {
        "replay_ok": ok_replay,
        "broken_rule_caught": len(caught) > 0,
        "space_gate_passed_and_recorded": rc_space == 0 and rel[-1]["version"] == FIRST_RELEASE,
        "vllm_outputs_pass": rc_vllm == 0,
        "zero_shot_blocked": rc_b0 == 1,
    }
    summary = {
        "golden": {"n": expected["n"], "replay_f1": expected["f1"],
                   "replay_statuses": expected["statuses"]},
        "broken_rule": {"differences": len(caught), "statuses": broken["statuses"],
                        "first": caught[:5]},
        "release": rel[-1],
        "gates": {name: {"f1": r["f1"], "exact": r["exact"], "statuses": r["statuses"],
                         "verdict": r["verdict"]}
                  for name, r in (("space", space_res), ("vllm_c16_outputs", vllm_res),
                                  ("b0_zero_shot_outputs", b0_res))},
        "checks": checks,
    }  # fmt: skip
    out = res / "c28" / "local.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n==== C28 local ====")
    print(f"  golden set {expected['n']}; replay F1 {expected['f1']} (vLLM outputs, validation)")
    print(f"  broken rule caught: {len(caught)} receipts differ")
    for name, r in summary["gates"].items():
        v = r["verdict"]
        print(f"  gate {name:<22} F1 {r['f1']:.4f}  {'PASS' if v['passed'] else 'BLOCKED'}"
              f"  ({v['reason']})")  # fmt: skip
    print(f"  release recorded: {rel[-1]['version']} F1 {rel[-1]['golden']['f1']} "
          f"({rel[-1]['endpoint']})")  # fmt: skip
    print(f"  checks: {checks}")
    ok = all(checks.values())
    print("C28 LOCAL PASSED" if ok else "C28 LOCAL FAILED")
    return 0 if ok else 1


# ---- ci --------------------------------------------------------------------------------
def git(root: Path, *args: str, check: bool = True) -> str:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout.strip()


def owner_repo(url: str) -> str:
    m = re.search(r"github\.com[:/]([^/]+)/([^/]+?)(?:\.git)?/?$", url)
    if not m:
        raise ValueError(f"not a GitHub remote: {url}")
    return f"{m.group(1)}/{m.group(2)}"


def gh(path: str) -> dict:
    req = urllib.request.Request(f"https://api.github.com{path}",
                                 headers={"Accept": "application/vnd.github+json"})  # fmt: skip
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 403 and e.headers.get("X-RateLimit-Remaining") == "0":
                reset = int(e.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(5, min(900, reset - time.time()))
                print(f"  GitHub API rate limit; waiting {wait:.0f} s", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("GitHub API still rate-limited")


def wait_run(repo: str, workflow: str, sha: str, branch: str | None = None,
             timeout_s: float = WAIT_S) -> dict:  # fmt: skip
    """The newest run of ``workflow`` for commit ``sha`` (and ``branch`` or tag), once done."""
    t0, last = time.monotonic(), None
    while time.monotonic() - t0 < timeout_s:
        runs = gh(f"/repos/{repo}/actions/runs?head_sha={sha}&per_page=30")["workflow_runs"]
        mine = [r for r in runs if r["name"] == workflow
                and (branch is None or r["head_branch"] == branch)]  # fmt: skip
        if mine:
            run = max(mine, key=lambda r: r["run_number"])
            state = f"{run['status']}/{run.get('conclusion')}"
            if state != last:
                print(f"  {time.monotonic() - t0:5.0f} s  {workflow} #{run['run_number']}: "
                      f"{state}  {run['html_url']}", flush=True)  # fmt: skip
                last = state
            if run["status"] == "completed":
                return run
        elif last is None:
            print(f"  waiting for the {workflow} run of {sha[:7]} to appear ...", flush=True)
            last = "none"
        time.sleep(POLL_S)
    raise TimeoutError(f"{workflow} for {sha[:7]} not finished after {timeout_s} s")


def failed_steps(repo: str, run: dict) -> list[str]:
    jobs = gh(f"/repos/{repo}/actions/runs/{run['id']}/jobs")["jobs"]
    return [s["name"] for j in jobs for s in j.get("steps", []) if s.get("conclusion") == "failure"]


def push_broken_branch(root: Path) -> str:
    """Commit BROKEN_RULE on DEMO_BRANCH in a temporary worktree and push it; -> its sha."""
    git(root, "branch", "-D", DEMO_BRANCH, check=False)
    tmp = Path(tempfile.mkdtemp(prefix="rvlm-ci-demo-")) / "wt"
    git(root, "worktree", "add", "-b", DEMO_BRANCH, str(tmp), "HEAD")
    try:
        layer = tmp / "src" / "rvlm" / "validate" / "layer.py"
        layer.write_text(layer.read_text() + BROKEN_RULE)
        git(tmp, "commit", "-q", "-am", "CI demo: a deliberately broken rule (branch deleted "
                                       "after the run)")  # fmt: skip
        git(tmp, "push", "-q", "-f", "origin", DEMO_BRANCH)
        return git(tmp, "rev-parse", "HEAD")
    finally:
        git(root, "worktree", "remove", "--force", str(tmp), check=False)


def delete_branch(root: Path) -> None:
    git(root, "push", "-q", "origin", "--delete", DEMO_BRANCH, check=False)
    git(root, "branch", "-D", DEMO_BRANCH, check=False)


def cmd_ci(cfg, root: Path, res: Path) -> int:
    from rvlm.eval import golden

    repo = owner_repo(git(root, "remote", "get-url", "origin"))
    sha = git(root, "rev-parse", "HEAD")
    remote = git(root, "ls-remote", "origin", "refs/heads/main").split("\t")[0]
    if remote != sha:
        print(f"HEAD {sha[:7]} is not what GitHub has on main ({remote[:7]}): commit and push "
              "first")  # fmt: skip
        return 1
    rel = golden.load_releases(root / golden.RELEASES)
    if not rel:
        print("no release in results/releases.json: run `smoke_c28.py local` first")
        return 1
    version = rel[-1]["version"]
    print(f"6. CI on {sha[:7]} ({repo})", flush=True)
    main_run = wait_run(repo, "CI", sha, "main")

    print(f"7. a branch with a broken rule: {DEMO_BRANCH}", flush=True)
    try:
        demo_sha = push_broken_branch(root)
        demo_run = wait_run(repo, "CI", demo_sha, DEMO_BRANCH)
        demo_failed = failed_steps(repo, demo_run)
    finally:
        delete_branch(root)
    print(f"   failed steps: {demo_failed}; branch deleted", flush=True)

    print(f"8. release {version}", flush=True)
    if not git(root, "tag", "--list", version):
        git(root, "tag", "-a", version, "-m", f"Release {version} (C28; gate in releases.json)")
    git(root, "push", "-q", "origin", version)
    rel_run = wait_run(repo, "Release", sha, version)
    rel_steps = failed_steps(repo, rel_run)
    owner = repo.split("/")[0].lower()
    out = {
        "repo": repo, "commit": sha,
        "ci_main": {"run": main_run["html_url"], "conclusion": main_run["conclusion"]},
        "ci_broken_rule": {"branch": DEMO_BRANCH, "commit": demo_sha,
                           "run": demo_run["html_url"], "conclusion": demo_run["conclusion"],
                           "failed_steps": demo_failed},
        "release": {"tag": version, "run": rel_run["html_url"],
                    "conclusion": rel_run["conclusion"], "failed_steps": rel_steps,
                    "image": f"ghcr.io/{owner}/receipt-vlm-api:{version}"},
    }  # fmt: skip
    checks = {
        "ci_passes_on_main": main_run["conclusion"] == "success",
        "broken_rule_fails_ci_at_replay": demo_run["conclusion"] == "failure"
        and demo_failed == ["Replay test"],
        "release_image_pushed": rel_run["conclusion"] == "success",
    }
    out["checks"] = checks
    (res / "c28" / "ci.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n==== C28 CI ====")
    print(f"  main: {main_run['conclusion']}  {main_run['html_url']}")
    print(f"  broken rule: {demo_run['conclusion']} at {demo_failed}  {demo_run['html_url']}")
    print(f"  release {version}: {rel_run['conclusion']}  image {out['release']['image']}")
    print(f"  checks: {checks}")
    ok = all(checks.values())
    print("C28 CI PASSED" if ok else "C28 CI FAILED")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("local", "ci"))
    args = ap.parse_args(argv)
    cfg = load_config()
    root, res = cfg.resolve("."), cfg.resolve(cfg.paths.results_dir)
    (res / "c28").mkdir(parents=True, exist_ok=True)
    return (cmd_local if args.step == "local" else cmd_ci)(cfg, root, res)


if __name__ == "__main__":
    sys.exit(main())
