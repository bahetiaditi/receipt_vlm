"""C30: the write-up, README and model card stay true to the committed results."""

from __future__ import annotations

import importlib.util
import json
import re
import types

from rvlm.config import REPO_ROOT
from rvlm.eval import docs

RES = REPO_ROOT / "results"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_documents_match_the_results():
    """What `write_docs.py --check` checks: no generated table is stale."""
    for name in docs.DOCS:
        text = (REPO_ROOT / name).read_text()
        assert docs.block_names(text), name
        assert docs.fill(text, RES, REPO_ROOT) == text, f"{name} is stale: run write_docs.py"
    assert _script("write_docs").main(["--check"]) == 0


def test_fill_replaces_only_between_markers():
    text = "a 0.1\n<!-- generated:claims -->\nold\n<!-- /generated:claims -->\nb 0.2\n"
    out = docs.fill(text, RES, REPO_ROOT)
    assert out.startswith("a 0.1\n<!-- generated:claims -->\n| Claim") and out.endswith(
        "<!-- /generated:claims -->\nb 0.2\n")  # fmt: skip
    assert docs.fill(out, RES, REPO_ROOT) == out


def test_tables_quote_the_verdicts():
    v = json.loads((RES / "c21" / "verdicts.json").read_text())
    claims = docs.claims_table(RES)
    for k in ("claim1", "claim2a", "claim2b", "claim3", "claim4"):
        assert f"**{v[k]['verdict']}**" in claims
    assert f"{v['f_json']['f1_seed_averaged']:.3f}" in docs.results_table(RES)
    assert "2.40" in docs.deployment_table(RES) and "Q8_0" in docs.deployment_table(RES)


def test_release_block(tmp_path, monkeypatch):
    from rvlm.eval import golden

    monkeypatch.setattr(golden, "RELEASES", tmp_path / "releases.json")
    assert "No release recorded yet" in docs.release_block(REPO_ROOT)
    golden.record_release(tmp_path / "releases.json", "v1.0.0",
                          {"n": 50, "f1": 0.9, "exact": 0.6, "statuses": {}}, "m", "space:u/s",
                          "abc", golden.gate(0.9, []))  # fmt: skip
    assert "| v1.0.0 |" in docs.release_block(REPO_ROOT) and "0.900" in docs.release_block(
        REPO_ROOT
    )


def test_readme_states_the_four_claims_and_links():
    readme = (REPO_ROOT / "README.md").read_text()
    assert len(re.findall(r"^\d\. \*\*", readme, re.M)) == 4  # the four questions
    for link in (docs.SPACE, docs.VIDEO, docs.MODEL, "docs/WRITEUP.md", "actions/workflows/ci.yml"):
        assert link in readme, link


def test_every_figure_a_document_shows_exists():
    for name in docs.DOCS:
        path = REPO_ROOT / name
        for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", path.read_text()):
            assert target.startswith("http") or (path.parent / target).resolve().exists(), (
                name, target)  # fmt: skip


def test_model_card_is_a_hub_card_and_says_nothing_about_cpu_hosting():
    card = (REPO_ROOT / "MODEL_CARD.md").read_text()
    front = card.split("---")[1]
    assert "license: apache-2.0" in front and "base_model: Qwen/Qwen3-VL-2B-Instruct" in front
    assert "pending" not in card and "paid plan" not in card


def test_push_model_card(monkeypatch, capsys):
    push = _script("push_model_card")
    assert push.main(["--dry-run"]) == 0 and "nothing uploaded" in capsys.readouterr().out
    calls = []
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "tok")

    def upload_file(**k):
        calls.append(k)
        return types.SimpleNamespace(commit_url="u")

    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda token=None: types.SimpleNamespace(upload_file=upload_file)
    )
    assert push.main([]) == 0
    assert calls[0]["path_in_repo"] == "README.md" and calls[0]["repo_type"] == "model"
    assert calls[0]["path_or_fileobj"] == (REPO_ROOT / "MODEL_CARD.md").read_bytes()


def test_push_refuses_a_stale_card(tmp_path, monkeypatch):
    from rvlm.config import load_config

    real = load_config()
    (tmp_path / "MODEL_CARD.md").write_text(
        "x\n<!-- generated:results -->\nstale\n<!-- /generated:results -->\n"
    )
    cfg = types.SimpleNamespace(
        paths=real.paths, deploy=real.deploy, resolve=lambda p: tmp_path if p == "." else RES
    )
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    assert _script("push_model_card").main(["--dry-run"]) == 1


def test_public_files_read_as_project_documentation():
    """The repository is public: no file talks about job hunting."""
    import subprocess

    try:
        files = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True,
                               text=True, check=True).stdout.split()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        files = [str(p.relative_to(REPO_ROOT)) for p in REPO_ROOT.rglob("*.md")]
    words = ("inter" + "view", "res" + "ume bullet", "res" + "ume link")
    for name in files:
        path = REPO_ROOT / name
        if path.suffix not in {".md", ".py", ".txt", ".yaml", ".yml", ".ipynb", ".toml"}:
            continue
        text = path.read_text(errors="ignore").lower()
        assert not [w for w in words if w in text], name
