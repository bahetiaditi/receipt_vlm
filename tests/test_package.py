import tomllib

import rvlm
from rvlm.config import REPO_ROOT


def test_version_matches_pyproject():
    meta = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["project"]["version"] == rvlm.__version__


def test_editable_install_points_at_this_repo():
    # Config paths resolve from REPO_ROOT, which assumes `pip install -e .`.
    assert (REPO_ROOT / "configs" / "config.yaml").is_file()
