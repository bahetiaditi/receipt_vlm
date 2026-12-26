"""C30: publish MODEL_CARD.md as the model repository's README on the Hugging Face Hub.

    python scripts/push_model_card.py [--dry-run]

Refuses if the card's generated tables are out of date (scripts/write_docs.py --check).
Changing the README adds a commit to the model repository; the Space and the API load the
weights at a pinned revision, so they are not affected.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import HfApi, get_token

    from rvlm.config import load_config
    from rvlm.eval import docs

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    root, res = cfg.resolve("."), cfg.resolve(cfg.paths.results_dir)
    card = (root / "MODEL_CARD.md").read_text()
    if docs.fill(card, res, root) != card:
        print("MODEL_CARD.md is out of date: run python scripts/write_docs.py first")
        return 1
    repo = cfg.deploy.hf_repo
    print(f"{repo}: README.md <- MODEL_CARD.md ({len(card)} characters)")
    if args.dry_run:
        print("dry run: nothing uploaded")
        return 0
    token = get_token()
    if not token:
        print("No Hugging Face token: run `hf auth login` first")
        return 1
    info = HfApi(token=token).upload_file(
        path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo,
        repo_type="model", commit_message="Model card: test results (C30)")  # fmt: skip
    print(f"uploaded: {getattr(info, 'commit_url', info)}")
    print("MODEL CARD PUBLISHED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
