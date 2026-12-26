"""C30: rewrite the generated tables in README.md, docs/WRITEUP.md and MODEL_CARD.md.

    python scripts/write_docs.py            # rewrite the blocks from results/
    python scripts/write_docs.py --check    # exit 1 if any document is out of date

Only the text between `<!-- generated:NAME -->` and `<!-- /generated:NAME -->` changes
(rvlm.eval.docs); everything else is written by hand. Run it after any change to the
results, such as a new release in results/releases.json.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config
    from rvlm.eval import docs

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    root, res = cfg.resolve("."), cfg.resolve(cfg.paths.results_dir)
    stale = []
    for name in docs.DOCS:
        path = root / name
        text = path.read_text()
        new = docs.fill(text, res, root)
        blocks = docs.block_names(text)
        if new != text:
            stale.append(name)
            if not args.check:
                path.write_text(new)
        print(f"  {name}: {len(blocks)} blocks ({', '.join(blocks)})"
              f"{' - out of date' if new != text else ''}")  # fmt: skip
    if args.check and stale:
        print(f"DOCS OUT OF DATE: {', '.join(stale)}; run python scripts/write_docs.py")
        return 1
    print("DOCS UP TO DATE" if args.check else f"DOCS WRITTEN ({len(stale)} changed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
