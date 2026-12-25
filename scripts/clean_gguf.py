"""Free the disk C24 used (Mac).

    python scripts/clean_gguf.py            # list what would go, delete nothing
    python scripts/clean_gguf.py --yes      # after C24: keep only what C27 needs
    python scripts/clean_gguf.py --all --yes  # after C27: everything C24 put under data/

After C24 (default): deletes the downloaded release (data/merged/, re-downloadable from
Hugging Face), the converter's virtualenv (data/tools/gguf-env/) and every GGUF except the
one results/c24/summary.json chose, keeping its vision projector and the llama.cpp build
for the Space in C27. ``--all``: removes data/merged/, data/gguf/ and data/tools/ - for
after C27 has uploaded the chosen GGUF to Hugging Face. Results in results/c24/ stay.
Everything removed can be rebuilt with setup_gguf_env.sh and smoke_c24.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config
    from rvlm.deploy import gguf

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="also the chosen GGUF and llama.cpp")
    ap.add_argument("--yes", action="store_true", help="delete (otherwise only list)")
    args = ap.parse_args(argv)

    cfg = load_config()
    data = cfg.resolve(cfg.paths.data_dir)
    keep = None
    if not args.all:
        summary = cfg.resolve(cfg.paths.results_dir) / "c24" / "summary.json"
        if not summary.exists():
            print(f"{summary} not found: run scripts/smoke_c24.py first, or pass --all.")
            return 1
        name = json.loads(summary.read_text())["space_gguf"]
        keep = name.removeprefix(f"{gguf.STEM}-").removesuffix(".gguf")
        print(f"keeping {name} + {gguf.MMPROJ} + the llama.cpp build for C27")

    paths = gguf.cleanup_paths(data, keep)
    if not paths:
        print("nothing to delete")
        return 0
    total = 0.0
    for p in paths:
        gb = gguf.size_gb(p)
        total += gb
        print(f"  {gb:6.2f} GB  {p}")
    if not args.yes:
        print(f"{total:.2f} GB would be freed; run again with --yes to delete")
        return 0
    for p in paths:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    print(f"freed {total:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
