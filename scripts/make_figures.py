"""C29: the figures and case studies for the write-up, into results/figures.

    pip install -r requirements-figures.txt      (once; matplotlib)
    python scripts/make_figures.py [--charts-only]

Six charts from committed results (claims 1 to 4, the load test, the data curve) and four
case studies from the CORD test set (a clean receipt, a TOON win, a wrong total the checks
caught, a wrong receipt they missed), each with a caption in results/figures/README.md.
Case receipts are chosen by fixed rules from committed outputs (rvlm.eval.figures); their
photos and labels come from CORD test at the pinned revision (downloaded if missing). As a
check, each case is scored again and must match the committed score.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config
    from rvlm.eval import figures

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--charts-only", action="store_true", help="no CORD download, no cases")
    args = ap.parse_args(argv)
    cfg = load_config()
    root, res = cfg.resolve("."), cfg.resolve(cfg.paths.results_dir)
    out = res / "figures"
    made = figures.make_charts(res, root, out)
    for p in made:
        print(f"  {p.name}")
    cases, ok = {}, True
    if not args.charts_only:
        from rvlm.data import cord

        c = cfg.data.cord
        paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                              splits=("test",))  # fmt: skip
        records = {r.receipt_id: r for r in cord.iter_split("test", paths["test"])}
        cases = figures.make_cases(res, root, out, records)
        for name, c in cases.items():
            committed = figures._rows(res, c["run"])[c["id"]]["f1"]
            same = abs(c["f1_rescored"] - committed) < 1e-3
            ok &= same
            print(f"  {name}: {c['id']} ({c['run']}) F1 {c['f1_rescored']:.4f}, committed "
                  f"{committed:.4f}{'' if same else '  MISMATCH'}")  # fmt: skip
        (out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    caps = figures.captions(res, root, cases)
    (out / "README.md").write_text(figures.readme(caps))
    print(f"{len(made)} charts, {len(cases)} case studies, captions in {out / 'README.md'}")
    print("C29 FIGURES OK" if ok else "C29 FIGURES: a case score differs from the committed one")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
