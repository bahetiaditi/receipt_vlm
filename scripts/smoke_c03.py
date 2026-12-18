"""C3 smoke (Mac): download CORD v2, canonicalise, freeze splits, run the EDA.

Run from the repo root (needs internet, ~2.3 GB download the first time, no GPU):
    python scripts/smoke_c03.py
    python scripts/smoke_c03.py --refreeze "reason"   # rewrite splits/cord.json, logged
It writes two files that are committed with C3:
    splits/cord.json        frozen ids + fingerprints (first run writes; later runs verify)
    results/c03/eda.json    every number REFERENCE Section 4 will quote
Paste back everything it prints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rvlm.config import load_config
from rvlm.data import cord, eda, splits

EXPECTED = {"train": 800, "validation": 100, "test": 100}


def _records(paths: dict[str, list[Path]]):
    for split in cord.SPLITS:
        yield from cord.iter_split(split, paths[split])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", metavar="REASON", help="overwrite splits/cord.json")
    args = ap.parse_args()
    cfg = load_config()
    c = cfg.data.cord
    revision = cord.resolve_revision(c.hf_id, c.revision)
    pinned = c.revision is not None
    print(f"dataset {c.hf_id} @ {revision} ({'pinned' if pinned else 'resolved from main'})")

    cache = cfg.resolve(cfg.paths.data_dir) / "hf_cache"
    paths = cord.download(c.hf_id, revision, cache)
    for s, ps in paths.items():
        mb = sum(p.stat().st_size for p in ps) / 1e6
        print(f"  {s:<10} {len(ps)} parquet file(s), {mb:.0f} MB")

    # Splits: write on the first run, verify on every later run.
    current = splits.build(c.hf_id, revision, _records(paths))
    print(f"counts: {current['counts']}")
    split_path = cfg.resolve(c.splits_file)
    if split_path.exists() and not args.refreeze:
        problems = splits.diff(splits.read(split_path), current)
        print("splits: verified against", c.splits_file if not problems else problems)
    else:
        if args.refreeze:
            old = splits.read(split_path) if split_path.exists() else None
            print(f"splits: REFREEZE ({args.refreeze}); differences from the old file:",
                  splits.diff(old, current) if old else "no old file")  # fmt: skip
            current["refrozen_because"] = args.refreeze
        splits.write(current, split_path)
        problems = []
        print(f"splits: WROTE {c.splits_file} (commit it)")

    report = eda.compute(
        _records(paths),
        cfg.vision.spec(cfg.vision.default_max_pixels),  # native processor cap, not ours
        coverage_q=cfg.vision.sweep_coverage_quantile,
        span=cfg.vision.sweep_span,
        ceiling_tokens=cfg.vision.sweep_max_tokens,
        tolerances=tuple(cfg.rules.audit_tolerances),
    )
    report["dataset"] = {"hf_id": c.hf_id, "revision": revision}
    out = cfg.resolve(cfg.paths.results_dir) / "c03" / "eda.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"eda: wrote {out.relative_to(cfg.resolve('.'))}")

    first = next(cord.iter_split("train", paths["train"]))
    print(f"\nsample {first.receipt_id} (image {first.image_size()}), repairs {first.repairs}:")
    print(json.dumps(first.label, indent=1, ensure_ascii=False))

    print("\n==== EDA summary (full numbers in results/c03/eda.json) ====")
    print(json.dumps({k: report[k] for k in ("by_split", "canonicalize_errors", "repairs")},
                     indent=1, ensure_ascii=False))  # fmt: skip
    for rid in ("cord_train_0692",):
        rec = next((r for r in _records(paths) if r.receipt_id == rid), None)
        if rec is not None:
            print(f"{rid}: error={rec.error} repairs={[(x.kind, x.path) for x in rec.repairs]}")
            print(json.dumps(rec.label, indent=1, ensure_ascii=False))
    print("fields (share of receipts):",
          {k: v["share"] for k, v in report["fields"].items()})  # fmt: skip
    print("items:", json.dumps(report["items"], indent=1))
    print("amounts:", json.dumps(report["amounts"], indent=1))
    print("images:", json.dumps(report["images"], indent=1))
    print("gold rule audit:", json.dumps(report["gold_rule_audit"], indent=1))
    if not pinned:
        print(f"\nACTION: pin data.cord.revision = {revision} (done in the next commit)")
    rule_rates = {k: v["fail_rate_by_tolerance"] for k, v in report["gold_rule_audit"].items()}
    print("gold-rule fail rate by relative tolerance:", json.dumps(rule_rates, indent=1))

    ok = current["counts"] == EXPECTED and not problems and not report["canonicalize_errors"]
    print("C3 SMOKE PASSED" if ok else "C3 SMOKE FAILED: see counts, split problems or errors")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
