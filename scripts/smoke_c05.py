"""C5 smoke (Mac): JSON vs TOON on real CORD labels, counted with Qwen's tokenizer.

Uses the cached CORD files and downloads only Qwen3-VL-2B's tokenizer.json (~11 MB):
    python scripts/smoke_c05.py
1. Every codec variant must round-trip all 1,000 canonical labels exactly.
2. Token counts per receipt for minified JSON (the baseline), pretty JSON (reference
   only) and six TOON variants (3 delimiters x list/pad).
3. The TOON variant used from now on is the one with the fewest tokens on the TRAIN
   split; validation and test numbers are printed for information only.
Writes results/c05/format_stats.json. Paste back everything it prints.
"""

from __future__ import annotations

import json
import sys
from statistics import mean, median

import numpy as np

from rvlm.config import load_config
from rvlm.data import cord
from rvlm.formats.codecs import DELIMITERS, JsonCodec, ToonCodec
from rvlm.formats.tokens import count_tokens, load_tokenizer

BUCKETS = [(1, 1), (2, 3), (4, 6), (7, 99)]


class PrettyJson(JsonCodec):
    name = "json-pretty (reference only)"

    def encode(self, label):
        return json.dumps(label, ensure_ascii=False, indent=1)


def summary(values):
    return {"mean": round(mean(values), 1), "median": median(values),
            "p90": float(np.percentile(values, 90)), "total": int(sum(values))}  # fmt: skip


def main() -> int:
    cfg = load_config()
    c = cfg.data.cord
    cache = cfg.resolve(cfg.paths.data_dir) / "hf_cache"
    paths = cord.download(c.hf_id, c.revision, cache)
    records = [r for s in cord.SPLITS for r in cord.iter_split(s, paths[s])]
    dropped = ("empty_leaf_dropped", "null_leaf_dropped", "empty_item_dropped")
    new_repairs = sum(1 for r in records for x in r.repairs if x.kind in dropped)
    print(
        f"{len(records)} receipts; empty/null leaves or items dropped by C5's canonicalisation: "
        f"{new_repairs}"
    )

    from huggingface_hub import HfApi

    model_sha = HfApi().model_info(cfg.model.base_id).sha
    tok = load_tokenizer(cfg.model.base_id, cache, revision=model_sha)
    print(f"tokenizer: {cfg.model.base_id} @ {model_sha[:8]}")

    toon = [ToonCodec(d, n) for d in DELIMITERS for n in ("list", "pad")]
    codecs = [JsonCodec(), PrettyJson(), *toon]

    # 1. Round trips.
    failures = {}
    for codec in codecs:
        bad = [r.receipt_id for r in records if codec.decode(codec.encode(r.label)).receipt
               != r.label]  # fmt: skip
        failures[codec.name] = bad
        print(
            f"round trip {codec.name:<28} {len(records) - len(bad)}/{len(records)} exact"
            + (f"  FAILED e.g. {bad[:3]}" if bad else "")
        )

    # 2. Token counts.
    counts = {codec.name: {r.receipt_id: count_tokens(tok, codec.encode(r.label)) for r in records}
              for codec in codecs}  # fmt: skip
    split_ids = {s: [r.receipt_id for r in records if r.split == s] for s in cord.SPLITS}
    n_items = {r.receipt_id: len(r.label.get("menu", [])) for r in records}
    tabular = {cd.name: sum(1 for r in records if "menu[" in (t := cd.encode(r.label))
                            and "]{" in t.split("\n", 1)[0]) for cd in toon}  # fmt: skip

    base = counts["json"]
    stats = {}
    for name, cnt in counts.items():
        row = {}
        for split, ids in split_ids.items():
            vals = [cnt[i] for i in ids]
            saving = 1 - sum(vals) / sum(base[i] for i in ids)
            row[split] = summary(vals) | {"saving_vs_json": round(saving, 4)}
        row["train_saving_by_items"] = {}
        for lo, hi in BUCKETS:
            ids = [i for i in split_ids["train"] if lo <= n_items[i] <= hi]
            if ids:
                row["train_saving_by_items"][f"{lo}-{hi}"] = {
                    "receipts": len(ids),
                    "saving": round(1 - sum(cnt[i] for i in ids) / sum(base[i] for i in ids), 4),
                }
        stats[name] = row

    print("\noutput tokens on TRAIN (mean / median / p90) and saving vs minified JSON:")
    for name, row in stats.items():
        t = row["train"]
        extra = f" | menu as table: {tabular[name]}/1000" if name in tabular else ""
        print(
            f"  {name:<28} {t['mean']:>6} / {t['median']:>5} / {t['p90']:>6}  "
            f"saving {100 * t['saving_vs_json']:5.1f}%{extra}"
        )

    best = min(toon, key=lambda cd: stats[cd.name]["train"]["total"])
    ranked = sorted(toon, key=lambda cd: stats[cd.name]["train"]["total"])
    print(
        f"\nDECISION (train only): {best.name}; runner-up {ranked[1].name} "
        f"(+{stats[ranked[1].name]['train']['total'] - stats[best.name]['train']['total']} "
        "tokens over the train split)"
    )
    print("saving by items per receipt (train):",
          json.dumps(stats[best.name]["train_saving_by_items"]))  # fmt: skip
    for split in ("validation", "test"):
        print(
            f"  {split}: {best.name} saves {100 * stats[best.name][split]['saving_vs_json']:.1f}%"
        )

    example = next(r for r in records if r.split == "train" and 3 <= n_items[r.receipt_id] <= 4)
    print(
        f"\nexample {example.receipt_id}:\n--- json ({counts['json'][example.receipt_id]} tokens)"
    )
    print(JsonCodec().encode(example.label))
    print(f"--- {best.name} ({counts[best.name][example.receipt_id]} tokens)")
    print(best.encode(example.label))

    out = cfg.resolve(cfg.paths.results_dir) / "c05" / "format_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "dataset_revision": c.revision, "tokenizer": f"{cfg.model.base_id}@{model_sha}",
        "round_trip_failures": failures, "menu_as_table": tabular, "stats": stats,
        "decision": {"delimiter": best.delimiter, "nonuniform": best.nonuniform,
                     "chosen_on": "train total output tokens"},
    }, indent=1) + "\n")  # fmt: skip
    ok = not any(failures.values())
    print(
        f"\nACTION: pin formats.toon_delimiter={best.delimiter}, "
        f"formats.toon_nonuniform={best.nonuniform} (next commit)"
    )
    print("C5 SMOKE PASSED" if ok else "C5 SMOKE FAILED: round-trip failures")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
