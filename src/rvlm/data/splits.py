"""Frozen splits: receipt IDs per split, with content fingerprints, committed to git.

The fingerprint covers the image bytes and the canonical label, so a silent change
upstream (a relabelled receipt, a re-encoded image) or in our canonicalisation is
caught the next time the splits are verified, instead of quietly moving the numbers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

FORMAT_VERSION = 1


def fingerprint(image_bytes: bytes, label: dict) -> str:
    h = hashlib.sha256()
    h.update(hashlib.sha256(image_bytes).digest())
    h.update(json.dumps(label, sort_keys=False, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()[:16]


def build(dataset: str, revision: str, records) -> dict:
    """records: iterable with receipt_id, split, image_bytes, label."""
    splits: dict[str, dict[str, str]] = {}
    for r in records:
        splits.setdefault(r.split, {})[r.receipt_id] = fingerprint(r.image_bytes, r.label)
    return {
        "format_version": FORMAT_VERSION,
        "dataset": dataset,
        "revision": revision,
        "counts": {s: len(v) for s, v in splits.items()},
        "splits": splits,
    }


def write(frozen: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def diff(frozen: dict, current: dict) -> list[str]:
    """Human-readable differences; empty means the data matches the frozen splits."""
    problems = []
    for key in ("dataset", "revision"):
        if frozen[key] != current[key]:
            problems.append(f"{key}: frozen {frozen[key]!r} vs current {current[key]!r}")
    for split in sorted(set(frozen["splits"]) | set(current["splits"])):
        a, b = frozen["splits"].get(split, {}), current["splits"].get(split, {})
        if set(a) != set(b):
            problems.append(f"{split}: ids differ ({len(set(a) ^ set(b))} not in both)")
        changed = [i for i in set(a) & set(b) if a[i] != b[i]]
        if changed:
            problems.append(f"{split}: {len(changed)} receipts changed, e.g. {sorted(changed)[:3]}")
    return problems
