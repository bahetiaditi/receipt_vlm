"""Frozen splits: receipt IDs per split, with content fingerprints, committed to git.

The fingerprint covers the image bytes and the dataset's *raw* ground-truth string, so
a silent change upstream (a relabelled receipt, a re-encoded image) is caught the next
time the splits are verified. It deliberately does not cover our canonical label:
improving canonicalisation is a code change, tracked by tests and git, and must not
look like the data changed (C3.1 learned this when a schema fix would have "changed"
a frozen receipt).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

FORMAT_VERSION = 2  # v1 (C3) fingerprinted the canonical label; v2 the raw ground truth


def fingerprint(image_bytes: bytes, raw_ground_truth: str) -> str:
    h = hashlib.sha256()
    h.update(hashlib.sha256(image_bytes).digest())
    h.update(raw_ground_truth.encode("utf-8"))
    return h.hexdigest()[:16]


def build(dataset: str, revision: str, records) -> dict:
    """records: iterable with receipt_id, split, image_bytes, raw_gt."""
    splits: dict[str, dict[str, str]] = {}
    for r in records:
        if not r.raw_gt:
            raise ValueError(f"{r.receipt_id}: no raw ground truth to fingerprint")
        splits.setdefault(r.split, {})[r.receipt_id] = fingerprint(r.image_bytes, r.raw_gt)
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
    if frozen.get("format_version") != current.get("format_version"):
        return [f"format_version: frozen {frozen.get('format_version')} vs current "
                f"{current.get('format_version')} (refreeze needed)"]  # fmt: skip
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
