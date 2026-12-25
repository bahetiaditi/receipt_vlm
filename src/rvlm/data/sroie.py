"""SROIE (ICDAR 2019, Task 3): scanned receipts with four key fields.

Source: the Kaggle mirror urbikn/sroie-datasetv2 (config ``data.sroie``), which regroups
the original competition files. Its folder layout could not be checked before C18.2, so
the loader does not assume one: under each root it pairs every receipt image with a text
file of the same stem whose content is the Task 3 key JSON
(``{"company": ..., "date": ..., "address": ..., "total": ...}``), and takes the split from
a ``train``/``test`` folder name on the path. OCR box files share the stem too, but are
not JSON with those keys, so they are skipped. ``discover`` reports what it found.

Labels use the project's dict-group shape, ``{"sroie": {field: value}}``, so the scorer,
TED, the run reports and the bootstrap work unchanged; the model reads and writes the
flat object (``rvlm.formats.codecs.SroieJsonCodec``).

SROIE has no validation split: ``load`` carves ``val_fraction`` of train with a fixed
seed, after sorting by id, so the carve does not depend on file-system order.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

GROUP = "sroie"
FIELDS = ("company", "date", "address", "total")
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
LABEL_EXT = {".txt", ".json"}
_PAIR = re.compile(r'"(company|date|address|total)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def parse_entities(text: str) -> dict[str, str] | None:
    """Task 3 key file -> {field: value} for the four fields; None if it is not one."""
    try:
        obj = json.loads(text, strict=False)  # strict=False: raw newlines inside values
    except json.JSONDecodeError:
        # A few original files are not valid JSON (a trailing comma); their pairs are
        # still regular.
        obj = {k: json.loads(f'"{v}"', strict=False) for k, v in _PAIR.findall(text)}
    if not isinstance(obj, dict) or not any(k in obj for k in FIELDS):
        return None
    out = {}
    for k in FIELDS:
        v = obj.get(k)
        if v is None:
            continue
        v = re.sub(r"\s+", " ", str(v)).strip()
        if v:
            out[k] = v
    return out


def to_label(entities: dict[str, str]) -> dict:
    return {GROUP: {k: entities[k] for k in FIELDS if k in entities}}


def _split_of(path: Path) -> str | None:
    parts = {p.lower() for p in path.parts}
    if parts & {"train", "training", "train_data", "trainset"}:
        return "train"
    if parts & {"test", "testing", "test_data", "testset"}:
        return "test"
    return None


@dataclass
class SroieRecord:
    receipt_id: str
    split: str
    image_path: Path
    label: dict
    label_path: Path
    error: str | None = None

    def image(self):
        from PIL import Image, ImageOps

        with Image.open(self.image_path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(hashlib.sha256(self.image_path.read_bytes()).digest())
        h.update(self.label_path.read_bytes())
        return h.hexdigest()[:16]


@dataclass
class Discovery:
    records: dict[str, list[SroieRecord]]
    images_without_label: list[str] = field(default_factory=list)
    labels_without_image: int = 0
    no_split: list[str] = field(default_factory=list)
    duplicate_stems: list[str] = field(default_factory=list)
    roots: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        cov = {s: dict(Counter(k for r in recs for k in r.label[GROUP]))
               for s, recs in self.records.items()}  # fmt: skip
        return {"roots": self.roots, "counts": {s: len(v) for s, v in self.records.items()},
                "field_coverage": cov, "images_without_label": len(self.images_without_label),
                "labels_without_image": self.labels_without_image,
                "no_split": len(self.no_split), "duplicate_stems": self.duplicate_stems[:20],
                "examples_unmatched": self.images_without_label[:5]}  # fmt: skip


def find_roots(base: Path, glob: str) -> list[Path]:
    """Folders directly under ``base`` (e.g. /kaggle/input, and one level of owner
    folders below it) whose name matches ``glob``."""
    if not base.exists():
        return []
    found = sorted(p for p in base.glob(glob) if p.is_dir())
    for depth in ("*/" + glob, "*/*/" + glob):
        found += sorted(p for p in base.glob(depth) if p.is_dir())
    seen, out = set(), []
    for p in found:
        if not any(str(p).startswith(str(q) + "/") for q in out) and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def discover(roots: list[Path]) -> Discovery:
    images: dict[tuple[str, str], Path] = {}
    labels: dict[tuple[str, str], tuple[Path, dict]] = {}
    no_split, dupes = [], []
    for root in roots:
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if ext not in IMAGE_EXT and ext not in LABEL_EXT:
                continue
            split = _split_of(p.relative_to(root))
            if split is None:
                no_split.append(str(p))
                continue
            key = (split, p.stem)
            if ext in IMAGE_EXT:
                if key in images:
                    dupes.append(f"{split}/{p.stem}")
                images[key] = p
            else:
                try:
                    ents = parse_entities(p.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    continue
                if ents is not None:
                    labels[key] = (p, ents)
    records: dict[str, list[SroieRecord]] = {"train": [], "test": []}
    unmatched = []
    for key in sorted(images):
        split, stem = key
        if key not in labels:
            unmatched.append(f"{split}/{stem}")
            continue
        lp, ents = labels[key]
        records[split].append(SroieRecord(f"sroie_{split}_{stem}", split, images[key],
                                          to_label(ents), lp))  # fmt: skip
    orphan = sum(k not in images for k in labels)
    return Discovery(records, unmatched, orphan, no_split, dupes, [str(r) for r in roots])


def carve_validation(train: list[SroieRecord], fraction: float, seed: int):
    order = sorted(train, key=lambda r: r.receipt_id)
    random.Random(seed).shuffle(order)
    n_val = round(fraction * len(order))
    val = sorted(order[:n_val], key=lambda r: r.receipt_id)
    rest = sorted(order[n_val:], key=lambda r: r.receipt_id)
    for r in val:
        r.split = "validation"
        r.receipt_id = r.receipt_id.replace("sroie_train_", "sroie_validation_", 1)
    return rest, val


def load(roots: list[Path], fraction: float, seed: int) -> tuple[dict, Discovery]:
    d = discover(roots)
    train, val = carve_validation(d.records["train"], fraction, seed)
    return {"train": train, "validation": val, "test": d.records["test"]}, d


def splits_file(splits: dict, source: str, fraction: float, seed: int) -> dict:
    return {"format_version": 1, "dataset": source, "val_fraction": fraction,
            "split_seed": seed, "counts": {s: len(v) for s, v in splits.items()},
            "splits": {s: {r.receipt_id: r.fingerprint() for r in v}
                       for s, v in splits.items()}}  # fmt: skip
