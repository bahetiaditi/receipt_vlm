"""CORD v2 loader: Hugging Face parquet files -> canonical receipts.

We read the dataset's parquet files directly with pyarrow instead of using the
`datasets` library: it is one fewer heavy dependency, and it makes the exact files
(and the dataset commit they came from) explicit, which the frozen splits rely on.

Each parquet row has an ``image`` struct (``bytes``, ``path``) and a ``ground_truth``
JSON string holding ``gt_parse`` and ``meta``. If the layout ever differs, the loader
fails with the columns it found rather than guessing.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from rvlm.data.schema import Repair, SchemaError, canonicalize

SPLITS = ("train", "validation", "test")
REPO_TYPE = "dataset"


@dataclass
class CordRecord:
    receipt_id: str  # "cord_<split>_<row index>", stable because files are pinned
    split: str
    label: dict  # canonical
    repairs: list[Repair]
    meta: dict
    image_bytes: bytes = field(repr=False)
    error: str | None = None  # canonicalisation failure; label is {} when set
    raw_gt: str = field(default="", repr=False)  # the parquet ground_truth string, unchanged

    def image(self) -> Image.Image:
        img = Image.open(io.BytesIO(self.image_bytes))
        img.load()
        return img

    def image_size(self) -> tuple[int, int]:
        """(height, width) read from the header only, without decoding pixels."""
        with Image.open(io.BytesIO(self.image_bytes)) as img:
            return img.height, img.width


def resolve_revision(repo_id: str, revision: str | None) -> str:
    """Dataset commit SHA to pin. Network call; returns the given SHA unchanged."""
    if revision:
        return revision
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo_id).sha


def parquet_files_by_split(files: list[str]) -> dict[str, list[str]]:
    """Group repo files like "data/train-00000-of-00004.parquet" by split."""
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for f in sorted(files):
        if not f.endswith(".parquet"):
            continue
        name = f.rsplit("/", 1)[-1]
        for s in SPLITS:
            if name.startswith(f"{s}-") or name.startswith(f"{s}."):
                out[s].append(f)
    missing = [s for s, v in out.items() if not v]
    if missing:
        raise FileNotFoundError(f"no parquet files for splits {missing}; repo files: {files}")
    return out


def download(repo_id: str, revision: str, cache_dir: Path,
             splits: tuple[str, ...] = SPLITS) -> dict[str, list[Path]]:  # fmt: skip
    """Download the pinned parquet files; returns local paths per split.

    ``splits`` limits the download (Kaggle runs that only need validation fetch 242 MB
    instead of 2.3 GB)."""
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(repo_id, repo_type=REPO_TYPE, revision=revision)
    by_split = {s: v for s, v in parquet_files_by_split(files).items() if s in splits}
    return {
        s: [
            Path(hf_hub_download(repo_id, f, repo_type=REPO_TYPE, revision=revision,
                                 cache_dir=cache_dir))
            for f in fs
        ]
        for s, fs in by_split.items()
    }  # fmt: skip


def read_parquet_rows(paths: list[Path]) -> Iterator[tuple[bytes, str]]:
    """Yield (image bytes, ground_truth JSON string) from parquet files, in order."""
    import pyarrow.parquet as pq

    for path in paths:
        table = pq.read_table(path)
        cols = set(table.column_names)
        if not {"image", "ground_truth"} <= cols:
            raise ValueError(f"{path.name}: expected image and ground_truth, got {sorted(cols)}")
        for img, gt in zip(table.column("image").to_pylist(),
                           table.column("ground_truth").to_pylist(), strict=True):  # fmt: skip
            data = img["bytes"] if isinstance(img, dict) else img
            if not data:
                raise ValueError(f"{path.name}: image without bytes")
            yield data, gt


def iter_split(split: str, paths: list[Path]) -> Iterator[CordRecord]:
    for idx, (img_bytes, gt_json) in enumerate(read_parquet_rows(paths)):
        gt = json.loads(gt_json)
        rid = f"cord_{split}_{idx:04d}"
        try:
            label, repairs = canonicalize(gt["gt_parse"])
            error = None
        except SchemaError as exc:
            # Keep going so one odd label shows up in the EDA instead of stopping the run.
            label, repairs, error = {}, [], str(exc)
        yield CordRecord(rid, split, label, repairs, gt.get("meta", {}), img_bytes, error, gt_json)
