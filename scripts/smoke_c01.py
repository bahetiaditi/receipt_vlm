"""C1 smoke: environment, config, and synthetic fixtures end to end.

Run from the repo root after `pip install -e ".[dev]"`:
    python scripts/smoke_c01.py
Paste the full output back.
"""

from __future__ import annotations

import platform
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import rvlm
from rvlm.config import load_config, require
from rvlm.testing.synthetic import make_receipt, write_fixture_set


def main() -> None:
    print(f"rvlm {rvlm.__version__} | python {sys.version.split()[0]} | {platform.platform()}")
    for pkg in ["numpy", "pillow", "pydantic", "pyyaml"]:
        print(f"  {pkg:<9} {metadata.version(pkg)}")

    cfg = load_config()
    print(f"config ok: base model {cfg.model.base_id}, formats {cfg.formats.enabled}")
    print(
        f"  training: r={cfg.training.lora_r} alpha={cfg.training.lora_alpha} "
        f"dtype={cfg.training.compute_dtype} grad_accum={cfg.training.grad_accum_steps}"
    )
    pending = []
    for value, name, when in [
        (cfg.vision.max_pixels, "vision.max_pixels", "C3"),
        (cfg.data.sroie.hf_id, "data.sroie.hf_id", "C3"),
        (cfg.formats.toon_delimiter, "formats.toon_delimiter", "C5"),
        (cfg.rules.tolerance, "rules.tolerance", "C17"),
    ]:
        try:
            require(value, name, when)
        except Exception:
            pending.append(f"{name} ({when})")
    print(f"  pending settings: {', '.join(pending)}")

    r = make_receipt(0)
    print(
        f"sample receipt {r.receipt_id}: {len(r.label['menu'])} items, "
        f"total {r.label['total']['total_price']}, image {r.image.size}"
    )
    for line in r.lines:
        print(f"  | {line}")

    with tempfile.TemporaryDirectory() as tmp:
        labels = write_fixture_set(tmp, n=20, seed=0)
        n_img = len(list((Path(tmp) / "images").glob("*.png")))
        n_lab = len(labels.read_text().splitlines())
        print(f"fixture set: {n_img} images, {n_lab} labels")
    print("C1 SMOKE PASSED")


if __name__ == "__main__":
    main()
