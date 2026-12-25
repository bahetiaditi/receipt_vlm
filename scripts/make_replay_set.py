"""Write deploy/compose/replay/: CORD test photos and what the served model said for each.

    python scripts/make_replay_set.py

images/<receipt id>.<ext>  the original test photos (from the CORD parquet in data/hf_cache)
replay.json                {sha256 of the photo bytes: the served model's C19 output}
                           (seed 1, R4, free decoding: results/c19/preds_f_json_s1_r4.jsonl)

The folder is git-ignored. The API in the local stack answers from replay.json, so the
dashboard shows real outputs, real check failures and real review routing with no GPU.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys

from PIL import Image

EXT = {"JPEG": ".jpg", "PNG": ".png"}
SERVED = "c19/preds_f_json_s1_r4.jsonl"


def main() -> int:
    from rvlm.config import load_config
    from rvlm.data import cord
    from rvlm.infer.report import load_rows

    cfg = load_config()
    out = cfg.resolve("deploy/compose/replay")
    (out / "images").mkdir(parents=True, exist_ok=True)
    c = cfg.data.cord
    paths = cord.download(c.hf_id, c.revision, cfg.resolve(cfg.paths.data_dir) / "hf_cache",
                          splits=("test",))  # fmt: skip
    texts = {r["id"]: r["text"] for r in load_rows(cfg.resolve(cfg.paths.results_dir) / SERVED)}
    replay = {}
    for r in cord.iter_split("test", paths["test"]):
        fmt = Image.open(io.BytesIO(r.image_bytes)).format
        (out / "images" / f"{r.receipt_id}{EXT.get(fmt, '.png')}").write_bytes(r.image_bytes)
        replay[hashlib.sha256(r.image_bytes).hexdigest()] = texts[r.receipt_id]
    (out / "replay.json").write_text(json.dumps(replay))
    size = sum(p.stat().st_size for p in (out / "images").iterdir()) / 1e6
    print(f"replay set: {len(replay)} photos ({size:.0f} MB) + replay.json in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
