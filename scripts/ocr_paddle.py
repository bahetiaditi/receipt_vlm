"""Run PaddleOCR over a folder of receipt images and write one JSON line per image.

Runs inside the OCR virtualenv (scripts/setup_ocr_env.sh), so it imports nothing from
rvlm: input is a folder of images named <receipt_id>.<ext>, output a JSONL file with
texts, scores and [x1, y1, x2, y2] boxes per image, plus a .meta.json sidecar with the
versions and models used. Resumable: ids already in the output file are skipped.

Usage: <ocr-env>/bin/python scripts/ocr_paddle.py IMAGES_DIR OUT.jsonl
         --det PP-OCRv6_medium_det --rec PP-OCRv6_medium_rec --device cpu --cpu-threads 4
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

# Skip the slow connectivity probe of every model host; weights come from the default
# source (Hugging Face) on first use and are cached under ~/.paddlex.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--det", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cpu-threads", type=int, default=4)
    args = ap.parse_args()

    import paddle
    import paddleocr
    from PIL import Image

    files = sorted(p for p in args.images.iterdir() if p.suffix.lower() in
                   {".jpg", ".jpeg", ".png", ".webp", ".bmp"})  # fmt: skip
    done = set()
    if args.out.exists():
        done = {json.loads(line)["id"] for line in args.out.read_text().splitlines() if line}
    todo = [p for p in files if p.stem not in done]
    meta = {"paddleocr": paddleocr.__version__, "paddle": paddle.__version__,
            "det_model": args.det, "rec_model": args.rec, "device": args.device,
            "cpu_threads": args.cpu_threads, "use_doc_orientation_classify": False,
            "use_doc_unwarping": False, "use_textline_orientation": False}  # fmt: skip
    print(f"OCR {len(todo)} of {len(files)} images ({len(done)} already done) | {meta}",
          flush=True)  # fmt: skip
    if not todo:
        return 0

    t0 = time.perf_counter()
    ocr = paddleocr.PaddleOCR(
        text_detection_model_name=args.det, text_recognition_model_name=args.rec,
        use_doc_orientation_classify=False, use_doc_unwarping=False,
        use_textline_orientation=False, device=args.device, cpu_threads=args.cpu_threads,
    )  # fmt: skip
    meta["load_s"] = round(time.perf_counter() - t0, 1)
    print(f"models loaded in {meta['load_s']} s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    secs, errors = [], 0
    with open(args.out, "a", encoding="utf-8") as fh:
        for i, path in enumerate(todo, 1):
            t = time.perf_counter()
            rec: dict = {"id": path.stem}
            try:
                with Image.open(path) as im:
                    rec["width"], rec["height"] = im.size
                res = dict(ocr.predict(str(path))[0])
                rec["texts"] = [str(x) for x in res.get("rec_texts", [])]
                rec["scores"] = [round(float(x), 4) for x in res.get("rec_scores", [])]
                boxes = res.get("rec_boxes")
                boxes = boxes.tolist() if hasattr(boxes, "tolist") else (boxes or [])
                rec["boxes"] = [[float(v) for v in b] for b in boxes]
            except Exception as exc:  # one bad image must not stop the run
                rec["error"] = f"{type(exc).__name__}: {exc}"
                errors += 1
            rec["seconds"] = round(time.perf_counter() - t, 3)
            secs.append(rec["seconds"])
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} images, median {statistics.median(secs):.2f} s/image",
                      flush=True)  # fmt: skip
    meta.update({"images": len(files), "errors": errors,
                 "median_s": round(statistics.median(secs), 3),
                 "total_s": round(sum(secs), 1)})  # fmt: skip
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("OCR DONE |", json.dumps(meta), flush=True)
    return 1 if errors == len(todo) else 0


if __name__ == "__main__":
    sys.exit(main())
