"""Turn OCR boxes into receipt text in reading order, and read the cached OCR files.

PaddleOCR returns one box per detected text line fragment, in no guaranteed order. A
receipt is a set of rows ("ICED LATTE   2   56,000") whose parts are often detected as
separate boxes, so boxes are grouped into rows by vertical overlap and each row is read
left to right. Parts of a row are joined with two spaces so column gaps stay visible to
the LLM; the boxes' own text already uses single spaces.

The OCR itself runs in a separate virtualenv (scripts/ocr_paddle.py); this module only
reads its JSONL output and needs no Paddle import.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROW_OVERLAP = 0.5  # share of the shorter box's height two boxes must share to be one row
SEP = "  "


@dataclass
class OcrPage:
    receipt_id: str
    texts: list[str]
    boxes: list[list[float]]  # [x1, y1, x2, y2] per text
    scores: list[float]
    width: int | None = None
    height: int | None = None
    seconds: float | None = None
    error: str | None = None
    extra: dict = field(default_factory=dict)


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Vertical overlap as a share of the shorter span (0 when they do not touch)."""
    inter = min(a[1], b[1]) - max(a[0], b[0])
    shorter = min(a[1] - a[0], b[1] - b[0])
    return max(inter, 0.0) / shorter if shorter > 0 else 0.0


def to_lines(page: OcrPage, min_score: float = 0.0) -> list[str]:
    items = [
        (box, text.strip())
        for box, text, score in zip(page.boxes, page.texts, page.scores, strict=True)
        if text.strip() and score >= min_score
    ]
    items.sort(key=lambda it: (it[0][1] + it[0][3]) / 2)
    rows: list[dict] = []  # {"span": (top, bottom), "items": [...]}
    for box, text in items:
        span = (box[1], box[3])
        best, best_ov = None, ROW_OVERLAP
        for row in rows[-3:]:  # sorted by centre, so only recent rows can overlap
            ov = _overlap(span, row["span"])
            if ov >= best_ov:
                best, best_ov = row, ov
        if best is None:
            rows.append({"span": span, "items": [(box, text)]})
        else:
            best["items"].append((box, text))
            best["span"] = (min(best["span"][0], span[0]), max(best["span"][1], span[1]))
    rows.sort(key=lambda r: sum((b[1] + b[3]) / 2 for b, _ in r["items"]) / len(r["items"]))
    return [SEP.join(t for _, t in sorted(r["items"], key=lambda it: it[0][0])) for r in rows]


def ocr_text(page: OcrPage, min_score: float = 0.0) -> str:
    return "\n".join(to_lines(page, min_score))


def read_pages(path: Path) -> dict[str, OcrPage]:
    """Read scripts/ocr_paddle.py output. Later lines for the same id win (reruns)."""
    pages: dict[str, OcrPage] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            pages[d["id"]] = OcrPage(
                d["id"], d.get("texts", []), d.get("boxes", []), d.get("scores", []),
                d.get("width"), d.get("height"), d.get("seconds"), d.get("error"),
            )  # fmt: skip
    return pages


def gold_value_coverage(label: dict, text: str) -> tuple[int, int]:
    """(gold leaf values found verbatim in the OCR text, gold leaf values).

    Casefolded, whitespace-collapsed substring match: an upper bound on what any reader
    of this OCR text could copy exactly. Values the OCR misread or missed cannot be
    recovered by the LLM except by guessing."""
    from rvlm.data.schema import iter_leaves

    hay = " ".join(text.casefold().split())
    found = total = 0
    for _, value in iter_leaves(label):
        needle = " ".join(value.casefold().split())
        if not needle:
            continue
        total += 1
        found += needle in hay
    return found, total
