"""Synthetic receipt fixtures: images rendered in code with known labels.

They let every test run on a clean clone with no dataset download and no GPU.
The images are deliberately plain; they exercise the plumbing (loaders, codecs,
scorer, rules, API), not model accuracy.

The label shape is CORD-like (menu / sub_total / total) and every receipt is
arithmetically consistent: count x unit price = price, items sum to the subtotal,
subtotal + tax = total, cash - total = change. C3 aligns field names with the real
CORD v2 schema; until then this module is the only place the shape is defined.

Variation that later commits depend on:
- some items omit ``unitprice`` (non-uniform rows, for the TOON decisions in C5);
- some items carry ``sub`` items (nested rows, which break TOON's table layout);
- some receipts are paid by card (no ``cashprice`` / ``changeprice``);
- some receipts have no tax line;
- thousands separators alternate between "," and "." (for the normaliser in C4).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from rvlm.data.schema import canonicalize

ITEM_NAMES = [
    "ICED LATTE",
    "HOT AMERICANO",
    "CROISSANT",
    "MATCHA TEA",
    "NASI GORENG",
    "MIE AYAM",
    "CHEESE CAKE",
    "MINERAL WATER",
    "FRENCH FRIES",
    "CHICKEN WINGS",
    "ES TEH MANIS",
    "TOAST BUTTER",
    "BEEF BURGER",
    "MANGO JUICE",
    "DONUT",
]
SUB_NAMES = ["EXTRA SHOT", "LESS SUGAR", "ADD CHEESE", "LARGE", "OAT MILK"]
SHOP_NAMES = ["KOPI KENANGAN", "WARUNG SARI", "CAFE SENJA", "BAKERY 21", "RESTO NUSA"]

IMAGE_WIDTH = 420
LINE_HEIGHT = 22
MARGIN = 16


@dataclass
class SyntheticReceipt:
    receipt_id: str
    label: dict
    lines: list[str]
    image: Image.Image = field(repr=False)


def format_amount(value: int, sep: str) -> str:
    """Format an integer amount with a thousands separator, e.g. 56000 -> '56,000'."""
    if sep not in {",", "."}:
        raise ValueError(f"unsupported separator {sep!r}")
    return f"{value:,}".replace(",", sep)


def _font() -> ImageFont.ImageFont:
    # Pillow's bundled default font: available everywhere, no system font needed.
    try:
        return ImageFont.load_default(size=14)
    except TypeError:  # Pillow without FreeType size support
        return ImageFont.load_default()


def make_receipt(seed: int) -> SyntheticReceipt:
    """Build one deterministic receipt (label, text lines and image) from ``seed``."""
    rng = random.Random(seed)
    sep = rng.choice([",", "."])
    fmt = lambda v: format_amount(v, sep)  # noqa: E731

    menu: list[dict] = []
    subtotal = 0
    for name in rng.sample(ITEM_NAMES, k=rng.randint(1, 6)):
        cnt = rng.randint(1, 3)
        unit = rng.randrange(5_000, 60_001, 500)
        price = cnt * unit
        item: dict = {"nm": name, "cnt": str(cnt)}
        if rng.random() < 0.7:  # 30% of rows omit unit price: non-uniform rows
            item["unitprice"] = fmt(unit)
        item["price"] = fmt(price)
        if rng.random() < 0.15:  # nested sub-items, priced into the parent line
            subs = []
            for sub_name in rng.sample(SUB_NAMES, k=rng.randint(1, 2)):
                sub_price = rng.randrange(0, 10_001, 1_000)
                price += sub_price
                subs.append({"nm": sub_name, "price": fmt(sub_price)})
            item["price"] = fmt(price)
            item["sub"] = subs
        subtotal += price
        menu.append(item)

    sub_total: dict = {"subtotal_price": fmt(subtotal)}
    total_value = subtotal
    if rng.random() < 0.6:
        tax = round(subtotal * 0.10)
        sub_total["tax_price"] = fmt(tax)
        total_value += tax

    total: dict = {"total_price": fmt(total_value)}
    if rng.random() < 0.6:  # cash payment
        step = 50_000
        cash = ((total_value + step - 1) // step) * step
        if cash == total_value:
            cash += step
        total["cashprice"] = fmt(cash)
        total["changeprice"] = fmt(cash - total_value)
    else:
        total["creditcardprice"] = fmt(total_value)

    # Canonical key order, so synthetic labels look exactly like canonical CORD labels.
    label, _ = canonicalize({"menu": menu, "sub_total": sub_total, "total": total})
    rows = _layout(rng.choice(SHOP_NAMES), label)
    lines = [f"{left}  {right}".strip() for left, right in rows]
    return SyntheticReceipt(
        receipt_id=f"syn_{seed:05d}", label=label, lines=lines, image=_draw(rows)
    )


def _layout(shop: str, label: dict) -> list[tuple[str, str]]:
    """Receipt rows as (left text, right-aligned amount) pairs."""
    rule = ("-" * 40, "")
    rows: list[tuple[str, str]] = [(shop, ""), rule]
    for item in label["menu"]:
        rows.append((f"{item['cnt']} x {item['nm']}", ""))
        unit = f"   @{item['unitprice']}" if "unitprice" in item else ""
        rows.append((unit, item["price"]))
        for sub in item.get("sub", []):
            rows.append((f"   + {sub['nm']}", sub["price"]))
    rows.append(rule)
    rows.append(("SUBTOTAL", label["sub_total"]["subtotal_price"]))
    if "tax_price" in label["sub_total"]:
        rows.append(("TAX 10%", label["sub_total"]["tax_price"]))
    rows.append(("TOTAL", label["total"]["total_price"]))
    if "cashprice" in label["total"]:
        rows.append(("CASH", label["total"]["cashprice"]))
        rows.append(("CHANGE", label["total"]["changeprice"]))
    else:
        rows.append(("CARD", label["total"]["creditcardprice"]))
    rows.append(("THANK YOU", ""))
    return rows


def _draw(rows: list[tuple[str, str]]) -> Image.Image:
    height = 2 * MARGIN + LINE_HEIGHT * len(rows)
    image = Image.new("RGB", (IMAGE_WIDTH, height), "white")
    draw = ImageDraw.Draw(image)
    font = _font()
    right_edge = IMAGE_WIDTH - MARGIN
    for i, (left, right) in enumerate(rows):
        y = MARGIN + i * LINE_HEIGHT
        if left:
            draw.text((MARGIN, y), left, fill="black", font=font)
        if right:
            draw.text((right_edge, y), right, fill="black", font=font, anchor="ra")
    return image


def write_fixture_set(out_dir: str | Path, n: int, seed: int = 0) -> Path:
    """Write ``n`` receipts as ``images/<id>.png`` plus ``labels.jsonl``.

    Seeds are ``seed, seed+1, ...`` so a set is reproducible and any one receipt can
    be rebuilt alone with ``make_receipt``. Returns the path of ``labels.jsonl``.
    """
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels_path = out / "labels.jsonl"
    with open(labels_path, "w", encoding="utf-8") as fh:
        for s in range(seed, seed + n):
            r = make_receipt(s)
            r.image.save(out / "images" / f"{r.receipt_id}.png")
            fh.write(json.dumps({"id": r.receipt_id, "label": r.label}) + "\n")
    return labels_path


def parse_amount(text: str) -> int:
    """Inverse of ``format_amount`` for synthetic data (digits only)."""
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        raise ValueError(f"no digits in {text!r}")
    return int(digits)
