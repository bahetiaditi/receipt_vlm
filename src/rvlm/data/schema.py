"""The canonical receipt object every system is scored on (REFERENCE Section 3.2).

CORD v2's ``gt_parse`` is close to what we want but irregular: a group with one
item is a dict instead of a list, sub-items appear either nested under ``sub`` or
as flat ``sub_*`` keys (CORD v1 style), and a few leaves can be lists of strings.
``canonicalize`` removes that irregularity and reports every repair it makes, so
the EDA can count them instead of us guessing how often they happen.

Canonical shape:
    {"menu": [item, ...], "void_menu": [item, ...], "sub_total": {...}, "total": {...}}
    item = {"nm": str, ..., "sub": [subitem, ...]}
Absent groups and fields are omitted. Every leaf is a string, exactly as printed.
Keys follow a fixed order, so the same receipt always serialises identically.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass

# Field lists follow the CORD class table (github.com/clovaai/cord), minus the
# classes CORD marks as removed. Order here is the canonical serialisation order.
ITEM_FIELDS = (
    "nm", "num", "unitprice", "cnt", "discountprice", "price",
    "itemsubtotal", "vatyn", "etc", "sub",
)  # fmt: skip
SUB_ITEM_FIELDS = ("nm", "unitprice", "cnt", "price", "etc")
SUB_TOTAL_FIELDS = (
    "subtotal_price", "discount_price", "service_price", "othersvc_price", "tax_price", "etc",
)  # fmt: skip
TOTAL_FIELDS = (
    "total_price", "total_etc", "cashprice", "changeprice", "creditcardprice",
    "emoneyprice", "menutype_cnt", "menuqty_cnt",
)  # fmt: skip
# How each field is compared when scoring (REFERENCE 3.3): amounts as signed digit
# strings, counts as integers, everything else as case-folded text.
AMOUNT_FIELDS = frozenset({
    "menu.unitprice", "menu.price", "menu.discountprice", "menu.itemsubtotal",
    "menu.sub.unitprice", "menu.sub.price", "void_menu.price",
    "sub_total.subtotal_price", "sub_total.discount_price", "sub_total.service_price",
    "sub_total.othersvc_price", "sub_total.tax_price", "total.total_price",
    "total.cashprice", "total.changeprice", "total.creditcardprice", "total.emoneyprice",
})  # fmt: skip
COUNT_FIELDS = frozenset({"menu.cnt", "menu.sub.cnt", "total.menuqty_cnt", "total.menutype_cnt"})
LIST_GROUPS = ("menu", "void_menu")
DICT_GROUPS = {"sub_total": SUB_TOTAL_FIELDS, "total": TOTAL_FIELDS}
GROUP_ORDER = ("menu", "void_menu", "sub_total", "total")
# Model output only (C7.1): scalar keys found at the top level, such as "menutype_cnt"
# written outside "total". Kept here so they are scored as wrong fields instead of
# failing the whole receipt; never moved into the group they probably belong to.
EXTRA_GROUP = "extra"


@dataclass(frozen=True)
class Repair:
    """One change canonicalize made to the raw label, kept for the EDA."""

    kind: str  # e.g. "dict_to_list", "flat_sub_keys", "list_leaf_joined", "unknown_key"
    path: str
    raw: str = ""  # JSON of the original value, kept for list leaves so the EDA can show them


class SchemaError(ValueError):
    pass


def _leaf(value, path: str, repairs: list[Repair]) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        parts = [v.strip() for v in value]
        raw = json.dumps(value, ensure_ascii=False)
        # CORD sometimes labels the same printed value twice (e.g. a subtotal shown on
        # two lines). Joining "49,636" and "49,636" would make "49,636 49,636", which
        # parses as a nonsense amount, so identical parts collapse to one.
        if len(set(parts)) == 1:
            repairs.append(Repair("list_leaf_deduped", path, raw))
            return parts[0]
        repairs.append(Repair("list_leaf_joined", path, raw))
        return " ".join(parts)
    if isinstance(value, int | float) and not isinstance(value, bool):
        repairs.append(Repair("number_leaf", path))
        return str(value)
    raise SchemaError(f"unsupported leaf at {path}: {type(value).__name__}")


def _non_empty(items: list[dict], path: str, repairs: list[Repair]) -> list[dict]:
    """Drop items left with no fields (all empty or null) and report them."""
    kept = [it for it in items if it]
    if len(kept) != len(items):
        repairs.append(Repair("empty_item_dropped", path))
    return kept


def _put(out: dict, key: str, value, path: str, repairs: list[Repair]) -> None:
    """Store a leaf unless it is empty or null.

    An empty field carries no information, and keeping none is what makes TOON's
    padding lossless (C5: the decoder drops "" cells). Null leaves only come from
    model output ("cnt": null) and mean the same as an absent field."""
    if value is None:
        repairs.append(Repair("null_leaf_dropped", path))
        return
    text = _leaf(value, path, repairs)
    if text == "":
        repairs.append(Repair("empty_leaf_dropped", path))
        return
    out[key] = text


def _as_list(value, path: str, repairs: list[Repair]) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        repairs.append(Repair("dict_to_list", path))
        return [value]
    raise SchemaError(f"expected list or dict at {path}, got {type(value).__name__}")


def _ordered(d: dict, order: tuple[str, ...]) -> dict:
    known = {k: d[k] for k in order if k in d}
    extra = {k: d[k] for k in sorted(d) if k not in order}
    return known | extra


def _absent(value, path: str, repairs: list[Repair]) -> bool:
    """A list or group written as "" or null means "not present" (C7.1).

    Same rule as for empty leaves: the 2B model writes "sub": "" for items without
    add-ons. Treating that as a format error would fail a whole receipt over a field
    that carries no information."""
    if value is None or value == "":
        repairs.append(Repair("empty_container_dropped", path))
        return True
    return False


def _canon_sub_item(raw: dict, path: str, repairs: list[Repair]) -> dict:
    if not isinstance(raw, dict):
        raise SchemaError(f"sub-item at {path} is {type(raw).__name__}, not dict")
    out = {}
    for k, v in raw.items():
        if k not in SUB_ITEM_FIELDS:
            repairs.append(Repair("unknown_key", f"{path}.{k}"))
        _put(out, k, v, f"{path}.{k}", repairs)
    return _ordered(out, SUB_ITEM_FIELDS)


def _canon_item(raw: dict, path: str, repairs: list[Repair]) -> dict:
    if not isinstance(raw, dict):
        raise SchemaError(f"item at {path} is {type(raw).__name__}, not dict")
    raw = dict(raw)
    # CORD v1 style: sub-item fields flattened onto the parent as sub_nm, sub_price...
    flat = {k[4:]: raw.pop(k) for k in list(raw) if k.startswith("sub_")}
    out: dict = {}
    for k, v in raw.items():
        p = f"{path}.{k}"
        if k == "sub":
            if _absent(v, p, repairs):
                continue
            subs = _non_empty(
                [_canon_sub_item(s, f"{p}[{i}]", repairs) for i, s in
                 enumerate(_as_list(v, p, repairs))], p, repairs)  # fmt: skip
            if subs:
                out["sub"] = subs
            continue
        if k not in ITEM_FIELDS:
            repairs.append(Repair("unknown_key", p))
        _put(out, k, v, p, repairs)
    if flat:
        repairs.append(Repair("flat_sub_keys", path))
        if "sub" in out:
            raise SchemaError(f"{path} has both nested sub and flat sub_* keys")
        # Flat keys may hold parallel lists (one entry per sub-item) or single values.
        n = max(len(v) if isinstance(v, list) else 1 for v in flat.values())
        subs = []
        for i in range(n):
            entry = {}
            for k, v in flat.items():
                vals = v if isinstance(v, list) else [v]
                if i < len(vals):
                    entry[k] = vals[i]
            subs.append(_canon_sub_item(entry, f"{path}.sub[{i}]", repairs))
        subs = _non_empty(subs, f"{path}.sub", repairs)
        if subs:
            out["sub"] = subs
    return _ordered(out, ITEM_FIELDS)


def _merge_group(value, group: str, repairs: list[Repair]) -> dict:
    """A dict group is occasionally labelled as a list of dicts (seen once in CORD train:
    a receipt with two sub_total blocks). Merge them; a key that appears in more than
    one block becomes a list leaf, handled by ``_leaf`` like any other."""
    if isinstance(value, dict):
        return value
    if not (isinstance(value, list) and all(isinstance(v, dict) for v in value)):
        raise SchemaError(f"{group} must be a dict or list of dicts, got {type(value).__name__}")
    repairs.append(Repair("list_group_merged", group, json.dumps(value, ensure_ascii=False)))
    merged: dict = {}
    for block in value:
        for k, v in block.items():
            if k in merged:
                prev = merged[k] if isinstance(merged[k], list) else [merged[k]]
                merged[k] = prev + (v if isinstance(v, list) else [v])
            else:
                merged[k] = v
    return merged


def canonicalize(gt_parse: dict, allow_extra: bool = False) -> tuple[dict, list[Repair]]:
    """Turn a raw CORD ``gt_parse`` (or any CORD-like dict) into the canonical object.

    ``allow_extra`` is for model output: an unknown top-level key with a scalar value
    goes into the ``extra`` group (scored as a false positive). Labels keep the strict
    default, so a surprise in the data still stops the pipeline."""
    if not isinstance(gt_parse, dict):
        raise SchemaError("gt_parse must be a dict")
    repairs: list[Repair] = []
    out: dict = {}
    extra: dict = {}
    for group, value in gt_parse.items():
        if (group in LIST_GROUPS or group in DICT_GROUPS) and _absent(value, group, repairs):
            continue
        if group in LIST_GROUPS:
            items = _non_empty(
                [_canon_item(it, f"{group}[{i}]", repairs) for i, it in
                 enumerate(_as_list(value, group, repairs))], group, repairs)  # fmt: skip
            if items:
                out[group] = items
        elif group in DICT_GROUPS:
            value = _merge_group(value, group, repairs)
            fields = {}
            for k, v in value.items():
                if k not in DICT_GROUPS[group]:
                    repairs.append(Repair("unknown_key", f"{group}.{k}"))
                _put(fields, k, v, f"{group}.{k}", repairs)
            if fields:
                out[group] = _ordered(fields, DICT_GROUPS[group])
        elif allow_extra and group != EXTRA_GROUP and not isinstance(value, (dict, list)):
            repairs.append(Repair("top_level_extra", group))
            _put(extra, group, value, f"{EXTRA_GROUP}.{group}", repairs)
        else:
            raise SchemaError(f"unknown top-level group {group!r}")
    if extra:
        out[EXTRA_GROUP] = dict(sorted(extra.items()))
    return _ordered(out, GROUP_ORDER + (EXTRA_GROUP,)), repairs


def validate(obj: dict) -> None:
    """Raise SchemaError unless ``obj`` is already canonical (idempotence check)."""
    canon, repairs = canonicalize(obj)
    structural = [r for r in repairs if r.kind != "unknown_key"]
    # json.dumps keeps insertion order, so this also catches nested key-order drift.
    if structural or json.dumps(canon) != json.dumps(obj):
        raise SchemaError(f"not canonical: {structural or 'key order or whitespace'}")


def iter_leaves(obj: dict) -> Iterator[tuple[str, str]]:
    """Yield (path, value) for every leaf, e.g. ("menu[0].sub[1].price", "4,000")."""
    for group, value in obj.items():
        if isinstance(value, list):
            for i, item in enumerate(value):
                for k, v in item.items():
                    if k == "sub":
                        for j, s in enumerate(v):
                            for sk, sv in s.items():
                                yield f"{group}[{i}].sub[{j}].{sk}", sv
                    else:
                        yield f"{group}[{i}].{k}", v
        else:
            for k, v in value.items():
                yield f"{group}.{k}", v


def field_name(path: str) -> str:
    """Drop indices: "menu[3].sub[0].price" -> "menu.sub.price"."""
    out, depth = [], 0
    for ch in path:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)
