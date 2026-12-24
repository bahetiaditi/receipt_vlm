"""JSON Schema of the canonical receipt, for schema-constrained decoding (C16).

vLLM compiles it into a grammar (xgrammar) and masks every token that would leave it,
so a constrained answer is always a parseable receipt with known keys, string values and
no empty strings. Properties are listed in canonical order, the order the fine-tuned
model was trained to write them in.

``conforms`` checks an object against exactly the features this schema uses, so tests
and the C16 smoke can check gold labels and outputs without a jsonschema dependency.
"""

from __future__ import annotations

from rvlm.data.schema import (
    DICT_GROUPS,
    GROUP_ORDER,
    ITEM_FIELDS,
    LIST_GROUPS,
    SUB_ITEM_FIELDS,
)

_STR = {"type": "string", "minLength": 1}


def _object(fields, extra: dict | None = None) -> dict:
    props = {f: (extra or {}).get(f, _STR) for f in fields}
    return {"type": "object", "properties": props, "additionalProperties": False,
            "minProperties": 1}  # fmt: skip


def receipt_json_schema() -> dict:
    sub = {"type": "array", "items": _object(SUB_ITEM_FIELDS), "minItems": 1}
    item = _object(ITEM_FIELDS, {"sub": sub})
    groups = {}
    for g in GROUP_ORDER:
        if g in LIST_GROUPS:
            groups[g] = {"type": "array", "items": item, "minItems": 1}
        else:
            groups[g] = _object(DICT_GROUPS[g])
    return {"title": "receipt", "type": "object", "properties": groups,
            "additionalProperties": False, "minProperties": 1}  # fmt: skip


def response_format(schema: dict | None = None) -> dict:
    """OpenAI-style ``response_format`` that vLLM's chat endpoint accepts."""
    return {"type": "json_schema",
            "json_schema": {"name": "receipt", "schema": schema or receipt_json_schema(),
                            "strict": True}}  # fmt: skip


def conforms(obj, schema: dict, path: str = "$") -> list[str]:
    """Violations of ``schema`` (object/array/string, properties, additionalProperties,
    minProperties, minItems, minLength); an empty list means the object conforms."""
    t = schema.get("type")
    if t == "string":
        if not isinstance(obj, str):
            return [f"{path}: not a string"]
        return [f"{path}: too short"] if len(obj) < schema.get("minLength", 0) else []
    if t == "array":
        if not isinstance(obj, list):
            return [f"{path}: not an array"]
        errs = [f"{path}: too few items"] if len(obj) < schema.get("minItems", 0) else []
        for i, x in enumerate(obj):
            errs += conforms(x, schema["items"], f"{path}[{i}]")
        return errs
    if t == "object":
        if not isinstance(obj, dict):
            return [f"{path}: not an object"]
        errs = [f"{path}: too few properties"] if len(obj) < schema.get("minProperties", 0) else []
        props = schema.get("properties", {})
        for k, v in obj.items():
            if k in props:
                errs += conforms(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected key {k!r}")
        return errs
    return [f"{path}: unsupported schema type {t!r}"]
