"""Output formats the model is trained to write: minified JSON and TOON (REFERENCE 5).

Both encode the same canonical receipt and must decode back to it exactly; training
targets are ``encode(label)`` and predictions go through ``decode`` before scoring.

TOON uses the official implementation (``toon-format``, spec v4.4). Two design
choices are made on the training split in C5 and then fixed in config:
- delimiter: comma, tab or pipe. CORD prices contain commas, and a value holding the
  active delimiter must be quoted, so the delimiter changes the token count;
- non-uniform items: TOON's compact table needs every row to have the same keys.
  "list" leaves non-uniform receipts in TOON's list form; "pad" fills missing item
  fields with "" so more receipts get the table, and the decoder drops the padding.
  Padding is only lossless because canonical labels never hold empty strings
  (``schema.canonicalize`` drops them).

Decoding is lenient where it is safe: code fences are stripped, numbers come back as
the text the model wrote ("1", "2.50"), and a TOON document that fails strict
validation (for example a wrong declared row count) is retried in the decoder's
non-strict mode and flagged as recovered.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import toon_format

from rvlm.data.schema import GROUP_ORDER, ITEM_FIELDS, LIST_GROUPS, SchemaError, canonicalize

DELIMITERS = {"comma": ",", "tab": "\t", "pipe": "|"}
_FENCE = re.compile(r"^\s*```[A-Za-z]*\s*\n(.*?)\n?\s*```\s*$", re.S)


class FormatError(ValueError):
    """The text could not be decoded into a receipt."""


@dataclass
class Decoded:
    receipt: dict | None
    error: str | None = None
    recovered: bool = False  # TOON only: needed the non-strict decoder

    @property
    def ok(self) -> bool:
        return self.receipt is not None


def strip_fences(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1) if m else text.strip()


def _to_canonical(obj) -> dict:
    if not isinstance(obj, dict):
        raise FormatError(f"top level is {type(obj).__name__}, not an object")
    try:
        label, _ = canonicalize(obj, allow_extra=True)
    except SchemaError as exc:
        raise FormatError(str(exc)) from exc
    if not any(group in label for group in GROUP_ORDER):
        # An empty TOON document decodes to {} by spec, and lenient TOON parsing turns
        # any "a: b" line of garbage into a key. Without one real receipt group the
        # model produced nothing usable, so it counts as a parse failure.
        raise FormatError("no receipt fields")
    return label


class JsonCodec:
    name = "json"

    def encode(self, label: dict) -> str:
        return json.dumps(label, ensure_ascii=False, separators=(",", ":"))

    def decode(self, text: str) -> Decoded:
        try:
            obj = json.loads(strip_fences(text), parse_int=str, parse_float=str)
            return Decoded(_to_canonical(obj))
        except (json.JSONDecodeError, FormatError) as exc:
            return Decoded(None, f"{type(exc).__name__}: {exc}")


class ToonCodec:
    def __init__(self, delimiter: str = "pipe", nonuniform: str = "list"):
        if delimiter not in DELIMITERS:
            raise ValueError(f"delimiter must be one of {sorted(DELIMITERS)}")
        if nonuniform not in ("list", "pad"):
            raise ValueError("nonuniform must be 'list' or 'pad'")
        self.delimiter, self.nonuniform = delimiter, nonuniform
        self.name = f"toon-{delimiter}-{nonuniform}"

    def _pad(self, label: dict) -> dict:
        out = dict(label)
        for group in LIST_GROUPS:
            items = label.get(group)
            if not items or any("sub" in it for it in items):
                continue  # sub-items force list form anyway; padding would only cost tokens
            keys = [k for k in ITEM_FIELDS if any(k in it for it in items)]
            out[group] = [{k: it.get(k, "") for k in keys} for it in items]
        return out

    def encode(self, label: dict) -> str:
        obj = self._pad(label) if self.nonuniform == "pad" else label
        return toon_format.encode(obj, delimiter=DELIMITERS[self.delimiter])

    def decode(self, text: str) -> Decoded:
        body = strip_fences(text)
        recovered = False
        try:
            obj = toon_format.decode(body, parse_int=str, parse_float=str)
        except toon_format.ToonDecodeError:
            try:
                obj = toon_format.decode(body, strict=False, parse_int=str, parse_float=str)
                recovered = True
            except toon_format.ToonDecodeError as exc:
                return Decoded(None, f"ToonDecodeError: {exc}")
        try:
            # Empty strings are padding (canonical labels never contain them).
            return Decoded(_to_canonical(obj), recovered=recovered)
        except FormatError as exc:
            return Decoded(None, f"FormatError: {exc}", recovered)


def codec_from_config(fmt: str, formats_cfg) -> JsonCodec | ToonCodec:
    if fmt == "json":
        return JsonCodec()
    if fmt == "toon":
        if formats_cfg.toon_delimiter is None or formats_cfg.toon_nonuniform is None:
            raise ValueError("TOON settings are decided in C5; pin them in config first")
        return ToonCodec(formats_cfg.toon_delimiter, formats_cfg.toon_nonuniform)
    raise ValueError(f"unknown format {fmt!r}")


class SroieJsonCodec:
    """SROIE's four fields as one flat JSON object (C18.2).

    The model reads and writes ``{"company": ..., "date": ..., "address": ..., "total": ...}``;
    inside the project a label is ``{"sroie": {...}}`` (rvlm.data.sroie), so this codec
    unwraps on encode and wraps on decode. Keys other than the four are ignored, as in
    the SROIE task, whose score covers only these entities; numbers become text and
    empty or null values count as absent. An output with none of the four is a parse
    failure.
    """

    name = "json_sroie"

    def encode(self, label: dict) -> str:
        from rvlm.data.sroie import GROUP

        return json.dumps(label[GROUP], ensure_ascii=False, separators=(",", ":"))

    def decode(self, text: str) -> Decoded:
        from rvlm.data.sroie import FIELDS, GROUP

        try:
            obj = json.loads(strip_fences(text), parse_int=str, parse_float=str)
        except json.JSONDecodeError as exc:
            return Decoded(None, f"JSONDecodeError: {exc}")
        if isinstance(obj, dict) and isinstance(obj.get(GROUP), dict):
            obj = obj[GROUP]
        if not isinstance(obj, dict):
            return Decoded(None, f"FormatError: top level is {type(obj).__name__}, not an object")
        out = {}
        for k in FIELDS:
            v = obj.get(k)
            if v is None or isinstance(v, (dict, list)):
                continue
            v = " ".join(str(v).split())
            if v:
                out[k] = v
        if not out:
            return Decoded(None, "FormatError: none of the SROIE fields")
        return Decoded({GROUP: out})
