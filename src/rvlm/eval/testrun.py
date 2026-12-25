"""C19: the test run. Every condition once on the untouched test splits, nothing tuned.

Each condition names the validation run it repeats. Before any GPU work the run checks
that the prompt (by hash), the resolution and the codec are exactly those of that
validation run, and that every adapter is the one trained then (by weight hash, from its
training log). So the test numbers measure the systems that validation chose, and a
change made after validation cannot slip in.

Two vLLM servers: Qwen3-VL-4B for B1 on GPU 0, and Qwen3-VL-2B on GPU 1 with every LoRA
adapter loaded, which also serves the zero-shot and OCR conditions under the base name.
Claim verdicts are computed from the saved runs in C21 (no GPU).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from rvlm.config import Config

# adapter tag -> (results folder of its training log, required)
ADAPTERS = {
    "f_json_s0": ("c11", True), "f_json_s1": ("c13", True), "f_json_s2": ("c13", True),
    "f_toon_s0": ("c12", True), "f_sroie_json_s1": ("c18_2", True),
    "a4_fp16": ("c18", False), "a1_r4": ("c18", False),
}  # fmt: skip


@dataclass(frozen=True)
class Condition:
    name: str  # results stem in results/c19
    val_run: str  # "<folder>/<stem>" of the validation run it repeats
    dataset: str  # "cord" | "sroie"
    server: str  # "base4b" | "lora"
    model: str  # served model name: a base id or an adapter tag
    fmt: str  # "json" | "toon"
    prompt: str
    max_pixels: int | None  # None = text only (B2)
    constrained: bool = False
    ocr: bool = False
    adapter: str | None = None


def conditions(cfg: Config) -> list[Condition]:
    base, big = cfg.model.base_id, cfg.model.reference_id
    r = cfg.vision.sweep_levels
    r2, r4 = cfg.vision.max_pixels, cfg.vision.serving_max_pixels
    t = cfg.training
    s = cfg.data.sroie
    C = Condition
    out = [
        C(
            "b0_json",
            "c07_1/b0_json_v2_rescored",
            "cord",
            "lora",
            base,
            "json",
            "zeroshot_json_v2",
            r2,
        ),
        C(
            "b0_toon",
            "c07_1/b0_toon_v1_rescored",
            "cord",
            "lora",
            base,
            "toon",
            "zeroshot_toon_v1",
            r2,
        ),
        C("b1", "c09/b1_json_v2", "cord", "base4b", big, "json", "zeroshot_json_v2", r2),
        C("b2", "c08/b2_json_v1", "cord", "lora", base, "json", "ocr_json_v1", None, ocr=True),
    ]
    for seed, folder in ((0, "c11"), (1, "c13"), (2, "c13")):
        tag = f"f_json_s{seed}"
        out.append(C(tag, f"{folder}/{tag}", "cord", "lora", tag, "json", t.prompt_json, r2,
                     adapter=tag))  # fmt: skip
    out.append(C("f_toon_s0", "c12/f_toon_s0", "cord", "lora", "f_toon_s0", "toon",
                 t.prompt_toon, r2, adapter="f_toon_s0"))  # fmt: skip
    for i in (1, 3, 4, 5):  # R2 is f_json_s1 itself
        out.append(C(f"f_json_s1_r{i}", f"c15/f_json_r{i}", "cord", "lora", "f_json_s1", "json",
                     t.prompt_json, r[i - 1], adapter="f_json_s1"))  # fmt: skip
    out.append(C("f_json_s1_cd_r4", "c16/f_json_cd_r4", "cord", "lora", "f_json_s1", "json",
                 t.prompt_json, r4, constrained=True, adapter="f_json_s1"))  # fmt: skip
    out.append(C("a4_fp16", "c18/a4_fp16", "cord", "lora", "a4_fp16", "json", t.prompt_json,
                 r2, adapter="a4_fp16"))  # fmt: skip
    out.append(C("a1_r4", "c18/a1_r4", "cord", "lora", "a1_r4", "json", t.prompt_json, r4,
                 adapter="a1_r4"))  # fmt: skip
    out.append(C("b0_sroie", "c18_2/b0_sroie", "sroie", "lora", base, "json",
                 s.prompt_zeroshot, r2))  # fmt: skip
    out.append(C("f_sroie", "c18_2/f_sroie_json_s1", "sroie", "lora", "f_sroie_json_s1", "json",
                 s.prompt_train, r2, adapter="f_sroie_json_s1"))  # fmt: skip
    return out


def adapter_sha(res_dir: Path, tag: str) -> str:
    folder, _ = ADAPTERS[tag]
    return json.loads((res_dir / folder / f"train_log_{tag}.json").read_text())["adapter_sha"]


def codec_for(cfg: Config, c: Condition):
    from rvlm.formats.codecs import SroieJsonCodec, codec_from_config

    return SroieJsonCodec() if c.dataset == "sroie" else codec_from_config(c.fmt, cfg.formats)


def check_frozen(cfg: Config, res_dir: Path, conds: list[Condition]) -> list[str]:
    """Differences between each condition and the validation run it repeats; empty =
    frozen. Compares prompt name and hash, resolution, codec and (for adapters) that the
    validation run used the same adapter weights."""
    from rvlm.infer.prompts import load_prompt

    problems = []
    for c in conds:
        v = json.loads((res_dir / f"{c.val_run}.json").read_text())
        _, h = load_prompt(c.prompt)
        if v.get("prompt") != c.prompt or v.get("prompt_hash") != h:
            problems.append(f"{c.name}: prompt {c.prompt} {h} vs validation "
                            f"{v.get('prompt')} {v.get('prompt_hash')}")  # fmt: skip
        if v.get("max_pixels") != c.max_pixels:
            problems.append(f"{c.name}: max_pixels {c.max_pixels} vs validation "
                            f"{v.get('max_pixels')}")  # fmt: skip
        codec = codec_for(cfg, c).name
        if v.get("codec") not in (None, codec):  # C15/C16 summaries predate the field
            problems.append(f"{c.name}: codec {codec} vs validation {v.get('codec')}")
        if c.adapter and v.get("adapter_sha") not in (None, adapter_sha(res_dir, c.adapter)):
            problems.append(f"{c.name}: adapter differs from the validation run's")
    return problems


def freeze_record(cfg: Config, res_dir: Path, conds: list[Condition], found: dict) -> dict:
    """What the test run used, for results/c19/frozen.json."""
    from rvlm.infer.prompts import load_prompt

    config_sha = hashlib.sha256(cfg.resolve("configs/config.yaml").read_bytes()).hexdigest()
    splits = {name: hashlib.sha256(cfg.resolve(p).read_bytes()).hexdigest()[:16]
              for name, p in (("cord", cfg.data.cord.splits_file),
                              ("sroie", cfg.data.sroie.splits_file))}  # fmt: skip
    return {
        "config_sha256": config_sha,
        "splits_sha16": splits,
        "prompts": {c.prompt: load_prompt(c.prompt)[1] for c in conds},
        "adapters": {t: {"sha": adapter_sha(res_dir, t), "found": t in found}
                     for t in ADAPTERS},
        "conditions": [c.__dict__ for c in conds],
    }  # fmt: skip
