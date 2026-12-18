"""Token counting with the model's own tokenizer.

Only ``tokenizer.json`` is downloaded and loaded with the Rust ``tokenizers`` library,
so token statistics run on the Mac without transformers or torch. Counting with any
other tokenizer (tiktoken, a different Qwen version) would measure the wrong thing.
Kaggle runs later confirm the counts against ``processor.tokenizer``.
"""

from __future__ import annotations

from pathlib import Path


def load_tokenizer(model_id: str, cache_dir: Path, revision: str | None = None):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(model_id, "tokenizer.json", revision=revision, cache_dir=cache_dir)
    return Tokenizer.from_file(path)


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False).ids)
