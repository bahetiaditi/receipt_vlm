"""Versioned prompts. The text lives in configs/prompts/ and its hash goes into every
result, so a prompt edit can never be mistaken for a model change."""

from __future__ import annotations

import hashlib

from rvlm.config import REPO_ROOT

PROMPT_DIR = REPO_ROOT / "configs" / "prompts"


def load_prompt(name: str) -> tuple[str, str]:
    """Return (text, short hash) for configs/prompts/<name>.txt."""
    path = PROMPT_DIR / f"{name}.txt"
    text = path.read_text(encoding="utf-8").strip()
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
