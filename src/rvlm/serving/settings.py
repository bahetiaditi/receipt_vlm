"""Serving settings: configs/serving.yaml, overridable per value by RVLM_<NAME>."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from rvlm.config import REPO_ROOT


class ServingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["openai", "mock"]
    base_url: str
    models: dict[Literal["json", "toon"], str | None]
    default_format: Literal["json", "toon"]
    constrained: bool
    retry_constrained: bool
    max_upload_mb: float = Field(gt=0)
    max_image_pixels: int = Field(gt=0)
    max_new_tokens: int = Field(gt=0)
    timeout_s: float = Field(gt=0)
    api_key_env: str
    backend_key_env: str
    host: str
    port: int


def load_settings(path: Path | None = None, env: dict | None = None) -> ServingSettings:
    """YAML first, then ``RVLM_<NAME>`` environment overrides (JSON for ``models``)."""
    env = os.environ if env is None else env
    data = yaml.safe_load((path or REPO_ROOT / "configs" / "serving.yaml").read_text())
    for name in ServingSettings.model_fields:
        key = f"RVLM_{name.upper()}"
        if key in env:
            data[name] = json.loads(env[key]) if name == "models" else env[key]
    return ServingSettings(**data)
