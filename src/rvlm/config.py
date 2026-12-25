"""Typed loading of configs/config.yaml.

Every section is a pydantic model with ``extra="forbid"``, so a misspelt key fails
at load time instead of silently falling back to a default. Values that a later
commit measures are ``None`` until then; ``require`` turns a missing one into a
clear error at the point of use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "config.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProjectCfg(_Strict):
    name: str
    seed: int


class PathsCfg(_Strict):
    data_dir: str
    cache_dir: str
    results_dir: str


class CordCfg(_Strict):
    hf_id: str
    revision: str | None
    splits_file: str


class SroieCfg(_Strict):
    source: str
    input_glob: str
    splits_file: str
    val_fraction: float = Field(gt=0, lt=1)
    split_seed: int
    prompt_zeroshot: str
    prompt_train: str


class IndianCfg(_Strict):
    dir: str


class DataCfg(_Strict):
    cord: CordCfg
    sroie: SroieCfg
    indian: IndianCfg


class ModelCfg(_Strict):
    base_id: str
    reference_id: str


class FormatsCfg(_Strict):
    enabled: list[Literal["json", "toon"]]
    toon_delimiter: Literal["comma", "tab", "pipe"] | None
    toon_nonuniform: Literal["pad", "list"] | None

    @field_validator("enabled")
    @classmethod
    def _non_empty_unique(cls, v: list[str]) -> list[str]:
        if not v or len(set(v)) != len(v):
            raise ValueError("formats.enabled must be non-empty and unique")
        return v


class VisionCfg(_Strict):
    patch_size: int = Field(gt=0)
    merge_size: int = Field(gt=0)
    min_pixels: int = Field(gt=0)
    default_max_pixels: int = Field(gt=0)
    max_pixels: int | None = Field(default=None, gt=0)  # training cap (R2)
    serving_max_pixels: int | None = Field(default=None, gt=0)  # chosen in C15 (R4)
    sweep_levels: list[int]
    sweep_coverage_quantile: float = Field(gt=0, le=1)
    sweep_max_tokens: int = Field(gt=0)
    sweep_span: float = Field(gt=1)

    def spec(self, max_pixels: int | None = None):
        """VisionSpec for token accounting; defaults to the processor's own cap."""
        from rvlm.vision.tokens import VisionSpec

        cap = max_pixels or self.max_pixels or self.default_max_pixels
        return VisionSpec(self.patch_size, self.merge_size, self.min_pixels, cap)

    @field_validator("sweep_levels")
    @classmethod
    def _descending(cls, v: list[int]) -> list[int]:
        if v and (len(v) != 5 or any(a <= b for a, b in zip(v, v[1:], strict=False))):
            raise ValueError("vision.sweep_levels must be 5 strictly descending values (R1..R5)")
        return v


class InferenceCfg(_Strict):
    vllm_version: str
    vllm_env: str
    port: int = Field(gt=0, lt=65536)
    dtype: Literal["half", "float16", "bfloat16", "auto"]
    max_model_len: int = Field(gt=0)
    gpu_memory_utilization: float = Field(gt=0, le=1)
    concurrency: int = Field(gt=0)
    max_new_tokens: int = Field(gt=0)
    chunk: int = Field(gt=0)
    cache_file: str


class DeployCfg(_Strict):
    """The model that ships (C14, switched in C18.1): which adapter is merged, how it was
    trained, where its own validation run is, where it is published, and how close the
    merged model must stay to the adapter it came from."""

    adapter_tag: str
    adapter_sha: str = Field(min_length=16, max_length=16)
    adapter_run: str  # results folder holding <adapter_tag>.json and its training log
    recipe: Literal["qlora", "lora_fp16"]
    hf_repo: str = Field(pattern=r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
    private: bool
    merge_tolerance_points: float = Field(gt=0)


class OcrCfg(_Strict):
    """B2's OCR step (C8). PaddleOCR runs in its own virtualenv on CPU, like vLLM in its
    own env: paddlepaddle and paddlex pin their own numpy/opencv stacks."""

    engine: Literal["paddleocr"]
    paddleocr_version: str
    paddle_version: str
    env: str
    det_model: str
    rec_model: str
    device: Literal["cpu", "gpu"]
    cpu_threads: int = Field(gt=0)
    enable_mkldnn: bool
    min_score: float = Field(ge=0, le=1)
    cache_dir: str


class TrainingCfg(_Strict):
    quantization: Literal["nf4", "fp4"]
    double_quant: bool
    compute_dtype: Literal["float16", "bfloat16"]
    lora_r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0, lt=1)
    target_modules: list[str]
    freeze_vision: bool
    freeze_merger: bool
    optimizer: str
    learning_rate: float = Field(gt=0)
    lr_scheduler: str
    warmup_ratio: float = Field(ge=0, lt=1)
    micro_batch_size: int = Field(gt=0)
    effective_batch_size: int = Field(gt=0)
    max_epochs: int = Field(gt=0)
    gradient_checkpointing: bool
    seeds: list[int]
    prompt_json: str  # configs/prompts/<name>.txt, the short fine-tuning instruction
    prompt_toon: str

    @model_validator(mode="after")
    def _check(self) -> TrainingCfg:
        if self.effective_batch_size % self.micro_batch_size:
            raise ValueError("effective_batch_size must be a multiple of micro_batch_size")
        if len(set(self.seeds)) != len(self.seeds) or not self.seeds:
            raise ValueError("training.seeds must be non-empty and unique")
        if not self.target_modules:
            raise ValueError("training.target_modules must not be empty")
        return self

    @property
    def grad_accum_steps(self) -> int:
        return self.effective_batch_size // self.micro_batch_size


class EvalCfg(_Strict):
    item_match_min_name_sim: float = Field(ge=0, le=1)
    bootstrap_resamples: int = Field(gt=0)
    ci_level: float = Field(gt=0, lt=1)
    golden_set_size: int = Field(gt=0)


class DecisionRulesCfg(_Strict):
    claim1_min_gain_vs_zeroshot: float
    claim1_min_gain_vs_ocr: float
    claim1_falsify_below: float
    claim2a_min_zeroshot_gap: float
    claim2a_no_gap_within: float
    claim2b_max_gap: float
    claim2b_min_token_saving: float = Field(gt=0, lt=1)
    claim2b_falsify_gap: float
    claim2b_falsify_saving: float = Field(gt=0, lt=1)
    claim3_token_fraction: float = Field(gt=0, lt=1)
    claim3_max_loss: float
    claim3_falsify_loss: float
    claim4_min_recall: float = Field(gt=0, le=1)
    claim4_min_precision: float = Field(gt=0, le=1)
    claim4_falsify_precision: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _supported_stricter_than_falsified(self) -> DecisionRulesCfg:
        # Each claim needs a gap between "supported" and "falsified" so that
        # inconclusive results exist and the two columns never overlap.
        pairs = [
            (self.claim1_falsify_below < self.claim1_min_gain_vs_zeroshot, "claim1"),
            (self.claim2a_no_gap_within < self.claim2a_min_zeroshot_gap, "claim2a"),
            (self.claim2b_max_gap < self.claim2b_falsify_gap, "claim2b gap"),
            (self.claim2b_falsify_saving < self.claim2b_min_token_saving, "claim2b saving"),
            (self.claim3_max_loss < self.claim3_falsify_loss, "claim3"),
            (self.claim4_falsify_precision < self.claim4_min_precision, "claim4"),
        ]
        bad = [name for ok, name in pairs if not ok]
        if bad:
            raise ValueError(f"supported and falsified thresholds overlap for: {bad}")
        return self


class RulesCfg(_Strict):
    # Per-check tolerances and which checks route to review are measured on gold labels
    # in C17 and written to this file by scripts/smoke_c17.py (rvlm.validate.layer).
    settings_file: str
    max_gold_failure_rate: float = Field(gt=0, lt=1)
    audit_tolerances: list[float]


class Config(_Strict):
    project: ProjectCfg
    paths: PathsCfg
    data: DataCfg
    model: ModelCfg
    formats: FormatsCfg
    vision: VisionCfg
    inference: InferenceCfg
    ocr: OcrCfg
    deploy: DeployCfg
    training: TrainingCfg
    eval: EvalCfg
    decision_rules: DecisionRulesCfg
    rules: RulesCfg

    def resolve(self, relative: str) -> Path:
        """Resolve a config path relative to the repository root."""
        return (REPO_ROOT / relative).resolve()


class MissingSettingError(RuntimeError):
    """A setting that a later commit is meant to measure is still null."""


def require(value, name: str, set_in: str):
    """Return ``value`` or fail with a message naming the commit that sets it."""
    if value is None or value == []:
        raise MissingSettingError(f"{name} is not set yet; it is decided in {set_in}.")
    return value


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)
