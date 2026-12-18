"""Load Qwen3-VL in 4-bit and run one generation, with the measurements C2 needs.

torch and transformers are imported inside functions so that the package, and the
CPU test suite, work on a machine where they are not installed (the Mac).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from rvlm.config import Config, TrainingCfg


def bnb_kwargs(t: TrainingCfg) -> dict:
    """BitsAndBytesConfig arguments from the training config, dtype left as a string.

    Kept separate from the transformers object so the mapping is testable without a GPU.
    """
    return {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": t.quantization,
        "bnb_4bit_use_double_quant": t.double_quant,
        "bnb_4bit_compute_dtype": t.compute_dtype,
    }


def load_processor(model_id: str):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id)


def load_model(cfg: Config, model_id: str | None = None, quantized: bool = True):
    """Return (model, processor, seconds_to_load). Quantized load needs CUDA + bitsandbytes."""
    import torch
    from transformers import BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    model_id = model_id or cfg.model.base_id
    dtype = getattr(torch, cfg.training.compute_dtype)
    # One GPU on purpose: Kaggle may offer two T4s, but splitting a 2B model across
    # them only adds transfer latency and makes memory numbers harder to read.
    device_map = {"": 0} if torch.cuda.is_available() else "cpu"
    kwargs: dict = {"dtype": dtype, "device_map": device_map}
    if quantized:
        bnb = bnb_kwargs(cfg.training) | {"bnb_4bit_compute_dtype": dtype}
        kwargs["quantization_config"] = BitsAndBytesConfig(**bnb)
    start = time.perf_counter()
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    model.eval()
    processor = load_processor(model_id)
    return model, processor, time.perf_counter() - start


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int  # all input tokens, visual included
    visual_tokens: int  # image placeholder tokens counted in input_ids
    output_tokens: int
    latency_s: float
    image_size: tuple[int, int]  # (height, width) of the input image

    def to_dict(self) -> dict:
        return asdict(self)


def generate_one(model, processor, image, prompt: str, max_new_tokens: int = 512):
    """Greedy generation for one image + prompt, with token counts and wall-clock latency."""
    import torch

    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]
    n_visual = int((input_ids == processor.image_token_id).sum().item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency = time.perf_counter() - start

    new_tokens = out[0, input_ids.shape[1] :]
    decoded = processor.batch_decode(new_tokens.unsqueeze(0), skip_special_tokens=True)[0]
    return GenerationResult(
        text=decoded,
        prompt_tokens=int(input_ids.shape[1]),
        visual_tokens=n_visual,
        output_tokens=int(new_tokens.shape[0]),
        latency_s=round(latency, 3),
        image_size=(image.height, image.width),
    )
