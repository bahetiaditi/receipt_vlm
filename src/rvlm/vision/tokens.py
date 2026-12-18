"""Visual-token accounting for Qwen VL image processors, without loading transformers.

Qwen VL models resize each image so both sides are multiples of
``factor = patch_size * merge_size`` and the pixel count lies in
[min_pixels, max_pixels]; every ``merge_size x merge_size`` block of patches then
becomes one visual token. Knowing the count from the image size alone lets us
budget tokens in the resolution sweep (C15) and in the API (C22) without a model.

``smart_resize`` mirrors ``transformers.models.qwen2_vl.image_processing_qwen2_vl
.smart_resize`` (transformers 5.27.1), which Qwen3-VL's processor uses. C2's smoke
run checks parity against the real processor on Kaggle, so a change upstream shows
up as a failed check rather than silently wrong budgets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VisionSpec:
    patch_size: int
    merge_size: int
    min_pixels: int
    max_pixels: int

    def __post_init__(self) -> None:
        if min(self.patch_size, self.merge_size, self.min_pixels) <= 0:
            raise ValueError("patch_size, merge_size and min_pixels must be positive")
        if self.max_pixels < self.min_pixels:
            raise ValueError("max_pixels must be >= min_pixels")

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size

    def with_max_pixels(self, max_pixels: int) -> VisionSpec:
        return VisionSpec(self.patch_size, self.merge_size, self.min_pixels, max_pixels)


def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Target (height, width) the processor resizes an image to. Mirrors transformers."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def visual_tokens(height: int, width: int, spec: VisionSpec) -> int:
    """Number of visual tokens the language model sees for one image of this size."""
    h, w = smart_resize(height, width, spec.factor, spec.min_pixels, spec.max_pixels)
    return (h // spec.patch_size) * (w // spec.patch_size) // (spec.merge_size**2)


def spec_from_processor(processor) -> VisionSpec:
    """Read the spec from a loaded transformers processor (or its image processor)."""
    ip = getattr(processor, "image_processor", processor)
    size = ip.size
    get = size.get if isinstance(size, dict) else lambda k: getattr(size, k)
    return VisionSpec(
        patch_size=int(ip.patch_size),
        merge_size=int(ip.merge_size),
        min_pixels=int(get("shortest_edge")),
        max_pixels=int(get("longest_edge")),
    )
