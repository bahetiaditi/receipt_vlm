import importlib.util
import random
from types import SimpleNamespace

import pytest

from rvlm.vision.tokens import VisionSpec, smart_resize, spec_from_processor, visual_tokens

SPEC = VisionSpec(patch_size=16, merge_size=2, min_pixels=64 * 32 * 32, max_pixels=1024 * 32 * 32)


def test_hand_computed_example():
    # 450x420 -> nearest multiples of 32: 448x416 (within bounds) -> 28x26 patches -> 182 tokens.
    assert smart_resize(450, 420, 32, SPEC.min_pixels, SPEC.max_pixels) == (448, 416)
    assert visual_tokens(450, 420, SPEC) == 182


def test_large_image_is_capped():
    h, w = smart_resize(4032, 3024, SPEC.factor, SPEC.min_pixels, SPEC.max_pixels)
    assert h * w <= SPEC.max_pixels
    assert visual_tokens(4032, 3024, SPEC) <= 1024


def test_tiny_image_is_upscaled_to_min():
    h, w = smart_resize(80, 100, SPEC.factor, SPEC.min_pixels, SPEC.max_pixels)
    assert h * w >= SPEC.min_pixels
    assert visual_tokens(80, 100, SPEC) >= 64


@pytest.mark.parametrize("seed", range(200))
def test_invariants_on_random_sizes(seed):
    rng = random.Random(seed)
    height, width = rng.randint(32, 5000), rng.randint(32, 5000)
    h, w = smart_resize(height, width, SPEC.factor, SPEC.min_pixels, SPEC.max_pixels)
    assert h % SPEC.factor == 0 and w % SPEC.factor == 0
    assert h * w <= max(SPEC.max_pixels, SPEC.factor**2)
    # Each side is off by at most one factor step, so when both sides are at least
    # 4 steps long the aspect ratio stays within (1.25 / 0.75) of the original.
    if min(h, w) >= 4 * SPEC.factor:
        assert abs((h / w) / (height / width) - 1) <= 0.7


def test_lower_max_pixels_never_increases_tokens():
    for h, w in [(450, 420), (1000, 750), (3024, 4032), (3000, 800)]:
        counts = [visual_tokens(h, w, SPEC.with_max_pixels(m)) for m in
                  [1024 * 32 * 32, 512 * 32 * 32, 256 * 32 * 32, 128 * 32 * 32]]  # fmt: skip
        assert counts == sorted(counts, reverse=True)


def test_extreme_aspect_ratio_rejected():
    with pytest.raises(ValueError):
        smart_resize(10, 3000, 32, 1, 10**9)


def test_spec_validation():
    with pytest.raises(ValueError):
        VisionSpec(16, 2, 1000, 10)
    with pytest.raises(ValueError):
        VisionSpec(0, 2, 1, 10)


SIZE_DICT = {"shortest_edge": 3136, "longest_edge": 99_999}


@pytest.mark.parametrize("size", [SIZE_DICT, SimpleNamespace(**SIZE_DICT)])
def test_spec_from_processor_accepts_dict_or_object(size):
    ip = SimpleNamespace(patch_size=16, merge_size=2, size=size)
    for proc in (ip, SimpleNamespace(image_processor=ip)):
        assert spec_from_processor(proc) == VisionSpec(16, 2, 3136, 99_999)


def _reference_smart_resize():
    """transformers' own implementation; the PIL module works without torch."""
    if importlib.util.find_spec("transformers") is None:
        return None
    try:
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize
    except ImportError:
        return None
    return smart_resize


@pytest.mark.skipif(_reference_smart_resize() is None, reason="transformers not installed")
def test_matches_transformers_smart_resize():
    ref = _reference_smart_resize()
    rng = random.Random(0)
    for _ in range(500):
        h, w = rng.randint(28, 6000), rng.randint(28, 6000)
        if max(h, w) / min(h, w) > 200:
            continue
        assert smart_resize(h, w, 32, 3136, 1024 * 32 * 32) == ref(h, w, 32, 3136, 1024 * 32 * 32)
