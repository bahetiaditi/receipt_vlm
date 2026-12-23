"""Training examples: (resized image, short instruction, target text in one format).

The image is resized on the client exactly as at inference (``fit_image``), so training
and evaluation see the same visual tokens. The target is the canonical label encoded by
the format's codec, so F-JSON and F-TOON learn the same content in different syntax.

Fine-tuned models get a one-line instruction (configs/prompts/train_*.txt), not the
long zero-shot prompt: the schema is learned from the targets, and every prompt token
saved is saved on every request in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from rvlm.infer.backends import fit_image
from rvlm.vision.tokens import VisionSpec


@dataclass
class Example:
    receipt_id: str
    image: Image.Image = field(repr=False)
    prompt: str
    target: str


def build_examples(records, codec, prompt: str, spec: VisionSpec) -> list[Example]:
    """``records`` need ``receipt_id``, ``label`` and ``image()`` (CordRecord does)."""
    return [Example(r.receipt_id, fit_image(r.image(), spec), prompt, codec.encode(r.label))
            for r in records]  # fmt: skip
