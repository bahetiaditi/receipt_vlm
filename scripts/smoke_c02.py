"""C2 smoke (Kaggle, T4): environment, visual-token parity, 4-bit load, one generation.

Run on Kaggle through notebooks/kaggle_driver.ipynb. Without a GPU (e.g. the Mac)
it runs the parts that need no model and says what it skipped.

Paste back everything it prints. The JSON between the RESULT markers is saved to
results/c02/env.json in the next commit.
"""

from __future__ import annotations

import json
import sys

from PIL import Image

from rvlm.config import load_config
from rvlm.env import collect_env
from rvlm.testing.synthetic import make_receipt
from rvlm.vision.tokens import spec_from_processor, visual_tokens

# (height, width): tiny, synthetic receipt, scan-like, tall receipt, phone photos.
SIZES = [(80, 100), (450, 420), (1000, 750), (3000, 800), (3024, 4032), (4032, 3024)]
MAX_PIXEL_OVERRIDES = [256 * 32 * 32, 1024 * 32 * 32]  # checks the sweep mechanism too
PROMPT = "Read this receipt and return every line item, the subtotal, tax and total as JSON."


def token_parity(processor) -> tuple[list[dict], bool]:
    """Compare our token count with the real image processor for several sizes."""
    spec = spec_from_processor(processor)
    ip = processor.image_processor
    rows, ok = [], True
    for max_px in [None, *MAX_PIXEL_OVERRIDES]:
        s = spec if max_px is None else spec.with_max_pixels(max_px)
        size_kw = (
            {}
            if max_px is None
            else {"size": {"shortest_edge": s.min_pixels, "longest_edge": s.max_pixels}}
        )
        for h, w in SIZES:
            out = ip(images=[Image.new("RGB", (w, h), "white")], return_tensors="pt", **size_kw)
            real = int(out["image_grid_thw"][0].prod().item()) // (s.merge_size**2)
            ours = visual_tokens(h, w, s)
            ok &= real == ours
            rows.append({"max_pixels": s.max_pixels, "h": h, "w": w, "ours": ours, "real": real})
    return rows, ok


def main() -> int:
    cfg = load_config()
    result: dict = {"commit": "C2", "env": collect_env()}
    env = result["env"]
    print(
        f"python {env['python']} | {env['platform']} | cpus {env['cpu_count']} "
        f"| ram {env['ram_gb']} GB | disk free {env['disk_free_gb']}"
    )
    print("packages:", {k: v for k, v in env["packages"].items() if v})
    print("gpu:", env["gpu"])

    try:
        from rvlm.infer.load import generate_one, load_model, load_processor

        load_processor  # noqa: B018  (fail here, not mid-run, if transformers is missing)
        import transformers  # noqa: F401
    except ImportError as exc:
        print(f"transformers not installed ({exc}); C2 runs on Kaggle. Nothing else to check.")
        return 0

    processor = load_processor(cfg.model.base_id)
    spec = spec_from_processor(processor)
    result["vision_spec"] = spec.__dict__
    print(f"vision spec: {spec} (one token = {spec.factor}x{spec.factor} px)")

    rows, ok = token_parity(processor)
    result["token_curve"] = rows
    for r in rows:
        flag = "" if r["ours"] == r["real"] else "   <-- MISMATCH"
        print(
            f"  max_px {r['max_pixels']:>10} | {r['h']:>5}x{r['w']:<5} "
            f"-> {r['real']:>6} tokens{flag}"
        )
    print(f"token parity: {'OK' if ok else 'FAILED'}")

    if not env["gpu"].get("cuda"):
        print("No CUDA: skipping 4-bit load and generation (expected on the Mac).")
        print("RESULT_JSON_BEGIN\n" + json.dumps(result, indent=1) + "\nRESULT_JSON_END")
        return 0 if ok else 1

    import torch

    torch.cuda.reset_peak_memory_stats()
    model, processor, load_s = load_model(cfg)
    mem_load = torch.cuda.max_memory_allocated() / 1e9
    receipt = make_receipt(0)
    gen = generate_one(model, processor, receipt.image, PROMPT)
    mem_gen = torch.cuda.max_memory_allocated() / 1e9
    expected_visual = visual_tokens(receipt.image.height, receipt.image.width, spec)
    gen_ok = gen.visual_tokens == expected_visual and gen.output_tokens > 0
    result["model"] = {
        "id": cfg.model.base_id,
        "load_s": round(load_s, 1),
        "peak_mem_after_load_gb": round(mem_load, 2),
        "peak_mem_after_generate_gb": round(mem_gen, 2),
        "dtype_of_first_param": str(next(model.parameters()).dtype),
    }
    result["generation"] = gen.to_dict() | {"expected_visual_tokens": expected_visual}

    print(
        f"model loaded in {load_s:.1f}s | peak mem {mem_load:.2f} GB after load, "
        f"{mem_gen:.2f} GB after generate"
    )
    print(
        f"generation: {gen.output_tokens} tokens in {gen.latency_s}s | "
        f"visual {gen.visual_tokens} (expected {expected_visual}) | prompt {gen.prompt_tokens}"
    )
    print("---- model output ----\n" + gen.text + "\n----------------------")
    print("ground truth total:", receipt.label["total"]["total_price"])
    print("RESULT_JSON_BEGIN\n" + json.dumps(result, indent=1) + "\nRESULT_JSON_END")

    if ok and gen_ok:
        print("C2 SMOKE PASSED")
        return 0
    print("C2 SMOKE FAILED: token parity or generation check failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
