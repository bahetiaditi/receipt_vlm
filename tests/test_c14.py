"""C14: the deployed adapter is pinned, found by hash, merged without changing outputs."""

import json
import shutil
import zipfile

import pytest

from rvlm.config import load_config
from rvlm.deploy.merge import file_sha16, find_adapter
from rvlm.deploy.model_card import model_card

CFG = load_config()
RES = CFG.resolve(CFG.paths.results_dir)


def test_deployed_adapter_is_pinned_to_its_training_log_and_beat_the_c14_release():
    # C14 released the median QLoRA seed; C18.1 switched to A4 (same seed, fp16 LoRA)
    # because it scored higher on validation by more than the seed range.
    d = CFG.deploy
    f1 = {}
    for seed, folder in ((0, "c11"), (1, "c13"), (2, "c13")):
        f1[seed] = json.loads((RES / folder / f"f_json_s{seed}.json").read_text())["f1"]
    assert sorted(f1, key=f1.get)[1] == 1  # the C14 release was the median seed
    assert (d.adapter_tag, d.adapter_run, d.recipe) == ("a4_fp16", "c18", "lora_fp16")
    log = json.loads((RES / d.adapter_run / f"train_log_{d.adapter_tag}.json").read_text())
    assert log["adapter_sha"] == d.adapter_sha and log["seed"] == 1
    assert log["train_base"] == "fp16"
    a4 = json.loads((RES / "c18" / "summary_b.json").read_text())["comparisons"][0]
    assert a4["tag"] == d.adapter_tag and a4["verdict"] == "better"


def _fake_adapter(folder, payload=b"weights"):
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text("{}")
    (folder / "adapter_model.safetensors").write_bytes(payload)
    return file_sha16(folder / "adapter_model.safetensors")


def test_find_adapter_by_hash_in_folders_and_zips(tmp_path):
    sha = _fake_adapter(tmp_path / "in" / "right")
    other = _fake_adapter(tmp_path / "in" / "wrong", b"other seed")
    assert (
        find_adapter([tmp_path / "in"], "f_json_s1", sha, tmp_path / "x")
        == tmp_path / "in" / "right"
    )
    with pytest.raises(FileNotFoundError, match=other):
        find_adapter([tmp_path / "in"], "f_json_s1", "0" * 16, tmp_path / "x")
    # Inside a zip, as uploaded to a Kaggle dataset without extraction.
    zroot = tmp_path / "ds"
    zroot.mkdir()
    with zipfile.ZipFile(zroot / "adapter_f_json_s1.zip", "w") as z:
        z.write(tmp_path / "in" / "right" / "adapter_config.json", "adapter_config.json")
        z.write(tmp_path / "in" / "right" / "adapter_model.safetensors",
                "adapter_model.safetensors")  # fmt: skip
    found = find_adapter([zroot, tmp_path / "missing"], "f_json_s1", sha, tmp_path / "x")
    assert file_sha16(found / "adapter_model.safetensors") == sha
    shutil.rmtree(tmp_path / "x")


def test_model_card_carries_the_numbers_it_is_given():
    s = {"f1": 0.8954, "exact": 0.56, "mean_output_tokens": 108.6}
    card = model_card(repo="u/receipt-vlm", base_id="Qwen/Qwen3-VL-2B-Instruct",
                      adapter_tag="f_json_s1", adapter_sha="dcadcc413ae033ed",
                      prompt="Extract the contents of this receipt as JSON.", val=s,
                      seeds={"min": 0.8866, "max": 0.903, "mean": 0.895, "deployed": 1},
                      baselines={"zero-shot": {"f1": 0.4777, "exact": 0.0,
                                               "mean_output_tokens": 377.7}, "this": s},
                      merge_check={"merged_f1": 0.8954, "adapter_f1": 0.8954},
                      github="https://github.com/x/y")  # fmt: skip
    assert card.startswith("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3-VL-2B-Instruct")
    assert "| this | 89.5 | 56.0 | 108.6 |" in card and "| zero-shot | 47.8 | 0.0 | 377.7 |" in card
    assert "88.7 to 90.3 F1 (mean\n89.5)" in card and "seed 1" in card
    assert "validation" in card and "test results pending" in card
    assert "None" not in card and "{" not in card.split("```python")[0].split("---", 2)[2]


def test_merged_model_gives_the_same_logits_as_base_plus_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import Qwen3VLForConditionalGeneration

    from rvlm.deploy.merge import merge
    from rvlm.formats.codecs import JsonCodec
    from rvlm.testing import tiny_vlm
    from rvlm.testing.synthetic import make_receipt
    from rvlm.train.collate import Collator
    from rvlm.train.data import build_examples
    from rvlm.train.lora import apply_lora
    from rvlm.vision.tokens import VisionSpec

    proc = tiny_vlm.processor()
    t = CFG.training.model_copy(update={"gradient_checkpointing": False})
    peft_model, _ = apply_lora(tiny_vlm.model(proc.tokenizer, seed=3), t, quantized=False)
    with torch.no_grad():  # LoRA B starts at zero; give the adapter a real effect
        for n, p in peft_model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    peft_model.save_pretrained(str(tmp_path / "adapter"))
    spec = VisionSpec(16, 2, 32 * 32 * 4, 256 * 256)
    rec = make_receipt(0)

    class R:
        receipt_id, label = rec.receipt_id, rec.label

        def image(self):
            return rec.image

    batch = Collator(proc)(build_examples([R()], JsonCodec(), "P", spec))
    peft_model.eval()
    with torch.no_grad():
        want = peft_model(**batch).logits
        base_only = tiny_vlm.model(proc.tokenizer, seed=3)(**batch).logits
    assert not torch.allclose(want, base_only, atol=1e-3)  # the adapter matters

    info = merge(tiny_vlm.model(proc.tokenizer, seed=3), proc, tmp_path / "adapter",
                 tmp_path / "merged")  # fmt: skip
    assert info["lora_layers_merged"] > 0 and "model.safetensors" in info["files"]
    merged = Qwen3VLForConditionalGeneration.from_pretrained(str(tmp_path / "merged")).eval()
    assert not any("lora" in n for n, _ in merged.named_parameters())
    with torch.no_grad():
        got = merged(**batch).logits
    assert torch.allclose(got, want, atol=1e-4)
