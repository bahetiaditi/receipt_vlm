"""C24: GGUF export commands, the quantization rule, llama-server, and the smoke's wiring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rvlm.config import REPO_ROOT, load_config
from rvlm.deploy import gguf

CFG = load_config()


def test_convert_and_quantize_commands(tmp_path):
    conv, mm = gguf.convert_commands("py", Path("/l"), Path("/m"), tmp_path)
    assert conv[:3] == ["py", "/l/convert_hf_to_gguf.py", "/m"]
    assert conv[conv.index("--outtype") + 1] == "f16"
    assert conv[conv.index("--outfile") + 1].endswith("receipt-vlm-2b-F16.gguf")
    assert mm[-1] == "--mmproj" and gguf.MMPROJ == "mmproj-receipt-vlm-2b-F16.gguf"
    # the projector goes to its own file: the converter writes it to whatever --outfile names
    assert mm[mm.index("--outfile") + 1] == str(tmp_path / gguf.MMPROJ)
    q = gguf.quantize_command("llama-quantize", tmp_path, "Q4_K_M")
    assert q[1].endswith("-F16.gguf") and q[2].endswith("-Q4_K_M.gguf") and q[3] == "Q4_K_M"


def test_server_command_is_one_slot_with_the_projector():
    c = gguf.server_command("llama-server", Path("m.gguf"), Path("p.gguf"), 8090, threads=2)
    assert c[c.index("-np") + 1] == "1" and c[c.index("--mmproj") + 1] == "p.gguf"
    assert "--jinja" in c and c[c.index("-t") + 1] == "2" and c[c.index("-c") + 1] == "4096"


def test_choose_quant():
    r = gguf.choose_quant({"F16": 0.885, "Q8_0": 0.884, "Q4_K_M": 0.876}, 1.0)
    assert r["chosen"] == "Q4_K_M" and r["loss_points_vs_f16"]["Q4_K_M"] == 0.9
    assert gguf.choose_quant({"F16": 0.885, "Q8_0": 0.88, "Q4_K_M": 0.86}, 1.0)["chosen"] == "Q8_0"
    assert gguf.choose_quant({"F16": 0.885, "Q8_0": 0.87, "Q4_K_M": 0.86}, 1.0)["chosen"] == "F16"


def test_setup_script_pins_the_same_commit_and_builds_without_brew():
    text = (REPO_ROOT / "scripts" / "setup_gguf_env.sh").read_text()
    assert f'COMMIT="{gguf.LLAMA_CPP_COMMIT}"' in text and "SETUP OK" in text
    assert "--target llama-server llama-quantize" in text and "brew install" not in text
    for flag in ("-DLLAMA_OPENSSL=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DBUILD_SHARED_LIBS=OFF"):
        assert flag in text
    # Apple Silicon: CPU features from sysctl, never SVE; Metal needs CoreGraphics; the
    # quantize kernels are self-tested before the smoke can hit them
    assert "-DGGML_NATIVE=OFF" in text and "hw.optional.arm." in text and "+sve" not in text
    assert "-framework CoreGraphics" in text and '"$BIN/test-quantize-fns"' in text
    assert "rvlm_build_flags.txt" in text  # a build with other flags is redone


def test_partial_outputs_and_device_from_the_server_log(tmp_path):
    q = gguf.quantize_command("llama-quantize", tmp_path, "Q4_K_M", ".part")
    assert q[2].endswith("receipt-vlm-2b-Q4_K_M.gguf.part") and q[1].endswith("-F16.gguf")
    conv, mm = gguf.convert_commands("py", Path("/l"), Path("/m"), tmp_path, ".part")
    assert conv[conv.index("--outfile") + 1].endswith("-F16.gguf.part")
    assert mm[mm.index("--outfile") + 1].endswith(gguf.MMPROJ + ".part")
    metal = ("llama_model_load_from_file_impl: using device MTL0 (Apple M2) (unknown id) - 10922 "
             "MiB free\nload_tensors: offloaded 29/29 layers to GPU\n")  # fmt: skip
    assert gguf.server_device(metal) == "Metal MTL0 (29/29 layers)"
    assert gguf.server_device("load_tensors: offloaded 0/29 layers to GPU\n") == "CPU"
    assert gguf.server_device("") == "CPU"


def test_find_binaries_prefers_the_pinned_build(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda b: f"/opt/{b}")
    assert gguf.find_binaries(tmp_path) == {b: f"/opt/{b}" for b in gguf.BINARIES}
    bin_dir = tmp_path / "llama.cpp" / "build" / "bin"
    bin_dir.mkdir(parents=True)
    for b in gguf.BINARIES:
        (bin_dir / b).write_text("")
        (bin_dir / b).chmod(0o755)
    assert gguf.find_binaries(tmp_path) == {b: str(bin_dir / b) for b in gguf.BINARIES}


def _fake_c24_data(root: Path) -> Path:
    data = root / "data"
    for d in ("merged/receipt-vlm-qwen3vl-2b", "tools/gguf-env/bin", "tools/llama.cpp/build/bin",
              "gguf"):  # fmt: skip
        (data / d).mkdir(parents=True)
    (data / "merged/receipt-vlm-qwen3vl-2b/model.safetensors").write_bytes(b"0" * 4000)
    (data / "tools/gguf-env/bin/python").write_bytes(b"0" * 500)
    (data / "tools/llama.cpp/build/bin/llama-server").write_bytes(b"0" * 300)
    for name in [gguf.gguf_name(q) for q in gguf.QUANTS] + [gguf.MMPROJ]:
        (data / "gguf" / name).write_bytes(b"0" * 1000)
    return data


def test_cleanup_keeps_what_c27_needs(tmp_path):
    data = _fake_c24_data(tmp_path)
    paths = gguf.cleanup_paths(data, "Q4_K_M")
    names = {p.name for p in paths}
    assert names == {"merged", "gguf-env", gguf.gguf_name("F16"), gguf.gguf_name("Q8_0")}
    assert round(sum(gguf.size_gb(p) for p in paths) * 1e9) == 4000 + 500 + 2000
    everything = gguf.cleanup_paths(data, None)
    assert {p.name for p in everything} == {"merged", "gguf", "tools"}


def test_clean_gguf_script(tmp_path, monkeypatch, capsys):
    import runpy

    data, res = _fake_c24_data(tmp_path), tmp_path / "results"
    (res / "c24").mkdir(parents=True)
    (res / "c24" / "summary.json").write_text(json.dumps({"space_gguf": gguf.gguf_name("Q8_0")}))
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update={
        "results_dir": str(res), "data_dir": str(data)})})  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    main = runpy.run_path(str(REPO_ROOT / "scripts" / "clean_gguf.py"))["main"]
    assert main([]) == 0 and (data / "merged").exists()  # listing only
    assert "would be freed" in capsys.readouterr().out
    assert main(["--yes"]) == 0
    left = sorted(p.name for p in (data / "gguf").iterdir())
    assert left == sorted([gguf.gguf_name("Q8_0"), gguf.MMPROJ])
    assert not (data / "merged").exists() and not (data / "tools" / "gguf-env").exists()
    assert (data / "tools" / "llama.cpp" / "build" / "bin" / "llama-server").exists()
    assert main(["--all", "--yes"]) == 0 and not any(data.iterdir())


def test_dashboard_counts_are_whole_and_neutral():
    pytest.importorskip("prometheus_client")
    from rvlm.serving import dashboard

    d = dashboard.dashboard()
    for p in d["panels"]:
        if p["type"] in ("stat", "bargauge"):
            assert p["fieldConfig"]["defaults"]["color"]["mode"] == "fixed"
        for t in p["targets"]:
            if "increase(" in t["expr"]:
                assert t["expr"].startswith("round("), t["expr"]


def _fake_release(*a, local_dir, **k):
    """The files a transformers-5 save of the release holds, tokenizer config included."""
    d = Path(local_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / ".cache").mkdir(exist_ok=True)  # huggingface_hub keeps its bookkeeping here
    for name in ("config.json", "model.safetensors", "tokenizer.json", "processor_config.json"):
        (d / name).write_text("{}")
    (d / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>",
        "extra_special_tokens": ["<|im_start|>", "<|im_end|>"]}))  # fmt: skip


def test_prepare_source_fixes_the_tokenizer_config_and_copies_no_weights(tmp_path):
    model, src = tmp_path / "rel", tmp_path / "rel-gguf-src"
    _fake_release(local_dir=model)
    assert gguf.prepare_source(model, src) == [
        "tokenizer_config.json: dropped list-form extra_special_tokens"]  # fmt: skip
    cfg = json.loads((src / "tokenizer_config.json").read_text())
    assert "extra_special_tokens" not in cfg and cfg["eos_token"] == "<|im_end|>"
    assert (src / "model.safetensors").is_symlink() and not (src / ".cache").exists()
    assert (src / "model.safetensors").resolve() == (model / "model.safetensors").resolve()
    # a second run rebuilds the view; a config already in the old format is left alone
    (model / "tokenizer_config.json").write_text(json.dumps({"extra_special_tokens": {}}))
    assert gguf.prepare_source(model, src) == []
    assert json.loads((src / "tokenizer_config.json").read_text()) == {"extra_special_tokens": {}}


def test_smoke_c24_dry_run(tmp_path, monkeypatch, capsys):
    """The script with brew, Hugging Face, conversion and llama-server replaced."""
    import io
    import runpy
    import shutil
    import types

    from PIL import Image

    from rvlm.data import cord
    from rvlm.infer import runner, vllm_server
    from rvlm.infer.report import report_from_texts
    from rvlm.serving import client
    from rvlm.testing.synthetic import make_receipt

    data, res = tmp_path / "data", tmp_path / "results"
    (data / "tools" / "llama.cpp").mkdir(parents=True)
    (data / "tools" / "gguf-env" / "bin").mkdir(parents=True)
    (data / "tools" / "gguf-env" / "bin" / "python").write_text("")
    (res / "c16").mkdir(parents=True)
    shutil.copy(CFG.resolve("results/c16/f_json_free_r4.json"), res / "c16")
    cfg = CFG.model_copy(update={"paths": CFG.paths.model_copy(update={
        "results_dir": str(res), "data_dir": str(data)}), "inference": CFG.inference.model_copy(
        update={"cache_file": str(tmp_path / "c.sqlite")})})  # fmt: skip
    monkeypatch.setattr("rvlm.config.load_config", lambda *a, **k: cfg)
    monkeypatch.setattr("shutil.which", lambda b: f"/opt/{b}")

    def run(cmd, **k):
        if cmd[0] == "/opt/llama-server":
            return types.SimpleNamespace(stdout="", stderr="version: 9999 (abc)", returncode=0)
        out = Path(cmd[cmd.index("--outfile") + 1]) if "--outfile" in cmd else Path(cmd[2])
        if "--outfile" in cmd:  # the converter reads the prepared view, not the download
            src = Path(cmd[2])
            assert src.name.endswith("-gguf-src") and (src / "tokenizer_config.json").exists()
        assert out.name.endswith(".part")  # renamed only after the tool exits cleanly
        out.write_bytes(b"0" * 1000)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", run)
    hub = types.SimpleNamespace(HfApi=lambda: types.SimpleNamespace(
        model_info=lambda repo: types.SimpleNamespace(sha="4a820b8e" + "0" * 32)),
        snapshot_download=_fake_release)  # fmt: skip
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", hub)

    class Rec:
        def __init__(self, i, rotate=False):
            r = make_receipt(i)
            buf = io.BytesIO()
            exif = Image.Exif()
            if rotate:
                exif[0x0112] = 6
            r.image.convert("RGB").save(buf, format="JPEG", exif=exif)
            self.receipt_id, self.label, self.image_bytes = (
                f"cord_validation_{i:04d}",
                r.label,
                buf.getvalue(),
            )

        def image(self):
            return Image.open(io.BytesIO(self.image_bytes))

    recs = [Rec(i, rotate=(i == 3)) for i in range(25)]
    monkeypatch.setattr(cord, "download", lambda *a, **k: {"validation": None})
    monkeypatch.setattr(cord, "iter_split", lambda *a: recs)

    class Proc:
        def poll(self):
            return None

        def terminate(self):
            pass

    monkeypatch.setattr(gguf, "start_server", lambda cmd, log: Proc())
    monkeypatch.setattr(vllm_server, "stop", lambda p: None)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: Proc())

    class Ctx:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Ctx())
    from rvlm.formats.codecs import JsonCodec

    def fake_run(records, backend, codec, *a, **k):
        g = {r.receipt_id: r.label for r in records}
        q = backend.model.rsplit("-", 1)[1].removesuffix(".gguf")
        texts = [codec.encode(r.label) if (q != "Q4_K_M" or i % 10) else "x"
                 for i, r in enumerate(records)]  # fmt: skip
        return report_from_texts(list(g), texts, g, codec, 0.5, wall_s=50.0)

    monkeypatch.setattr(runner, "run_condition", fake_run)
    by_bytes = {r.image_bytes: r for r in recs}

    def fake_post(url, data, fields=None, timeout=0, api_key=None):
        r = by_bytes[data]
        return 200, {"status": "accepted", "receipt": JsonCodec().decode(
            JsonCodec().encode(r.label)).receipt, "constrained": bool(fields)}, 1.0  # fmt: skip

    monkeypatch.setattr(client, "post_image", fake_post)
    monkeypatch.setattr("sys.argv", ["smoke_c24.py"])
    gdir = data / "gguf"
    gdir.mkdir(parents=True)
    (gdir / "receipt-vlm-2b-Q4_K_M.gguf.part").write_bytes(b"half")  # left by a crash
    code = None
    try:
        runpy.run_path(str(REPO_ROOT / "scripts" / "smoke_c24.py"), run_name="__main__")
    except SystemExit as e:
        code = e.code
    out = capsys.readouterr().out
    assert code == 0, out
    s = json.loads((res / "c24" / "summary.json").read_text())
    assert s["decision"]["chosen"] == "Q8_0"  # Q4_K_M lost 3 receipts -> beyond 1 point
    assert s["api_same_as_harness"] == 20 and s["validation_images_with_exif_rotation"] == [
        "cord_validation_0003"
    ]
    assert s["space_gguf"] == "receipt-vlm-2b-Q8_0.gguf" and "C24 SMOKE PASSED" in out
    assert not list(gdir.glob("*.part")) and (gdir / gguf.MMPROJ).stat().st_size == 1000
    assert {r["device"] for r in s["runs"].values()} == {"CPU"}  # the fake log names no GPU
