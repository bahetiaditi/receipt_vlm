"""C9: serving a bigger model, tensor parallel over two GPUs, and reading vLLM logs."""

import stat

import pytest

from rvlm.config import load_config
from rvlm.infer import vllm_server

CFG = load_config()


def test_tensor_parallel_flag_only_when_splitting():
    one = vllm_server.serve_command("/e/bin/vllm", "m", 8000, "half", 4096, 0.85)
    two = vllm_server.serve_command("/e/bin/vllm", "m", 8000, "half", 4096, 0.85, 2)
    assert "--tensor-parallel-size" not in one
    assert two[two.index("--tensor-parallel-size") + 1] == "2"
    assert two[: len(one)] == one


def test_start_passes_both_gpus_and_the_flag_to_the_server(tmp_path):
    env = tmp_path / "env" / "bin"
    env.mkdir(parents=True)
    fake = env / "vllm"
    fake.write_text('#!/bin/sh\necho "GPUS=$CUDA_VISIBLE_DEVICES ARGS=$*"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "l.log"
    proc = vllm_server.start(str(tmp_path / "env"), "Qwen/Qwen3-VL-4B-Instruct", 8000, "half",
                             4096, 0.85, gpu="0,1", log_path=log, tensor_parallel=2)  # fmt: skip
    proc.wait(timeout=10)
    text = log.read_text()
    assert "GPUS=0,1" in text and "--tensor-parallel-size 2" in text
    assert "Qwen/Qwen3-VL-4B-Instruct" in text


def test_start_refuses_a_gpu_list_that_does_not_match_tensor_parallel(tmp_path):
    with pytest.raises(ValueError, match="tensor_parallel=2"):
        vllm_server.start(str(tmp_path), "m", 8000, "half", 4096, 0.85, gpu=0,
                          log_path=tmp_path / "l", tensor_parallel=2)  # fmt: skip


def test_log_facts_keeps_memory_and_error_lines(tmp_path):
    log = tmp_path / "v.log"
    log.write_text("\n".join([
        "INFO 12-23 loader.py: Model loading took 8.61 GiB and 95.2 seconds",
        "INFO 12-23 something routine",
        "INFO 12-23 gpu_worker.py: Available KV cache memory: 3.92 GiB",
        "ERROR 12-23 torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.2 GiB",
    ]))  # fmt: skip
    facts = vllm_server.log_facts(log)
    assert len(facts) == 3 and "8.61 GiB" in facts[0] and "out of memory" in facts[2]
    assert vllm_server.log_facts(tmp_path / "missing.log") == []


def test_reference_model_is_the_4b_instruct():
    assert CFG.model.reference_id == "Qwen/Qwen3-VL-4B-Instruct"
    assert CFG.model.reference_id != CFG.model.base_id
