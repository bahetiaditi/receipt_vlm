import subprocess
import sys

from rvlm.config import load_config
from rvlm.env import collect_env
from rvlm.infer.load import GenerationResult, bnb_kwargs


def test_bnb_kwargs_follow_config():
    kw = bnb_kwargs(load_config().training)
    assert kw == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "float16",
    }


def test_importing_infer_does_not_import_torch():
    # The Mac and the API's mock path must not need torch just to import the package.
    code = "import sys, rvlm.infer.load, rvlm.env; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_generation_result_serialises():
    r = GenerationResult("{}", 300, 182, 2, 0.5, (450, 420))
    assert r.to_dict()["visual_tokens"] == 182


def test_collect_env_has_traceability_fields():
    env = collect_env()
    for key in ["python", "platform", "packages", "gpu", "disk_free_gb", "on_kaggle"]:
        assert key in env
    assert env["packages"]["rvlm"] is not None
    assert isinstance(env["gpu"]["cuda"], bool)
