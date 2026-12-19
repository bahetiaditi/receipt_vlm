#!/usr/bin/env bash
# Create the vLLM virtualenv used for batched evaluation (C6 onward).
# vLLM pins its own torch and an older transformers than training uses, so it lives in
# its own environment and runs as a local server; the main environment stays untouched.
#
# Uses uv, not `python -m venv`: Kaggle's Python has no working ensurepip, so venv
# creation fails there (C6 first run). uv creates the environment without pip and
# resolves vLLM's pinned torch/CUDA wheels quickly.
# Usage: bash scripts/setup_vllm_env.sh [env_dir] [vllm_version]
set -euo pipefail
ENV_DIR="${1:-/kaggle/working/vllm-env}"
VERSION="${2:-0.35.0}"
UV_VERSION="0.14.0"

if [ -x "$ENV_DIR/bin/python" ] && "$ENV_DIR/bin/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '$VERSION')" 2>/dev/null; then
  echo "vLLM $VERSION already installed in $ENV_DIR"
  exit 0
fi

python -m pip install -q "uv==$UV_VERSION"
rm -rf "$ENV_DIR"
python -m uv venv --python "$(command -v python)" "$ENV_DIR"
python -m uv pip install --python "$ENV_DIR/bin/python" "vllm==$VERSION"
"$ENV_DIR/bin/python" -c "import vllm, torch, transformers; print('SETUP OK | vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
test -x "$ENV_DIR/bin/vllm"
