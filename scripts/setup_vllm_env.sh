#!/usr/bin/env bash
# Create the vLLM virtualenv used for batched evaluation (C6 onward).
# vLLM pins its own torch and an older transformers than training uses, so it lives in
# its own environment and runs as a local server; the main environment stays untouched.
# Usage: bash scripts/setup_vllm_env.sh [env_dir] [vllm_version]
set -euo pipefail
ENV_DIR="${1:-/kaggle/working/vllm-env}"
VERSION="${2:-0.35.0}"
if [ -x "$ENV_DIR/bin/python" ] && "$ENV_DIR/bin/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '$VERSION')" 2>/dev/null; then
  echo "vLLM $VERSION already installed in $ENV_DIR"
  exit 0
fi
python -m venv "$ENV_DIR"
"$ENV_DIR/bin/pip" install -q --upgrade pip
"$ENV_DIR/bin/pip" install -q "vllm==$VERSION"
"$ENV_DIR/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
