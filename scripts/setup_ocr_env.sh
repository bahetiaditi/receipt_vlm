#!/usr/bin/env bash
# Create the PaddleOCR virtualenv used by the B2 baseline (C8 onward).
# paddlepaddle and paddlex pin their own numpy/opencv stacks, so OCR runs in its own
# environment (CPU wheels from PyPI; Kaggle gives 4 CPUs) and writes JSONL that the
# main package reads. Same pattern as scripts/setup_vllm_env.sh (uv, no ensurepip).
# Usage: bash scripts/setup_ocr_env.sh [env_dir] [paddleocr_version] [paddle_version]
set -euo pipefail
ENV_DIR="${1:-/kaggle/working/ocr-env}"
OCR_VERSION="${2:-3.8.0}"
PADDLE_VERSION="${3:-3.3.1}"
UV_VERSION="0.14.0"

if [ -x "$ENV_DIR/bin/python" ] && "$ENV_DIR/bin/python" -c "import paddleocr, paddle, sys; sys.exit(paddleocr.__version__ != '$OCR_VERSION' or paddle.__version__ != '$PADDLE_VERSION')" 2>/dev/null; then
  echo "PaddleOCR $OCR_VERSION already installed in $ENV_DIR"
  exit 0
fi

python -m pip install -q "uv==$UV_VERSION"
rm -rf "$ENV_DIR"
python -m uv venv --python "$(command -v python)" "$ENV_DIR"
python -m uv pip install --python "$ENV_DIR/bin/python" "paddlepaddle==$PADDLE_VERSION" "paddleocr==$OCR_VERSION"
"$ENV_DIR/bin/python" -c "import paddleocr, paddle; print('SETUP OK | paddleocr', paddleocr.__version__, '| paddle', paddle.__version__, '| cuda build', paddle.is_compiled_with_cuda())"
