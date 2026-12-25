#!/usr/bin/env bash
# C24: llama.cpp's converter at a pinned commit, in its own virtualenv (it pins its own
# torch and transformers), plus a check for the llama.cpp binaries.
#   bash scripts/setup_gguf_env.sh [data/tools]
# Binaries (llama-server, llama-quantize) come from Homebrew on a Mac: brew install llama.cpp
set -euo pipefail
ROOT="${1:-data/tools}"
COMMIT="0376b39f91ade6d482b3a863771cb18114c6fa9e"
mkdir -p "$ROOT"
if [ ! -d "$ROOT/llama.cpp/.git" ]; then
  git init -q "$ROOT/llama.cpp"
  git -C "$ROOT/llama.cpp" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
git -C "$ROOT/llama.cpp" fetch -q --depth 1 origin "$COMMIT"
git -C "$ROOT/llama.cpp" checkout -q FETCH_HEAD
if [ ! -x "$ROOT/gguf-env/bin/python" ]; then
  python -m venv "$ROOT/gguf-env"
fi
"$ROOT/gguf-env/bin/python" -m pip install -q --upgrade pip
"$ROOT/gguf-env/bin/python" -m pip install -q -r "$ROOT/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt"
for b in llama-server llama-quantize; do
  command -v "$b" >/dev/null || { echo "missing $b: brew install llama.cpp"; exit 1; }
done
echo "SETUP OK | llama.cpp converter $(git -C "$ROOT/llama.cpp" rev-parse --short HEAD) | $("$ROOT/gguf-env/bin/python" -c 'import torch, transformers; print("torch", torch.__version__, "| transformers", transformers.__version__)') | $(llama-server --version 2>&1 | grep -m1 -i version)"
