#!/usr/bin/env bash
# C24: llama.cpp at a pinned commit - the converter in its own virtualenv (it pins its
# own torch and transformers), and llama-server + llama-quantize built from the same
# source (Metal on a Mac). No Homebrew: it has no bottles for macOS 14 and builds a
# whole toolchain from source.
#   bash scripts/setup_gguf_env.sh [data/tools]
# Needs a C++ compiler: on a Mac the Xcode Command Line Tools (xcode-select --install).
# Disk: about 1.5 GB (converter venv ~1.3 GB, source + build ~0.2 GB). Build: 2-6 minutes.
set -euo pipefail
ROOT="${1:-data/tools}"
COMMIT="0376b39f91ade6d482b3a863771cb18114c6fa9e"
LLAMA="$ROOT/llama.cpp"
mkdir -p "$ROOT"

command -v c++ >/dev/null || { echo "no C++ compiler: xcode-select --install"; exit 1; }

# 1. Source at the pinned commit
if [ ! -d "$LLAMA/.git" ]; then
  git init -q "$LLAMA"
  git -C "$LLAMA" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if [ "$(git -C "$LLAMA" rev-parse HEAD 2>/dev/null || true)" != "$COMMIT" ]; then
  git -C "$LLAMA" fetch -q --depth 1 origin "$COMMIT"
  git -C "$LLAMA" checkout -q FETCH_HEAD
  rm -rf "$LLAMA/build"
fi

# 2. Converter virtualenv (+ cmake from PyPI for the build)
if [ ! -x "$ROOT/gguf-env/bin/python" ]; then
  python -m venv "$ROOT/gguf-env"
fi
"$ROOT/gguf-env/bin/python" -m pip install -q --upgrade pip
"$ROOT/gguf-env/bin/python" -m pip install -q -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt"
"$ROOT/gguf-env/bin/python" -m pip install -q "cmake>=3.28,<5"

# 3. Build only the two binaries. No OpenSSL (the server listens on localhost over HTTP),
#    no web UI (no download at build time), static libraries (binaries need no rpath).
BIN="$LLAMA/build/bin"
if [ ! -x "$BIN/llama-server" ] || [ ! -x "$BIN/llama-quantize" ]; then
  JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
  "$ROOT/gguf-env/bin/cmake" -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    > "$ROOT/llama_build.log" 2>&1 || { tail -20 "$ROOT/llama_build.log"; exit 1; }
  echo "building llama-server and llama-quantize with $JOBS jobs (log: $ROOT/llama_build.log)"
  "$ROOT/gguf-env/bin/cmake" --build "$LLAMA/build" --target llama-server llama-quantize \
    -j "$JOBS" >> "$ROOT/llama_build.log" 2>&1 || { tail -30 "$ROOT/llama_build.log"; exit 1; }
fi

VERSION="$("$BIN/llama-server" --version 2>&1 | grep -m1 -i '^version' || true)"
DEVICES="$("$BIN/llama-server" --list-devices 2>&1 | sed -n '2,3p' | tr -s ' ' | tr '\n' ' ' || true)"
echo "SETUP OK | llama.cpp $(git -C "$LLAMA" rev-parse --short HEAD) | $VERSION | devices: ${DEVICES:-none} | $("$ROOT/gguf-env/bin/python" -c 'import torch, transformers; print("torch", torch.__version__, "| transformers", transformers.__version__)')"
