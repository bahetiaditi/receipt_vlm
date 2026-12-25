#!/usr/bin/env bash
# C24: llama.cpp at a pinned commit.
#  - the converter (Python) from a checkout of that commit, in its own virtualenv (it pins
#    its own torch and transformers);
#  - llama-server + llama-quantize at that commit:
#      Apple Silicon: the official release build of that commit (tag b13712), checksum
#        pinned. A local build is not used: AppleClang 15.0.0 (Command Line Tools 15.0)
#        miscompiled ggml-base on an M1 - an unallocated instruction (0x1e01c840) in
#        quantize_row_q2_K_ref, SIGILL in llama-quantize and in llama.cpp's own
#        test-quantize-fns (C24.2, C24.3).
#      elsewhere (Linux: the Space, CI): built from the checkout, then llama.cpp's
#        test-quantize-fns runs every quantize and dot kernel as a self-check.
#   bash scripts/setup_gguf_env.sh [data/tools]
# Disk: about 1.5 GB (converter venv ~1.3 GB, source ~0.05 GB, binaries ~0.05-0.2 GB).
set -euo pipefail
ROOT="${1:-data/tools}"
COMMIT="0376b39f91ade6d482b3a863771cb18114c6fa9e"
TAG="b13712"
MAC_TARBALL="llama-$TAG-bin-macos-arm64.tar.gz"
MAC_SHA256="cafd1a6f5144847ca7189efe24558b932ac1e88e84f6e38be1b4b53d7500e5d8"
COREGRAPHICS="/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
LLAMA="$ROOT/llama.cpp"
mkdir -p "$ROOT"
MAC=0
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then MAC=1; fi

# 1. Source at the pinned commit (the converter; on Linux also the build)
if [ ! -d "$LLAMA/.git" ]; then
  git init -q "$LLAMA"
  git -C "$LLAMA" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
if [ "$(git -C "$LLAMA" rev-parse HEAD 2>/dev/null || true)" != "$COMMIT" ]; then
  git -C "$LLAMA" fetch -q --depth 1 origin "$COMMIT"
  git -C "$LLAMA" checkout -q FETCH_HEAD
  rm -rf "$LLAMA/build"
fi

# 2. Converter virtualenv. Kaggle's Python has no working ensurepip, so `python -m venv`
#    fails there (C6); uv makes the environment instead (no pip inside it, so uv installs).
ENV="$ROOT/gguf-env"
if [ -x "$ENV/bin/python" ] && [ -x "$ENV/bin/pip" ]; then
  PIP=("$ENV/bin/python" -m pip install -q)
elif [ ! -x "$ENV/bin/python" ] && python -m venv "$ENV" 2>/dev/null; then
  PIP=("$ENV/bin/python" -m pip install -q)
  "${PIP[@]}" --upgrade pip
else
  python -m pip install -q "uv==0.14.0"
  [ -x "$ENV/bin/python" ] || { rm -rf "$ENV"; python -m uv venv -q --python "$(command -v python)" "$ENV"; }
  # The converter's requirements add PyTorch's CPU index, which also hosts numpy; uv's
  # default (first index that has a package wins) would demand numpy~=2.2.6 from it.
  # best-match still picks torch 2.11.0+cpu (a local version ranks above plain 2.11.0).
  PIP=(python -m uv pip install -q --index-strategy unsafe-best-match --python "$ENV/bin/python")
fi
"${PIP[@]}" -r "$LLAMA/requirements/requirements-convert_hf_to_gguf.txt"

if [ "$MAC" = "1" ]; then
  # 3a. Official build, checksum pinned
  BIN="$ROOT/llama-bin/llama-$TAG"
  if [ ! -x "$BIN/llama-server" ] || [ ! -x "$BIN/llama-quantize" ]; then
    mkdir -p "$ROOT/llama-bin"
    curl -fsSL -o "$ROOT/llama-bin/$MAC_TARBALL" \
      "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/$MAC_TARBALL"
    GOT="$(shasum -a 256 "$ROOT/llama-bin/$MAC_TARBALL" | cut -d' ' -f1)"
    if [ "$GOT" != "$MAC_SHA256" ]; then
      echo "checksum mismatch for $MAC_TARBALL: $GOT (expected $MAC_SHA256)"; exit 1
    fi
    tar -xzf "$ROOT/llama-bin/$MAC_TARBALL" -C "$ROOT/llama-bin"
    rm "$ROOT/llama-bin/$MAC_TARBALL"
  fi
  if [ -d "$LLAMA/build" ]; then
    echo "removing the local build (miscompiled by AppleClang 15.0.0)"
    rm -rf "$LLAMA/build"
  fi
  CPU="official build $TAG"
  CHECK="official build, sha256 verified"
  DEVICES="$(DYLD_INSERT_LIBRARIES="$COREGRAPHICS" "$BIN/llama-server" --list-devices 2>&1 || true)"
  VERSION="$(DYLD_INSERT_LIBRARIES="$COREGRAPHICS" "$BIN/llama-server" --version 2>&1 | grep -m1 -i '^version' || true)"
else
  # 3b. Local build: no OpenSSL (localhost HTTP only), no web UI (no download at build
  #     time), static libraries; plus test-quantize-fns for the self-check.
  "${PIP[@]}" "cmake>=3.28,<5"
  FLAGS=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF
         -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON
         -DLLAMA_BUILD_EXAMPLES=OFF)
  BIN="$LLAMA/build/bin"
  STAMP="$LLAMA/build/rvlm_build_flags.txt"
  if [ -d "$LLAMA/build" ] && [ "$(cat "$STAMP" 2>/dev/null || true)" != "${FLAGS[*]}" ]; then
    echo "build flags changed: rebuilding llama.cpp"
    rm -rf "$LLAMA/build"
  fi
  if [ ! -x "$BIN/llama-server" ] || [ ! -x "$BIN/llama-quantize" ] || [ ! -x "$BIN/test-quantize-fns" ]; then
    JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
    "$ROOT/gguf-env/bin/cmake" -S "$LLAMA" -B "$LLAMA/build" "${FLAGS[@]}" \
      > "$ROOT/llama_build.log" 2>&1 || { tail -20 "$ROOT/llama_build.log"; exit 1; }
    echo "building llama-server, llama-quantize and test-quantize-fns with $JOBS jobs (log: $ROOT/llama_build.log)"
    "$ROOT/gguf-env/bin/cmake" --build "$LLAMA/build" \
      --target llama-server llama-quantize test-quantize-fns -j "$JOBS" \
      >> "$ROOT/llama_build.log" 2>&1 || { tail -30 "$ROOT/llama_build.log"; exit 1; }
    echo "${FLAGS[*]}" > "$STAMP"
  fi
  RC=0
  "$BIN/test-quantize-fns" > "$ROOT/test_quantize_fns.log" 2>&1 || RC=$?
  if [ "$RC" != "0" ]; then
    tail -5 "$ROOT/test_quantize_fns.log"
    echo "test-quantize-fns FAILED (exit $RC; 132 = illegal instruction); see $ROOT/test_quantize_fns.log"
    exit 1
  fi
  CPU="local build"
  CHECK="quantize self-test passed"
  DEVICES="$("$BIN/llama-server" --list-devices 2>&1 || true)"
  VERSION="$("$BIN/llama-server" --version 2>&1 | grep -m1 -i '^version' || true)"
fi

if [ -z "$VERSION" ]; then
  echo "llama-server does not run:"; { "$BIN/llama-server" --version 2>&1 || true; } | tail -5; exit 1
fi
if echo "$DEVICES" | grep -q "MTL[0-9]"; then
  GPU="Metal: $(echo "$DEVICES" | grep -m1 "MTL[0-9]" | sed 's/^ *//')"
elif [ "$MAC" = "1" ]; then
  GPU="Metal unavailable - CPU only"
else
  GPU="CPU only"
fi
echo "SETUP OK | llama.cpp $(git -C "$LLAMA" rev-parse --short HEAD) | $VERSION | $CPU | $CHECK | $GPU | $("$ROOT/gguf-env/bin/python" -c 'import torch, transformers; print("torch", torch.__version__, "| transformers", transformers.__version__)')"
