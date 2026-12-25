#!/usr/bin/env bash
# C24: llama.cpp at a pinned commit - the converter in its own virtualenv (it pins its
# own torch and transformers), and llama-server + llama-quantize built from the same
# source. No Homebrew: it has no bottles for macOS 14 and builds a whole toolchain from
# source.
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

# 3. Build flags. No OpenSSL (the server listens on localhost over HTTP), no web UI (no
#    download at build time), static libraries (binaries need no rpath).
#    Apple Silicon: the CPU features come from what macOS reports (sysctl), not from
#    llama.cpp's -mcpu=native probing - with AppleClang 15 on macOS 14 the probed build
#    died with SIGILL in llama-quantize (C24.2). Apple chips have NEON dotprod and fp16;
#    i8mm and bf16 only from M2; no SVE on any of them; SME is left out.
#    CoreGraphics is linked because macOS hands a Metal device to a command-line program
#    only when it links CoreGraphics (Apple's MTLCreateSystemDefaultDevice notes); without
#    it llama-server listed an unnamed 0 MiB device and ran on the CPU.
FLAGS=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_OPENSSL=OFF
       -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON
       -DLLAMA_BUILD_EXAMPLES=OFF)
CPU="native"
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  feat() { [ "$(sysctl -n "hw.optional.arm.$1" 2>/dev/null || echo 0)" = "1" ]; }
  CPU="armv8.2-a+fp16"
  if feat FEAT_DotProd; then CPU="$CPU+dotprod"; fi
  if feat FEAT_I8MM; then CPU="$CPU+i8mm"; fi
  if feat FEAT_BF16; then CPU="$CPU+bf16"; fi
  FLAGS+=(-DGGML_NATIVE=OFF "-DGGML_CPU_ARM_ARCH=$CPU" "-DCMAKE_EXE_LINKER_FLAGS=-framework CoreGraphics")
fi

# A build made with other flags (e.g. the C24.1 build) is thrown away and redone.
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
  echo "building llama-server, llama-quantize and test-quantize-fns with $JOBS jobs (CPU: $CPU; log: $ROOT/llama_build.log)"
  "$ROOT/gguf-env/bin/cmake" --build "$LLAMA/build" \
    --target llama-server llama-quantize test-quantize-fns -j "$JOBS" \
    >> "$ROOT/llama_build.log" 2>&1 || { tail -30 "$ROOT/llama_build.log"; exit 1; }
  echo "${FLAGS[*]}" > "$STAMP"
fi

# 4. Self-checks. llama.cpp's own quantization test runs every quantize and dot-product
#    kernel the binaries were built with: an instruction this CPU lacks fails here, in
#    seconds, instead of halfway through the smoke.
RC=0
"$BIN/test-quantize-fns" > "$ROOT/test_quantize_fns.log" 2>&1 || RC=$?
if [ "$RC" != "0" ]; then
  tail -5 "$ROOT/test_quantize_fns.log"
  echo "test-quantize-fns FAILED (exit $RC; 132 = illegal instruction) with CPU flags $CPU; see $ROOT/test_quantize_fns.log"
  exit 1
fi
DEVICES="$("$BIN/llama-server" --list-devices 2>&1 || true)"
if echo "$DEVICES" | grep -q "MTL[0-9]"; then
  GPU="Metal: $(echo "$DEVICES" | grep -m1 "MTL[0-9]" | sed 's/^ *//')"
elif [ "$(uname -s)" = "Darwin" ]; then
  GPU="Metal unavailable - CPU only"
else
  GPU="CPU only"
fi

VERSION="$("$BIN/llama-server" --version 2>&1 | grep -m1 -i '^version' || true)"
echo "SETUP OK | llama.cpp $(git -C "$LLAMA" rev-parse --short HEAD) | $VERSION | CPU $CPU | quantize self-test passed | $GPU | $("$ROOT/gguf-env/bin/python" -c 'import torch, transformers; print("torch", torch.__version__, "| transformers", transformers.__version__)')"
