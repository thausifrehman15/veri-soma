#!/usr/bin/env bash
# Build the independently measured Qwen3 engine with the existing Jetson toolchain.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COMMIT=48ac7369600b7b760c91bd87d1527cadda9df517
SOURCE="$ROOT/runtime/build/qwen3_48ac7369/source"
BUILD="$ROOT/runtime/build/qwen3_48ac7369/build"
DESTINATION="$ROOT/runtime/llama_cpp_48ac7369"
export PATH="/usr/local/cuda/bin:$PATH"
for command in git cmake c++ nvcc readelf python3; do
  command -v "$command" >/dev/null || { echo "Missing build tool: $command" >&2; exit 1; }
done
[[ ! -e "$DESTINATION" ]] || { echo 'Runtime already exists; no overwrite performed.' >&2; exit 1; }
mkdir -p "$(dirname "$SOURCE")" "$ROOT/runtime/build/qwen3_48ac7369/tmp"
export TMPDIR="$ROOT/runtime/build/qwen3_48ac7369/tmp"
export CUDA_CACHE_PATH="$ROOT/runtime/build/qwen3_48ac7369/cache/cuda"
export XDG_CACHE_HOME="$ROOT/runtime/build/qwen3_48ac7369/cache"
mkdir -p "$CUDA_CACHE_PATH"
if [[ ! -e "$SOURCE" ]]; then
  git init "$SOURCE"
  git -C "$SOURCE" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "$SOURCE" fetch --depth 1 origin "$COMMIT"
  git -C "$SOURCE" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$SOURCE" rev-parse HEAD)" == "$COMMIT" ]]
[[ -z "$(git -C "$SOURCE" status --porcelain)" ]]
cmake -S "$SOURCE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF
cmake --build "$BUILD" --target llama-server --parallel "${VLM_BUILD_JOBS:-4}"
python3 -B "$ROOT/tools/package_llama_runtime.py" --source "$SOURCE" --build "$BUILD" --destination "$DESTINATION"
