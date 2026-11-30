#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COMMIT=c406f4367e19bea7930e7f74e1984c9acc6d44bf
SOURCE="$PROJECT_ROOT/runtime/build/llama.cpp"
RUNTIME="$PROJECT_ROOT/runtime/llama_cpp"
for command in git cmake c++ nvcc; do
  command -v "$command" >/dev/null || { printf 'Missing build tool: %s\n' "$command" >&2; exit 1; }
done
mkdir -p "$PROJECT_ROOT/runtime/build"
if [[ ! -e "$SOURCE" ]]; then
  git init "$SOURCE"
  git -C "$SOURCE" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "$SOURCE" fetch --depth 1 origin "$COMMIT"
  git -C "$SOURCE" checkout --detach FETCH_HEAD
elif [[ ! -d "$SOURCE/.git" ]] || [[ "$(git -C "$SOURCE" rev-parse HEAD)" != "$COMMIT" ]]; then
  printf 'Existing runtime differs from the pinned source. Inspect it before continuing.\n' >&2
  exit 1
fi
[[ -z "$(git -C "$SOURCE" status --porcelain)" ]] || { printf 'Runtime source has local changes.\n' >&2; exit 1; }
cmake -S "$SOURCE" -B "$SOURCE/build-cuda" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON
cmake --build "$SOURCE/build-cuda" --target llama-server -j "${VLM_BUILD_JOBS:-4}"
mkdir -p "$RUNTIME/bin"
cp -a "$SOURCE/build-cuda/bin/." "$RUNTIME/bin/"
cp "$SOURCE/LICENSE" "$RUNTIME/LICENSE"
printf '%s\n' "$COMMIT" > "$RUNTIME/source_commit.txt"
"$RUNTIME/bin/llama-server" --version
