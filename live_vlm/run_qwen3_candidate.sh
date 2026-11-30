#!/usr/bin/env bash
# Opt-in live preview with the independently compared engine.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VLM_MODEL_SIZE=2b
export VLM_LLAMA_BINARY="$ROOT/runtime/llama_cpp_48ac7369/bin/llama-server"
[[ -x "$VLM_LLAMA_BINARY" ]] || { echo 'Independent candidate engine is missing.'; exit 1; }
exec bash "$ROOT/live_vlm/run_qwen3_fast.sh"
