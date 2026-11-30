#!/usr/bin/env bash
# Independent Q4 language weights with the same FP16 vision encoder and protocol.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VLM_QUANTIZATION=Q4_K_M
export VLM_OUTPUT_PROFILE=array_four
exec bash "$ROOT/live_vlm/run_qwen3_candidate.sh"
