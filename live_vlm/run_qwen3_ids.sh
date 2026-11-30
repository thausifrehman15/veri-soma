#!/usr/bin/env bash
# Numeric class arrays; unchanged English names/colors after parsing.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VLM_QUANTIZATION="${VLM_QUANTIZATION:-Q8_0}"
export VLM_OUTPUT_PROFILE=id_array_four
exec bash "$ROOT/live_vlm/run_qwen3_candidate.sh"
