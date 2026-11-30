#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VLM_OUTPUT_PROFILE="${VLM_OUTPUT_PROFILE:-scene_path}"
exec bash "$ROOT/live_vlm/run_qwen3_candidate.sh"
