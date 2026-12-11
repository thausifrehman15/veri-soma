#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VLM_OUTPUT_PROFILE="${VLM_OUTPUT_PROFILE:-scene_path}"
export VLM_PRIMARY_ENTRY="${VLM_PRIMARY_ENTRY:-0}"
export VLM_ENTRY_REFINEMENT="${VLM_ENTRY_REFINEMENT:-1}"
exec bash "$ROOT/live_vlm/run_qwen3_candidate.sh"
