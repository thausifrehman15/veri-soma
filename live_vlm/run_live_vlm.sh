#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONIOENCODING=utf-8
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${VLM_PYTHON:-/usr/bin/python3}" -B "$PROJECT_ROOT/live_vlm/go2_live_vlm.py" \
  --sdk-path "${VLM_SDK_PATH:-$HOME/unitree_sdk2_python}" \
  --interface "${VLM_INTERFACE:-enP8p1s0}" --domain-id "${VLM_DOMAIN_ID:-0}" "$@"
