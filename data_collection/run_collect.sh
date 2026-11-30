#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
exec "${VLM_PYTHON:-/usr/bin/python3}" -u -B "$ROOT/data_collection/collect.py" "$@"
