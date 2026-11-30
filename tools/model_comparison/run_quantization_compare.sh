#!/usr/bin/env bash
# Offline ABBA comparison: identical array protocol, engine, FP16 vision and JPEGs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p runtime/vlm_gpu_benchmark
RUN="$(mktemp -d "$ROOT/runtime/vlm_gpu_benchmark/$(date -u +%Y%m%dT%H%M%S)_q8_q4_XXXXXX")"
echo "RUN=$RUN"
for pass in Q8_start Q4_a Q4_b Q8_end; do
  case "$pass" in Q8_*) quant=Q8_0 ;; Q4_*) quant=Q4_K_M ;; esac
  echo "PASS=$pass QUANTIZATION=$quant"
  /usr/bin/python3 -u -B tools/model_comparison/vlm_gpu_benchmark.py \
    --output "$RUN/$pass" --repeats 2 --profiles array_four --quantization "$quant" \
    > "$RUN/$pass.log" 2>&1
done
echo "COMPLETE=$RUN"
