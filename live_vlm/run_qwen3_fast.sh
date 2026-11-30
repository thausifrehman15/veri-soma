#!/usr/bin/env bash
# Four-class Qwen3 baseline. Only children started here are stopped on exit.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1
model_size="${VLM_MODEL_SIZE:-2b}"
case "$model_size" in
  2b) quantization='Q8_0'; profile='door_label_four' ;;
  4b) quantization='Q4_K_M'; profile='native_four' ;;
  *) echo 'VLM_MODEL_SIZE must be 2b or 4b'; exit 2 ;;
esac
quantization="${VLM_QUANTIZATION:-$quantization}"
case "$quantization" in
  Q4_K_M|Q8_0) ;;
  *) echo 'VLM_QUANTIZATION must be Q4_K_M or Q8_0'; exit 2 ;;
esac
profile="${VLM_OUTPUT_PROFILE:-$profile}"
case "$profile" in
  native_four|light_four|array_four|id_array_four|door_state_four|door_label_four|scene_path|scene_polygon) ;;
  *) echo 'Invalid VLM_OUTPUT_PROFILE'; exit 2 ;;
esac
# Fail before opening the camera if the requested model pair is missing.
model_tag="${model_size^^}"
model_dir="$ROOT/models/Qwen3-VL-${model_tag}-Instruct-GGUF"
for asset in "Qwen3VL-${model_tag}-Instruct-${quantization}.gguf" "mmproj-Qwen3VL-${model_tag}-Instruct-F16.gguf"; do
  [[ -f "$model_dir/$asset" ]] || { echo "Missing model asset: $model_dir/$asset"; exit 1; }
done
mkdir -p "$ROOT/runtime/live"
RUN="$(mktemp -d "$ROOT/runtime/live/qwen3_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
preview_pid=''
worker_pid=''
cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$worker_pid" ]]; then kill -TERM "$worker_pid" 2>/dev/null || true; fi
  if [[ -n "$preview_pid" ]]; then kill -TERM "$preview_pid" 2>/dev/null || true; fi
  if [[ -n "$worker_pid" ]]; then wait "$worker_pid" 2>/dev/null || true; fi
  if [[ -n "$preview_pid" ]]; then wait "$preview_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
/usr/bin/python3 -u -B live_vlm/go2_fast_preview.py --output "$RUN/view" --port "${VLM_PREVIEW_PORT:-18765}" --interface "${VLM_CAMERA_INTERFACE:-enP8p1s0}" >"$RUN/preview.log" 2>&1 &
preview_pid=$!
echo "Run: $RUN"
echo "View: http://127.0.0.1:${VLM_PREVIEW_PORT:-18765}/"
echo 'Preparing camera. Stop with Ctrl+C.'
for ((i=0; i<300; i++)); do
  if ! kill -0 "$preview_pid" 2>/dev/null; then cat "$RUN/preview.log"; exit 1; fi
  [[ -f "$RUN/view/latest_frame.json" ]] && break
  sleep 0.1
done
if [[ ! -f "$RUN/view/latest_frame.json" ]]; then echo 'Camera did not become ready; see preview.log.'; exit 1; fi
server_args=()
if [[ -n "${VLM_LLAMA_BINARY:-}" ]]; then server_args=(--server-binary "$VLM_LLAMA_BINARY"); fi
case "${VLM_STREAM_RESULTS:-1}" in
  1) ;;
  0) server_args+=(--no-stream-results) ;;
  *) echo 'VLM_STREAM_RESULTS must be 1 or 0'; exit 2 ;;
esac
case "${VLM_STATIC_GATE:-1}" in
  1) ;;
  0) server_args+=(--no-static-gate) ;;
  *) echo 'VLM_STATIC_GATE must be 1 or 0'; exit 2 ;;
esac
/usr/bin/python3 -u -B live_vlm/go2_qwen3_fast.py --view "$RUN/view" --output "$RUN/model" --budget 512 --profile "$profile" --model-size "$model_size" --quantization "$quantization" "${server_args[@]}" &
worker_pid=$!
echo "Loading Qwen3-VL $model_size $quantization / $profile. Independent preview continues while recognition runs."
# If either component exits, stop the other owned child as well.
wait -n "$preview_pid" "$worker_pid"
