#!/usr/bin/env bash
# Launch the VERI-SOMA ROS 2 Cognitive Agent Node alongside Stage 1 SLAM or Stage 2 Nav2.
# Defaults to Shiqi's optimized onboard CUDA llama.cpp Qwen3-VL-2B (Q8_0 + FP16 mmproj, ~1.5-2.8s on Orin NX),
# automatically starting and cleaning up the local CUDA llama-server when needed.
#
# Examples:
#   # Default (recommended) — Onboard CUDA Qwen3-VL-2B (auto-starts llama-server on :18080):
#   ./scripts/launch_go2_vlm.sh --mode map --reset-map
#
#   # Faster Q4_K_M trial:
#   VLM_QUANTIZATION=Q4_K_M ./scripts/launch_go2_vlm.sh --mode map --reset-map
#
#   # Stage 2 natural-language navigation + calibrated oversight with trained PyTorch checkpoints:
#   ./scripts/launch_go2_vlm.sh --mode navigate --map-yaml maps/room.yaml \
#       --cogfuse-ckpt checkpoints/cogfuse_world_model.pt --policy-ckpt checkpoints/oversight_policy.pt
#
#   # Fallback — Local Ollama backend:
#   OLLAMA_MAX_LOADED_MODELS=1 ./scripts/launch_go2_vlm.sh --backend ollama --url http://127.0.0.1:11434 --model qwen3-vl:2b --mode map
#
#   # Offline mock mode (no model server or robot needed):
#   ./scripts/launch_go2_vlm.sh --backend mock --mode navigate

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IFACE="${GO2_DDS_IFACE:-enP8p1s0}"

set +u
source /opt/ros/humble/setup.bash
if [ -f /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash ]; then
    source /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash
fi
set -u

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
if ip link show "${IFACE}" >/dev/null 2>&1; then
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${IFACE}\" priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
fi
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"

# Parse --backend / --url from CLI args so we auto-start Shiqi's CUDA llama-server for local llama_cpp
BACKEND="llama_cpp"
URL="http://127.0.0.1:18080"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --backend)
            if (( i + 1 < ${#ARGS[@]} )); then BACKEND="${ARGS[$((i+1))]}"; fi
            ;;
        --backend=*)
            BACKEND="${ARGS[$i]#--backend=}"
            ;;
        --url)
            if (( i + 1 < ${#ARGS[@]} )); then URL="${ARGS[$((i+1))]}"; fi
            ;;
        --url=*)
            URL="${ARGS[$i]#--url=}"
            ;;
    esac
done

LLAMA_PID=""
cleanup() {
    if [ -n "${LLAMA_PID}" ] && kill -0 "${LLAMA_PID}" 2>/dev/null; then
        kill -TERM "${LLAMA_PID}" 2>/dev/null || true
        wait "${LLAMA_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [ "${BACKEND}" = "llama_cpp" ] && [[ "${URL}" == http://127.0.0.1:* || "${URL}" == http://localhost:* ]]; then
    PORT="${URL##*:}"
    PORT="${PORT%%/*}"
    if ! curl -sf --max-time 1 "${URL%/}/health" >/dev/null 2>&1; then
        SERVER_BIN="${VLM_LLAMA_BINARY:-${REPO_ROOT}/runtime/llama_cpp_48ac7369/bin/llama-server}"
        if [ ! -x "${SERVER_BIN}" ]; then
            SERVER_BIN="${REPO_ROOT}/runtime/llama_cpp/bin/llama-server"
        fi
        QUANT="${VLM_QUANTIZATION:-Q8_0}"
        MODEL_DIR="${REPO_ROOT}/models/Qwen3-VL-2B-Instruct-GGUF"
        MODEL_GGUF="${MODEL_DIR}/Qwen3VL-2B-Instruct-${QUANT}.gguf"
        MMPROJ_GGUF="${MODEL_DIR}/mmproj-Qwen3VL-2B-Instruct-F16.gguf"

        if [ ! -x "${SERVER_BIN}" ] || [ ! -f "${MODEL_GGUF}" ] || [ ! -f "${MMPROJ_GGUF}" ]; then
            echo "[launch_go2_vlm] Missing Qwen3-VL CUDA assets (${SERVER_BIN} or ${MODEL_GGUF})." >&2
            echo "  Run scripts/build_qwen3_runtime.sh or symlink /home/unitree/VLM_Go2 assets, or use --backend ollama." >&2
            exit 1
        fi

        mkdir -p "${REPO_ROOT}/runtime/pure_vlm/cache/cuda" "${REPO_ROOT}/runtime/pure_vlm/tmp" "${REPO_ROOT}/logs"
        LOG_FILE="${REPO_ROOT}/logs/qwen3_llama_server.log"
        echo "[launch_go2_vlm] Starting Shiqi's CUDA Qwen3-VL-2B (${QUANT} + FP16 mmproj) on ${URL}..."
        CUDA_CACHE_PATH="${REPO_ROOT}/runtime/pure_vlm/cache/cuda" \
        XDG_CACHE_HOME="${REPO_ROOT}/runtime/pure_vlm/cache" \
        TMPDIR="${REPO_ROOT}/runtime/pure_vlm/tmp" \
        "${SERVER_BIN}" \
            -m "${MODEL_GGUF}" \
            --mmproj "${MMPROJ_GGUF}" \
            --host 127.0.0.1 \
            --port "${PORT}" \
            --alias qwen3vl-2b \
            --parallel 1 \
            -c 4096 \
            -t 6 \
            -ngl 99 \
            --device CUDA0 \
            --mmproj-device CUDA0 \
            --cache-ram 0 \
            --image-min-tokens 64 \
            --image-max-tokens "${VLM_IMAGE_MAX_TOKENS:-512}" \
            -fa on \
            --log-colors off \
            >"${LOG_FILE}" 2>&1 &
        LLAMA_PID=$!

        READY=0
        for ((w=0; w<180; w++)); do
            if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
                echo "[launch_go2_vlm] llama-server exited unexpectedly; tail of ${LOG_FILE}:" >&2
                tail -n 30 "${LOG_FILE}" >&2 || true
                exit 1
            fi
            if curl -sf --max-time 2 "${URL%/}/health" >/dev/null 2>&1; then
                READY=1
                break
            fi
            sleep 0.5
        done
        if [ "${READY}" -ne 1 ]; then
            echo "[launch_go2_vlm] Timed out waiting for CUDA Qwen3-VL llama-server on ${URL}." >&2
            exit 1
        fi
        echo "[launch_go2_vlm] CUDA Qwen3-VL-2B ready on ${URL} (log: ${LOG_FILE})."
    else
        echo "[launch_go2_vlm] Reusing running CUDA Qwen3-VL server at ${URL}."
    fi
fi

python3 "${REPO_ROOT}/ros2_rviz/go2_vlm_node.py" "$@"
