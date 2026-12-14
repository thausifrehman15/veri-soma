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
export PYTHONUNBUFFERED=1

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

# Parse --backend / --url / --auto-map from CLI args and strip stray whitespace-only args (e.g. copy-paste `\ `)
BACKEND="llama_cpp"
URL="http://127.0.0.1:18080"
HAS_COGFUSE=0
HAS_POLICY=0
CLEAN_ARGS=()
RAW_ARGS=("$@")
for ((i=0; i<${#RAW_ARGS[@]}; i++)); do
    arg="${RAW_ARGS[$i]}"
    # Drop whitespace-only tokens caused by accidental trailing space after '\' in shell copy-paste
    if [[ -z "${arg//[[:space:]]/}" ]]; then
        continue
    fi
    case "${arg}" in
        --auto-map)
            CLEAN_ARGS+=(--mode map --reset-map --keyframe-dist 0.35 --keyframe-yaw-deg 20 --periodic-sec 6)
            continue
            ;;
        --backend)
            if (( i + 1 < ${#RAW_ARGS[@]} )); then BACKEND="${RAW_ARGS[$((i+1))]}"; fi
            ;;
        --backend=*)
            BACKEND="${arg#--backend=}"
            ;;
        --url)
            if (( i + 1 < ${#RAW_ARGS[@]} )); then URL="${RAW_ARGS[$((i+1))]}"; fi
            ;;
        --url=*)
            URL="${arg#--url=}"
            ;;
        --cogfuse-ckpt|--cogfuse-ckpt=*)
            HAS_COGFUSE=1
            ;;
        --policy-ckpt|--policy-ckpt=*)
            HAS_POLICY=1
            ;;
    esac
    CLEAN_ARGS+=("${arg}")
done

# Auto-attach trained VERI-SOMA checkpoints if present and not explicitly specified
if [ "${HAS_COGFUSE}" -eq 0 ] && [ -f "${REPO_ROOT}/checkpoints/cogfuse_world_model.pt" ]; then
    CLEAN_ARGS+=(--cogfuse-ckpt "${REPO_ROOT}/checkpoints/cogfuse_world_model.pt")
fi
if [ "${HAS_POLICY}" -eq 0 ] && [ -f "${REPO_ROOT}/checkpoints/oversight_policy.pt" ]; then
    CLEAN_ARGS+=(--policy-ckpt "${REPO_ROOT}/checkpoints/oversight_policy.pt")
fi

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

        start_llama_attempt() {
            local gguf="$1"
            local ctx="$2"
            local mm_mode="$3"
            local label="$4"
            local mm_args=()
            if [ "${mm_mode}" = "cuda" ]; then
                mm_args=(--mmproj-device CUDA0)
            else
                mm_args=(--no-mmproj-offload)
            fi
            echo "[launch_go2_vlm] Starting Shiqi's CUDA Qwen3-VL-2B (${label}) on ${URL}..."
            CUDA_CACHE_PATH="${REPO_ROOT}/runtime/pure_vlm/cache/cuda" \
            XDG_CACHE_HOME="${REPO_ROOT}/runtime/pure_vlm/cache" \
            TMPDIR="${REPO_ROOT}/runtime/pure_vlm/tmp" \
            "${SERVER_BIN}" \
                -m "${gguf}" \
                --mmproj "${MMPROJ_GGUF}" \
                --host 127.0.0.1 \
                --port "${PORT}" \
                --alias qwen3vl-2b \
                --parallel 1 \
                -c "${ctx}" \
                -t 6 \
                -ngl 99 \
                --device CUDA0 \
                "${mm_args[@]}" \
                --cache-ram 0 \
                --cache-type-k q8_0 \
                --cache-type-v q8_0 \
                --image-min-tokens 64 \
                --image-max-tokens "${VLM_IMAGE_MAX_TOKENS:-384}" \
                -fa on \
                --log-colors off \
                >"${LOG_FILE}" 2>&1 &
            LLAMA_PID=$!

            for ((w=0; w<180; w++)); do
                if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
                    return 1
                fi
                if curl -sf --max-time 2 "${URL%/}/health" >/dev/null 2>&1; then
                    return 0
                fi
                sleep 0.5
            done
            kill "${LLAMA_PID}" 2>/dev/null || true
            return 2
        }

        READY=0
        if start_llama_attempt "${MODEL_GGUF}" "${VLM_CTX:-4096}" "cuda" "${QUANT} + FP16 mmproj"; then
            READY=1
        elif grep -qiE "out of memory|cudaMalloc failed|NvMapMemAlloc" "${LOG_FILE}" 2>/dev/null; then
            echo "[launch_go2_vlm] CUDA OOM with ${QUANT} (unified RAM tight alongside Nav2/SLAM) — retrying with low-VRAM fallback..." >&2
            Q4_GGUF="${MODEL_DIR}/Qwen3VL-2B-Instruct-Q4_K_M.gguf"
            FB_GGUF="${MODEL_GGUF}"
            FB_TAG="${QUANT}"
            if [ -f "${Q4_GGUF}" ]; then
                FB_GGUF="${Q4_GGUF}"
                FB_TAG="Q4_K_M"
            fi
            if start_llama_attempt "${FB_GGUF}" "2048" "cuda" "${FB_TAG} + FP16 mmproj, ctx=2048"; then
                READY=1
            elif grep -qiE "out of memory|cudaMalloc failed|NvMapMemAlloc" "${LOG_FILE}" 2>/dev/null; then
                echo "[launch_go2_vlm] Retrying ${FB_TAG} with CPU mmproj offload (--no-mmproj-offload) to bypass Jetson NvMap fragmentation..." >&2
                if start_llama_attempt "${FB_GGUF}" "2048" "cpu" "${FB_TAG} + CPU mmproj, ctx=2048"; then
                    READY=1
                fi
            fi
        fi

        if [ "${READY}" -ne 1 ]; then
            echo "[launch_go2_vlm] llama-server failed to start; tail of ${LOG_FILE}:" >&2
            tail -n 30 "${LOG_FILE}" >&2 || true
            exit 1
        fi
        echo "[launch_go2_vlm] CUDA Qwen3-VL-2B ready on ${URL} (log: ${LOG_FILE})."
    else
        echo "[launch_go2_vlm] Reusing running CUDA Qwen3-VL server at ${URL}."
    fi
fi

python3 "${REPO_ROOT}/ros2_rviz/go2_vlm_node.py" "${CLEAN_ARGS[@]}"
