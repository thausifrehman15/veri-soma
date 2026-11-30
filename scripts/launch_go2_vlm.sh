#!/usr/bin/env bash
# Launch the VERI-SOMA ROS 2 Cognitive Agent Node alongside Stage 1 SLAM or Stage 2 Nav2 (powered by Qwen3-VL).
#
# Examples:
#   # Option A — Onboard CUDA llama.cpp (Qwen3-VL-2B Q8_0 + FP16 mmproj, compact 2D boxes + irregular floor Path):
#   ./scripts/launch_go2_vlm.sh --backend llama_cpp --url http://127.0.0.1:8080 --model qwen3vl-2b --mode map
#
#   # Option B — Stage 1 semantic + felt-hazard mapping (local Ollama Qwen3-VL-2B on Jetson Orin):
#   OLLAMA_MAX_LOADED_MODELS=1 ./scripts/launch_go2_vlm.sh --mode map --model qwen3-vl:2b
#
#   # Stage 2 natural-language navigation + calibrated oversight with trained PyTorch checkpoints:
#   ./scripts/launch_go2_vlm.sh --mode navigate --model qwen3-vl:2b --map-yaml maps/room.yaml \
#       --cogfuse-ckpt checkpoints/cogfuse_world_model.pt --policy-ckpt checkpoints/oversight_policy.pt
#
#   # Remote GPU laptop (vLLM / llama-server / OpenAI-compatible Qwen3-VL):
#   ./scripts/launch_go2_vlm.sh --backend openai --url http://192.168.1.50:8000/v1 --model Qwen/Qwen3-VL-2B-Instruct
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

exec python3 "${REPO_ROOT}/ros2_rviz/go2_vlm_node.py" "$@"
