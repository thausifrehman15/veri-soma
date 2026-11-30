#!/usr/bin/env bash
# Launch the SOMA-Fuse ROS 2 Cognitive Agent Node alongside Stage 1 SLAM or Stage 2 Nav2.
#
# Examples:
#   # Stage 1 semantic + felt-hazard mapping (local Ollama on Jetson Orin):
#   OLLAMA_MAX_LOADED_MODELS=1 ./scripts/launch_go2_vlm.sh --mode map --model qwen2.5vl:3b
#
#   # Stage 2 natural-language navigation + calibrated oversight with trained PyTorch checkpoints:
#   ./scripts/launch_go2_vlm.sh --mode navigate --model go2-soma-vlm --map-yaml maps/room.yaml \
#       --cogfuse-ckpt checkpoints/cogfuse_world_model.pt --policy-ckpt checkpoints/oversight_policy.pt
#
#   # Remote GPU laptop (vLLM / Ollama / OpenAI-compatible):
#   ./scripts/launch_go2_vlm.sh --backend openai --url http://192.168.1.50:8000/v1 --model Qwen/Qwen2.5-VL-3B-Instruct
#
#   # Offline mock mode (no Ollama or robot needed):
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
