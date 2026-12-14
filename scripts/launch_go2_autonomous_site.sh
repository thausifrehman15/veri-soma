#!/usr/bin/env bash
# Turnkey single-command autonomous flat-floor exploration & mapping launcher for Unitree Go2.
# Launches SLAM + EKF + Foxglove, Qwen3-VL-2B (/go2/fused_map), and two_phase autonomous mapping
# with automatic map + run-log saving on completion (no ArUco markers required).
#
# Usage:
#   ./scripts/launch_go2_autonomous_site.sh <site_name> [--dry-run] [--max-duration-sec 600] [--min-battery-soc 5.0] [extra go2_vlm_explorer flags...]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SITE_NAME="site"
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then
    SITE_NAME="$1"
    shift
fi

# Auto-detect active Go2 DDS interface (prefer enP8p1s0 / GO2_DDS_IFACE, else first UP non-loopback iface)
IFACE="${GO2_DDS_IFACE:-enP8p1s0}"
if ! ip link show "${IFACE}" >/dev/null 2>&1; then
    FALLBACK_IFACE="$(ip -o link show up 2>/dev/null | awk -F': ' '$2 != "lo" {print $2; exit}')"
    if [ -n "${FALLBACK_IFACE}" ]; then
        IFACE="${FALLBACK_IFACE}"
    fi
fi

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

SLAM_PID=""
VLM_PID=""

cleanup() {
    trap - INT TERM EXIT
    echo ""
    echo "[site-launch] Stopping Go2 safely (publishing zero /cmd_vel and shutting down background nodes)..."
    timeout 2 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}" >/dev/null 2>&1 || true
    if [ -n "${VLM_PID}" ] && kill -0 "${VLM_PID}" 2>/dev/null; then
        kill -INT "${VLM_PID}" 2>/dev/null || true
    fi
    if [ -n "${SLAM_PID}" ] && kill -0 "${SLAM_PID}" 2>/dev/null; then
        kill -INT "${SLAM_PID}" 2>/dev/null || true
    fi
    wait "${VLM_PID}" 2>/dev/null || true
    wait "${SLAM_PID}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

mkdir -p /tmp/go2_site_launch_logs
echo "=================================================================="
echo "  VERI-SOMA Autonomous Flat-Floor Site Mapper"
echo "  Site Name  : ${SITE_NAME}"
echo "  DDS Iface  : ${IFACE}"
echo "  Logs       : /tmp/go2_site_launch_logs/"
echo "=================================================================="

echo "1/3 Starting SLAM + EKF + Foxglove (:8766)..."
"${REPO_ROOT}/scripts/launch_go2_slam_mapping.sh" --foxglove --ekf "" "${IFACE}" \
    >/tmp/go2_site_launch_logs/slam.log 2>&1 &
SLAM_PID=$!

echo "2/3 Starting Qwen3-VL-2B semantic perception & /go2/fused_map..."
"${REPO_ROOT}/scripts/launch_go2_vlm.sh" --auto-map \
    >/tmp/go2_site_launch_logs/vlm.log 2>&1 &
VLM_PID=$!

echo "Waiting for /scan, /map, and /go2/vlm/scene to come online (up to 45s)..."
for i in $(seq 1 45); do
    TOPICS="$(ros2 topic list 2>/dev/null || true)"
    if echo "${TOPICS}" | grep -qx "/scan" && echo "${TOPICS}" | grep -qx "/map" && echo "${TOPICS}" | grep -qx "/go2/vlm/scene"; then
        echo "Core ROS 2 topics ready after ${i}s!"
        break
    fi
    sleep 1
done

echo "3/3 Launching two_phase autonomous explorer (auto-saving to maps/${SITE_NAME} on completion)..."
echo "    Full per-state log: /tmp/go2_active_run_logs/explorer_states.log"
echo "    Console mirror log: /tmp/go2_site_launch_logs/explorer.log"
python3 "${REPO_ROOT}/ros2_rviz/go2_vlm_explorer.py" \
    --explore-strategy two_phase \
    --min-battery-soc 5.0 \
    --auto-save-map "${SITE_NAME}" \
    "$@" 2>&1 | tee /tmp/go2_site_launch_logs/explorer.log
