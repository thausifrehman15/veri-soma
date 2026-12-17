#!/usr/bin/env bash
# Turnkey single-command autonomous flat-floor exploration & mapping launcher for Unitree Go2.
# Launches:
#   1/4 SLAM + EKF + Foxglove (:8766)
#   2/4 Qwen3-VL-2B semantic perception & /go2/fused_map (1 Hz)
#   3/4 Nav2 Live-SLAM navigation stack (planner + controller + recoveries, no AMCL/map_server)
#   4/4 Clean 3-state Nav2 Autonomous Explorer (unlimited duration by default until floor is mapped or Ctrl+C)
#
# Usage:
#   ./scripts/launch_go2_autonomous_site.sh [site_name | --site site_name] [--dry-run] [--max-duration-sec 0] [--min-battery-soc 5.0] [--reactive] [extra explorer flags...]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SITE_NAME="site"
USE_REACTIVE=0
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --site)
            SITE_NAME="${2:-site}"
            shift 2
            ;;
        --site=*)
            SITE_NAME="${1#*=}"
            shift
            ;;
        --reactive)
            USE_REACTIVE=1
            shift
            ;;
        --mode)
            REQ_MODE="${2:-belief}"
            case "${REQ_MODE}" in
                belief_graph)
                    EXTRA_ARGS+=(--mode belief --enable-topo-graph)
                    ;;
                belief_graph_chooser)
                    EXTRA_ARGS+=(--mode vlm_chooser --enable-topo-graph)
                    ;;
                *)
                    EXTRA_ARGS+=(--mode "${REQ_MODE}")
                    ;;
            esac
            shift 2
            ;;
        --*)
            EXTRA_ARGS+=("$1")
            shift
            ;;
        *)
            if [ "${SITE_NAME}" = "site" ] && [ ${#EXTRA_ARGS[@]} -eq 0 ]; then
                SITE_NAME="$1"
            else
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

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
SAFETY_PID=""
VLM_PID=""
NAV2_PID=""

cleanup() {
    trap - INT TERM EXIT
    echo ""
    echo "[site-launch] Stopping Go2 safely (publishing zero /cmd_vel and shutting down Nav2 + Safety + VLM + SLAM)..."
    timeout 2 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}" >/dev/null 2>&1 || true
    if [ -n "${NAV2_PID}" ] && kill -0 "${NAV2_PID}" 2>/dev/null; then
        pkill -INT -P "${NAV2_PID}" 2>/dev/null || true
        kill -INT "${NAV2_PID}" 2>/dev/null || true
    fi
    if [ -n "${SAFETY_PID}" ] && kill -0 "${SAFETY_PID}" 2>/dev/null; then
        kill -INT "${SAFETY_PID}" 2>/dev/null || true
    fi
    if [ -n "${VLM_PID}" ] && kill -0 "${VLM_PID}" 2>/dev/null; then
        kill -INT "${VLM_PID}" 2>/dev/null || true
    fi
    if [ -n "${SLAM_PID}" ] && kill -0 "${SLAM_PID}" 2>/dev/null; then
        kill -INT "${SLAM_PID}" 2>/dev/null || true
    fi
    sleep 1
    if [ -n "${NAV2_PID}" ] && kill -0 "${NAV2_PID}" 2>/dev/null; then
        pkill -TERM -P "${NAV2_PID}" 2>/dev/null || true
        kill -TERM "${NAV2_PID}" 2>/dev/null || true
    fi
    wait "${NAV2_PID}" 2>/dev/null || true
    wait "${SAFETY_PID}" 2>/dev/null || true
    wait "${VLM_PID}" 2>/dev/null || true
    wait "${SLAM_PID}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

mkdir -p /tmp/go2_site_launch_logs
MODE_LABEL="Live SLAM + Nav2 3-State Explorer (unlimited duration)"
if [ "${USE_REACTIVE}" -eq 1 ]; then
    MODE_LABEL="Legacy Reactive Explorer (--reactive)"
fi

echo "=================================================================="
echo "  VERI-SOMA Autonomous Flat-Floor Site Mapper"
echo "  Site Name  : ${SITE_NAME}"
echo "  Mode       : ${MODE_LABEL}"
echo "  DDS Iface  : ${IFACE}"
echo "  Logs       : /tmp/go2_site_launch_logs/"
echo "=================================================================="

echo "1/4 Starting SLAM + EKF + Foxglove (:8766)..."
"${REPO_ROOT}/scripts/launch_go2_slam_mapping.sh" --foxglove --ekf "" "${IFACE}" \
    >/tmp/go2_site_launch_logs/slam.log 2>&1 &
SLAM_PID=$!

echo "2/4 Starting Qwen3-VL-2B semantic perception & /go2/fused_map..."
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

if [ "${USE_REACTIVE}" -eq 1 ]; then
    echo "3/3 Launching legacy reactive autonomous explorer (auto-saving to maps/${SITE_NAME})..."
    python3 "${REPO_ROOT}/legacy/go2_vlm_explorer.py" \
        --explore-strategy two_phase \
        --min-battery-soc 5.0 \
        --auto-save-map "${SITE_NAME}" \
        "${EXTRA_ARGS[@]}" 2>&1 | tee /tmp/go2_site_launch_logs/explorer.log
    exit 0
fi

echo "3/5 Starting Standalone Safety Monitor (10 Hz, 0.5s /cmd_vel_nav deadman, sole /cmd_vel publisher)..."
python3 "${REPO_ROOT}/ros2_rviz/go2_safety_monitor.py" \
    --params-file "${REPO_ROOT}/ros2_rviz/go2_explorer_params.yaml" \
    >/tmp/go2_site_launch_logs/safety.log 2>&1 &
SAFETY_PID=$!

echo "4/5 Starting Gated Nav2 Live-SLAM navigation stack (/cmd_vel_nav -> go2_safety_monitor -> /cmd_vel)..."
ros2 launch "${REPO_ROOT}/ros2_rviz/launch_nav2_gated.py" \
    use_sim_time:=false \
    autostart:=true \
    params_file:="${REPO_ROOT}/ros2_rviz/nav2_go2_slam_params.yaml" \
    >/tmp/go2_site_launch_logs/nav2.log 2>&1 &
NAV2_PID=$!

echo "Waiting for Nav2 /navigate_to_pose action server (up to 25s)..."
for i in $(seq 1 25); do
    if ros2 action list 2>/dev/null | grep -qx "/navigate_to_pose"; then
        echo "Nav2 /navigate_to_pose ready after ${i}s!"
        break
    fi
    sleep 1
done

echo "4/4 Launching clean 3-state Nav2 Autonomous Explorer (auto-saving to maps/${SITE_NAME}; press Ctrl+C anytime to stop)..."
echo "    Full per-state log: /tmp/go2_active_run_logs/explorer_states.log"
echo "    Console mirror log: /tmp/go2_site_launch_logs/explorer.log"
echo "    Nav2 server log   : /tmp/go2_site_launch_logs/nav2.log"
python3 "${REPO_ROOT}/ros2_rviz/go2_nav2_explorer.py" \
    --max-duration-sec 0 \
    --min-battery-soc 5.0 \
    --auto-save-map "${SITE_NAME}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee /tmp/go2_site_launch_logs/explorer.log
