#!/usr/bin/env bash
# Launch Unitree Go2 URDF (robot_state_publisher) + Camera & L1 LiDAR bridge + Foxglove or RViz2.
#
# Usage:
#   ./scripts/launch_go2_rviz.sh [--foxglove|--rviz|--both|--headless] [--foxglove-port 8766] [DDS_IFACE=enP8p1s0] [--mock]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/_go2_viz_common.sh"

parse_viz_args "$@"
IFACE="${POSITIONAL_ARGS[0]:-enP8p1s0}"
EXTRA_ARG="${POSITIONAL_ARGS[1]:-}"

select_viz_mode_if_needed

if [ ! -f /opt/ros/humble/setup.bash ]; then
    echo "Error: ROS 2 Humble not found at /opt/ros/humble/setup.bash" >&2
    exit 1
fi

set +u
source /opt/ros/humble/setup.bash
if [ -f /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash ]; then
    source /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash
fi
set -u

BRIDGE_ARGS=(--iface "${IFACE}" --enable-cmd-vel)
if [ "${IFACE}" = "--mock" ]; then
    BRIDGE_ARGS=(--mock --enable-cmd-vel)
    unset CYCLONEDDS_URI || true
else
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${IFACE}\" priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
    if [ -n "${EXTRA_ARG}" ]; then
        BRIDGE_ARGS+=("${EXTRA_ARG}")
    fi
fi

URDF_FILE="${REPO_ROOT}/ros2_rviz/go2_robot.urdf"
URDF_CONTENT="$(cat "${URDF_FILE}")"

echo "1/3 Starting robot_state_publisher with ${URDF_FILE}..."
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="${URDF_CONTENT}" &
RSP_PID=$!

echo "2/3 Starting Go2 ROS 2 sensor bridge (${BRIDGE_ARGS[*]})..."
python3 "${REPO_ROOT}/ros2_rviz/go2_rviz_bridge.py" "${BRIDGE_ARGS[@]}" &
BRIDGE_PID=$!

cleanup() {
    echo "Stopping Go2 sensor stack..."
    stop_foxglove_bridge
    kill -INT "${BRIDGE_PID}" "${RSP_PID}" 2>/dev/null || true
    sleep 0.5
    kill -TERM "${BRIDGE_PID}" "${RSP_PID}" 2>/dev/null || true
    wait "${BRIDGE_PID}" "${RSP_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 1.5
run_viz_frontend "${REPO_ROOT}/ros2_rviz/go2_sensors.rviz" "3/3 Go2 sensors active"
