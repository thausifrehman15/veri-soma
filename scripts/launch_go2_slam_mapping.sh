#!/usr/bin/env bash
# Stage 1: Build a 2D SLAM map with L1 LiDAR while auto-capturing ArUco stations.
# Supports Foxglove Studio (headless RViz), RViz2 GUI, Both, or Headless-only.
#
# Defaults configured for:
#   ArUco DICT_6X6_250 · 60mm markers (0.06m) · Station IDs 0-4
#   ID 0 = Home / base station
#   IDs 1-4 = Navigation stations / landmarks
#
# Usage:
#   ./scripts/launch_go2_slam_mapping.sh [--foxglove|--rviz|--both|--headless] [--ekf] [--foxglove-port 8766] [MARKER_IDS=0,1,2,3,4] [DDS_IFACE=enP8p1s0] [ARUCO_DICT=DICT_6X6_250] [MARKER_SIZE=0.06]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/_go2_viz_common.sh"

USE_EKF=0
ENABLE_CMD_VEL=1
SLAM_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --ekf)
            USE_EKF=1
            shift
            ;;
        --no-cmd-vel)
            ENABLE_CMD_VEL=0
            shift
            ;;
        *)
            SLAM_ARGS+=("$1")
            shift
            ;;
    esac
done

parse_viz_args "${SLAM_ARGS[@]}"
MARKER_IDS="${POSITIONAL_ARGS[0]:-0,1,2,3,4}"
IFACE="${POSITIONAL_ARGS[1]:-enP8p1s0}"
ARUCO_DICT="${POSITIONAL_ARGS[2]:-DICT_6X6_250}"
MARKER_SIZE="${POSITIONAL_ARGS[3]:-0.06}"

select_viz_mode_if_needed

set +u
source /opt/ros/humble/setup.bash
if [ -f /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash ]; then
    source /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash
fi
set -u

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${IFACE}\" priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"

mkdir -p "${REPO_ROOT}/maps"
URDF_CONTENT="$(cat "${REPO_ROOT}/ros2_rviz/go2_robot.urdf")"

echo "1/4 Starting robot_state_publisher (Go2 URDF)..."
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="${URDF_CONTENT}" &
RSP_PID=$!

BRIDGE_EXTRA=()
EKF_PID=""
if [ "${ENABLE_CMD_VEL}" -eq 1 ]; then
    BRIDGE_EXTRA+=(--enable-cmd-vel)
fi
if [ "${USE_EKF}" -eq 1 ]; then
    BRIDGE_EXTRA+=(--use-ekf)
fi

echo "2/4 Starting Go2 SLAM + ArUco station capture bridge (iface=${IFACE}, dict=${ARUCO_DICT}, size=${MARKER_SIZE}m, ids='${MARKER_IDS}')..."
python3 "${REPO_ROOT}/ros2_rviz/go2_rviz_bridge.py" \
    --iface "${IFACE}" \
    --aruco-dict "${ARUCO_DICT}" \
    --marker-size "${MARKER_SIZE}" \
    --stations-yaml "maps/stations.yaml" \
    --marker-ids "${MARKER_IDS}" \
    --fresh-stations \
    "${BRIDGE_EXTRA[@]}" &
BRIDGE_PID=$!

if [ "${USE_EKF}" -eq 1 ]; then
    echo "2b/4 Starting robot_localization EKF (/go2/odom + /go2/imu -> odom->base_link TF)..."
    ros2 run robot_localization ekf_node --ros-args --params-file "${REPO_ROOT}/ros2_rviz/ekf_go2_params.yaml" &
    EKF_PID=$!
fi

echo "3/4 Starting slam_toolbox (online async SLAM)..."
ros2 launch slam_toolbox online_async_launch.py \
    use_sim_time:=false \
    slam_params_file:="${REPO_ROOT}/ros2_rviz/slam_toolbox_params.yaml" &
SLAM_PID=$!

cleanup() {
    echo "Stopping SLAM mapping stack..."
    stop_foxglove_bridge
    pkill -INT -P "${SLAM_PID}" 2>/dev/null || true
    kill -INT "${SLAM_PID}" "${BRIDGE_PID}" "${RSP_PID}" ${EKF_PID:+"${EKF_PID}"} 2>/dev/null || true
    sleep 1
    pkill -TERM -P "${SLAM_PID}" 2>/dev/null || true
    kill -TERM "${SLAM_PID}" "${BRIDGE_PID}" "${RSP_PID}" ${EKF_PID:+"${EKF_PID}"} 2>/dev/null || true
    wait "${SLAM_PID}" "${BRIDGE_PID}" "${RSP_PID}" ${EKF_PID:+"${EKF_PID}"} 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 2
run_viz_frontend \
    "${REPO_ROOT}/ros2_rviz/go2_slam.rviz" \
    "4/4 SLAM mapping active — drive Go2 around, then save in another terminal with ./scripts/save_go2_map.sh"
