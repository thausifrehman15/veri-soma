#!/usr/bin/env bash
# Stage 2: Launch autonomous Nav2 localization & navigation on the saved SLAM map.
# Supports Foxglove Studio (headless RViz), RViz2 GUI, Both, or Headless-only.
#
# Usage:
#   ./scripts/launch_go2_nav.sh [--foxglove|--rviz|--both|--headless] [--foxglove-port 8766] [--start-station ID] [--no-spin-localize] [MAP_NAME=room] [DDS_IFACE=enP8p1s0]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${REPO_ROOT}/scripts/_go2_viz_common.sh"

START_STATION=""
SPIN_LOCALIZE=1
USE_EKF=0
NAV_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --start-station)
            START_STATION="${2:-}"
            shift 2
            ;;
        --start-station=*)
            START_STATION="${1#*=}"
            shift
            ;;
        --no-spin-localize)
            SPIN_LOCALIZE=0
            shift
            ;;
        --spin-localize)
            SPIN_LOCALIZE=1
            shift
            ;;
        --ekf)
            USE_EKF=1
            shift
            ;;
        *)
            NAV_ARGS+=("$1")
            shift
            ;;
    esac
done

parse_viz_args "${NAV_ARGS[@]}"
MAP_NAME="${POSITIONAL_ARGS[0]:-room}"
IFACE="${POSITIONAL_ARGS[1]:-enP8p1s0}"
MAP_YAML="${REPO_ROOT}/maps/${MAP_NAME}.yaml"

if [ ! -f "${MAP_YAML}" ]; then
    echo "Error: Map file not found: ${MAP_YAML}" >&2
    echo "First map the area with ./scripts/launch_go2_slam_mapping.sh and save with ./scripts/save_go2_map.sh ${MAP_NAME}" >&2
    exit 1
fi

select_viz_mode_if_needed

set +u
source /opt/ros/humble/setup.bash
if [ -f /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash ]; then
    source /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash
fi
set -u

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${IFACE}\" priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"

URDF_CONTENT="$(cat "${REPO_ROOT}/ros2_rviz/go2_robot.urdf")"

echo "1/4 Starting robot_state_publisher (Go2 URDF)..."
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="${URDF_CONTENT}" &
RSP_PID=$!

echo "2/4 Starting Go2 bridge with /cmd_vel -> SportClient (IMU heading-hold + Hybrid ArUco & 2D LiDAR self-localization)..."
BRIDGE_EXTRA=(--map-yaml "${MAP_YAML}")
EKF_PID=""
if [ "${SPIN_LOCALIZE}" -eq 1 ]; then
    BRIDGE_EXTRA+=(--spin-localize)
fi
if [ -n "${START_STATION}" ]; then
    BRIDGE_EXTRA+=(--start-station "${START_STATION}")
fi
if [ "${USE_EKF}" -eq 1 ]; then
    BRIDGE_EXTRA+=(--use-ekf)
fi
python3 "${REPO_ROOT}/ros2_rviz/go2_rviz_bridge.py" \
    --iface "${IFACE}" \
    --aruco-dict "DICT_6X6_250" \
    --marker-size "0.06" \
    --stations-yaml "maps/stations.yaml" \
    --enable-cmd-vel \
    --no-capture \
    --auto-localize \
    "${BRIDGE_EXTRA[@]}" &
BRIDGE_PID=$!

if [ "${USE_EKF}" -eq 1 ]; then
    echo "2b/4 Starting robot_localization EKF (/go2/odom + /go2/imu -> odom->base_link TF)..."
    ros2 run robot_localization ekf_node --ros-args --params-file "${REPO_ROOT}/ros2_rviz/ekf_go2_params.yaml" &
    EKF_PID=$!
fi

echo "3/4 Starting Nav2 (AMCL + map_server + planner + controller) with ${MAP_YAML}..."
ros2 launch nav2_bringup bringup_launch.py \
    use_sim_time:=false \
    use_composition:=False \
    autostart:=true \
    map:="${MAP_YAML}" \
    params_file:="${REPO_ROOT}/ros2_rviz/nav2_go2_params.yaml" &
NAV2_PID=$!

cleanup() {
    echo "Stopping Nav2 autonomous navigation stack..."
    stop_foxglove_bridge
    pkill -INT -P "${NAV2_PID}" 2>/dev/null || true
    kill -INT "${NAV2_PID}" "${BRIDGE_PID}" "${RSP_PID}" ${EKF_PID:+"${EKF_PID}"} 2>/dev/null || true
    sleep 1
    pkill -TERM -P "${NAV2_PID}" 2>/dev/null || true
    kill -TERM "${NAV2_PID}" "${BRIDGE_PID}" "${RSP_PID}" ${EKF_PID:+"${EKF_PID}"} 2>/dev/null || true
    wait "${NAV2_PID}" "${BRIDGE_PID}" "${RSP_PID}" ${EKF_PID:+"${EKF_PID}"} 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 3
run_viz_frontend \
    "${REPO_ROOT}/ros2_rviz/go2_slam.rviz" \
    "4/4 Nav2 autonomous navigation active — send goals via scripts/go2_goto_marker.py or Foxglove/RViz2"
