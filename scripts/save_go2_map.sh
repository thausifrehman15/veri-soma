#!/usr/bin/env bash
# Save the live SLAM occupancy grid map (YAML + PGM) and display captured ArUco stations.
#
# Usage:
#   ./scripts/save_go2_map.sh [MAP_NAME=room] [DDS_IFACE=enP8p1s0]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MAP_NAME="${1:-room}"
IFACE="${2:-enP8p1s0}"

set +u
source /opt/ros/humble/setup.bash
if [ -f /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash ]; then
    source /home/unitree/unitree-stock/unitree_ros2/cyclonedds_ws/install/setup.bash
fi
set -u

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"${IFACE}\" priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"

mkdir -p "${REPO_ROOT}/maps"
MAP_PREFIX="${REPO_ROOT}/maps/${MAP_NAME}"

echo "Saving SLAM map to ${MAP_PREFIX}.yaml and ${MAP_PREFIX}.pgm..."
ros2 run nav2_map_server map_saver_cli -f "${MAP_PREFIX}" --ros-args -p save_map_timeout:=10.0

echo ""
echo "Map saved:"
ls -lh "${MAP_PREFIX}.yaml" "${MAP_PREFIX}.pgm"

if [ -f "${REPO_ROOT}/maps/stations.yaml" ]; then
    echo ""
    echo "Captured ArUco stations (${REPO_ROOT}/maps/stations.yaml):"
    cat "${REPO_ROOT}/maps/stations.yaml"
else
    echo ""
    echo "Note: No ArUco stations captured yet (${REPO_ROOT}/maps/stations.yaml does not exist)."
fi
