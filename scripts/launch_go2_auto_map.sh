#!/usr/bin/env bash
# Launch the brisk, VLM-guided autonomous office & corridor-loop mapper for Unitree Go2.
# Run in Terminal 3 while Terminal 1 runs launch_go2_slam_mapping.sh and Terminal 2 runs launch_go2_vlm.sh --auto-map.
#
# Examples:
#   # Dry-run check (logs decisions without moving the robot):
#   ./scripts/launch_go2_auto_map.sh --dry-run
#
#   # Brisk continuous office & corridor-loop mapping (default: 0.45 m/s cruise, 0.72 rad/s turns):
#   ./scripts/launch_go2_auto_map.sh
#
#   # Faster hallway sweep (0.55 m/s):
#   ./scripts/launch_go2_auto_map.sh --max-vx 0.55 --max-duration-sec 300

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

CLEAN_ARGS=()
for arg in "$@"; do
    if [[ -n "${arg//[[:space:]]/}" ]]; then
        CLEAN_ARGS+=("${arg}")
    fi
done

exec python3 "${REPO_ROOT}/ros2_rviz/go2_vlm_explorer.py" "${CLEAN_ARGS[@]}"
