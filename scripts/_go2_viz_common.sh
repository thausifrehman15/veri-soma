#!/usr/bin/env bash
# Shared visualization launcher helper for Unitree Go2 scripts.
# Supports selecting:
#   --foxglove   Headless on Go2 + Foxglove Bridge WebSocket (connect from laptop)
#   --rviz       RViz2 GUI window (headed)
#   --both       Foxglove Bridge + RViz2 GUI window
#   --headless   No GUI and no Foxglove Bridge (pure background stack)
#   --foxglove-port PORT   WebSocket port (default: 8766)
#
# When no visualization flag is passed in an interactive terminal, prompts 1-4.

VIZ_MODE="${VIZ_MODE:-}"
FOXGLOVE_PORT="${FOXGLOVE_PORT:-8766}"
FOXGLOVE_PID=""
POSITIONAL_ARGS=()

parse_viz_args() {
    POSITIONAL_ARGS=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --foxglove)
                VIZ_MODE="foxglove"
                shift
                ;;
            --rviz|--headed)
                VIZ_MODE="rviz"
                shift
                ;;
            --both)
                VIZ_MODE="both"
                shift
                ;;
            --headless)
                VIZ_MODE="headless"
                shift
                ;;
            --foxglove-port)
                FOXGLOVE_PORT="${2:-8766}"
                shift 2
                ;;
            --foxglove-port=*)
                FOXGLOVE_PORT="${1#*=}"
                shift
                ;;
            *)
                POSITIONAL_ARGS+=("$1")
                shift
                ;;
        esac
    done
}

select_viz_mode_if_needed() {
    if [ -n "${VIZ_MODE}" ]; then
        return
    fi
    local ip_hint
    ip_hint="$(hostname -I 2>/dev/null | awk '{print $1}')"
    ip_hint="${ip_hint:-<GO2_IP>}"

    if [ -t 0 ]; then
        echo ""
        echo "Select visualization mode:"
        echo "  1) Foxglove Bridge (headless RViz + Foxglove on ws://${ip_hint}:${FOXGLOVE_PORT}) [default]"
        echo "  2) RViz2 GUI (headed)"
        echo "  3) Both (Foxglove Bridge + RViz2 GUI)"
        echo "  4) Headless only (no RViz2, no Foxglove)"
        local choice=""
        read -r -p "Choice [1-4, default=1]: " choice || true
        case "${choice}" in
            2) VIZ_MODE="rviz" ;;
            3) VIZ_MODE="both" ;;
            4) VIZ_MODE="headless" ;;
            *) VIZ_MODE="foxglove" ;;
        esac
    else
        VIZ_MODE="foxglove"
    fi
}

start_foxglove_bridge() {
    # Curated whitelist covering Go2 URDF, SLAM map, self-filtered LiDAR, compressed ArUco camera,
    # captured station markers, Nav2 plans/costmaps, and core Unitree telemetry.
    local topic_wl="['/tf','/tf_static','/robot_description','/joint_states','/map','/map_metadata','/scan','/go2/.*','/odometry/filtered','/plan','/particle_cloud','/local_costmap/costmap','/global_costmap/costmap','/initialpose','/goal_pose','/cmd_vel','/lf/sportmodestate','/utlidar/(cloud_deskewed|robot_odom|imu|height_map)']"
    local client_wl="['/initialpose','/goal_pose','/cmd_vel','/clicked_point','/go2/vlm/command','/go2/vlm/human_response']"

    echo "Starting foxglove_bridge on ws://0.0.0.0:${FOXGLOVE_PORT}..."
    ros2 launch foxglove_bridge foxglove_bridge_launch.xml \
        port:="${FOXGLOVE_PORT}" \
        address:=0.0.0.0 \
        num_threads:=2 \
        send_buffer_limit:=50000000 \
        topic_whitelist:="${topic_wl}" \
        client_topic_whitelist:="${client_wl}" &
    FOXGLOVE_PID=$!

    local ips
    ips="$(hostname -I 2>/dev/null | xargs)"
    echo ""
    echo "=================================================================="
    echo "  Foxglove Bridge ready!"
    for ip in ${ips}; do
        echo "  Connect in Foxglove Studio:  ws://${ip}:${FOXGLOVE_PORT}"
    done
    echo "  Layout file to import:       ${REPO_ROOT}/ros2_rviz/go2_foxglove_layout.json"
    echo "=================================================================="
    echo ""
}

stop_foxglove_bridge() {
    if [ -n "${FOXGLOVE_PID}" ]; then
        pkill -INT -P "${FOXGLOVE_PID}" 2>/dev/null || true
        kill -INT "${FOXGLOVE_PID}" 2>/dev/null || true
        sleep 0.5
        pkill -TERM -P "${FOXGLOVE_PID}" 2>/dev/null || true
        kill -TERM "${FOXGLOVE_PID}" 2>/dev/null || true
        wait "${FOXGLOVE_PID}" 2>/dev/null || true
        FOXGLOVE_PID=""
    fi
}

run_viz_frontend() {
    local rviz_cfg="$1"
    local banner="$2"

    case "${VIZ_MODE}" in
        foxglove)
            start_foxglove_bridge
            echo "${banner} (running headless with Foxglove; press Ctrl+C to stop)"
            wait "${FOXGLOVE_PID}"
            ;;
        both)
            start_foxglove_bridge
            echo "${banner} (launching RViz2 GUI alongside Foxglove...)"
            rviz2 -d "${rviz_cfg}"
            ;;
        headless)
            echo "${banner} (running headless without RViz2 or Foxglove; press Ctrl+C to stop)"
            # Interruptible wait so SIGINT/SIGTERM triggers cleanup immediately
            sleep infinity &
            wait $!
            ;;
        rviz|*)
            echo "${banner} (launching RViz2 GUI with ${rviz_cfg}...)"
            rviz2 -d "${rviz_cfg}"
            ;;
    esac
}
