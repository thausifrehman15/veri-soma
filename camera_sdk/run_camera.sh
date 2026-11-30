#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 -B /home/unitree/VLM_Go2/camera_sdk/go2_camera_reader.py --sdk-path /home/unitree/unitree_sdk2_python --interface enP8p1s0 "$@"
