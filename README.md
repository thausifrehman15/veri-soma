# Go2 SLAM & Nav2 Base Stack (VLM-Ready)

Standalone **Unitree Go2 Edu** ROS 2 Humble SLAM mapping, hybrid self-localization, autonomous Nav2 navigation, and 3-axis ArUco station docking stack—extracted cleanly without any manipulator/armbot dependencies as the navigation & perception foundation for VLM (Vision-Language Model) projects.

## Key Capabilities

- **Motion-Deskewed L1 LiDAR & Self-Filtering** (`ros2_rviz/go2_rviz_bridge.py`):
  - Subscribes natively to `/utlidar/cloud_deskewed`, `/utlidar/robot_odom`, `/lf/sportmodestate`, and `/lf/lowstate` (all 12 leg joints animating `go2_robot.urdf`).
  - Strips Go2's ~95% zero-padded `(0, 0, 0)` cloud points, removes Go2's own legs/body (`filter_robot_self_points`), and filters walls **relative to `robot_odom.z`** (`extract_wall_points_odom`) so vertical odometry drift never starves `/scan`.
  - Publishes `RELIABLE` `/scan` with synchronized TF timestamps + a `0.35 s` keepalive heartbeat so AMCL's `map -> odom` transform never stalls.
- **Hybrid 3-Stage Self-Localization** (`ros2_rviz/global_localizer.py`, `ros2_rviz/go2_rviz_bridge.py`):
  1. **Stage 1A:** Instant ArUco landmark lock (`DICT_6X6_250`, `60 mm`) when facing a mapped station.
  2. **Stage 1B:** Passive 2D LiDAR distance-field global scan match (~150–250 ms) with symmetry rejection.
  3. **Stage 2 / 3:** Gentle 360° look-around spin fallback + continuous ArUco drift/kidnap watchdog + `/go2/relocalize` trigger service.
- **Tuned Nav2 Autonomous Navigation** (`ros2_rviz/nav2_go2_params.yaml`, `ros2_rviz/go2_nav_bt.xml`):
  - True Unitree Go2 rectangular footprint (`0.72 m × 0.38 m`), `inf_is_valid: true` dynamic obstacle clearing, `0.70 m/s` Regulated Pure Pursuit controller, IMU heading hold, and a back-up-first occlusion recovery Behavior Tree.
- **3-Axis Holonomic ArUco Station Docking** (`ros2_rviz/aruco_docking.py`, `scripts/go2_goto_marker.py`):
  - Visually servos `(vx, vy, vyaw)` with LiDAR front/left/right guards and Go2 standing-to-trot deadband floors (`|vyaw| >= 0.45`, `|vy| >= 0.22`) so Go2 stands squarely in front of target markers.
- **Flexible Visualization** (`scripts/_go2_viz_common.sh`):
  - `--foxglove` (headless on Go2 + `foxglove_bridge` WebSocket on port `8766` with one-click layout `ros2_rviz/go2_foxglove_layout.json`), `--rviz`, `--both`, or `--headless`.

---

## Directory Structure

```
go2_slam_vlm/
├── backend/
│   ├── interfaces.py                # RobotPose, RobotMotionCommand, CameraFrame, LidarScan protocols
│   ├── unitree_base.py              # Go2 SDK2 DDS channel + HeadingHoldController
│   ├── unitree_camera.py            # Go2 VideoClient adapter & JPEG decoder
│   ├── unitree_lidar.py             # Zero-copy PointCloud2 parser & L1 LiDAR adapter
│   └── aruco_navigation.py          # ArUco DICT_6X6_250 (60 mm) detector & pose estimation
├── ros2_rviz/
│   ├── go2_rviz_bridge.py           # Multi-threaded ROS 2 Humble bridge (LiDAR, camera, TF, /cmd_vel, self-loc)
│   ├── go2_camera_worker.py         # Isolated SDK2 VideoClient subprocess (no CycloneDDS collision)
│   ├── go2_motion_worker.py         # Isolated SDK2 SportClient /cmd_vel subprocess (0.6 s deadman)
│   ├── global_localizer.py          # 2D LiDAR distance-field global localizer + drift watchdog
│   ├── aruco_docking.py             # 3-axis holonomic ArUco docking controller
│   ├── go2_robot.urdf               # 12-DOF Go2 URDF + utlidar_lidar & front_camera frames
│   ├── slam_toolbox_params.yaml     # Online async SLAM configuration
│   ├── nav2_go2_params.yaml         # AMCL + Regulated Pure Pursuit Nav2 configuration
│   ├── go2_nav_bt.xml               # Back-up-first Nav2 Behavior Tree
│   ├── go2_foxglove_layout.json     # Preconfigured Foxglove Studio layout
│   ├── go2_slam.rviz                # RViz2 SLAM/Nav2 view
│   └── go2_sensors.rviz             # RViz2 sensor-only view
├── scripts/
│   ├── _go2_viz_common.sh           # Shared Foxglove / RViz2 / Both / Headless launcher
│   ├── launch_go2_rviz.sh           # Live Go2 URDF + Camera + self-filtered L1 LiDAR
│   ├── launch_go2_slam_mapping.sh   # Stage 1: L1 LiDAR SLAM mapping + ArUco station capture
│   ├── save_go2_map.sh              # Save SLAM map to maps/<name>.{pgm,yaml}
│   ├── launch_go2_nav.sh            # Stage 2: Autonomous Nav2 + hybrid self-localization
│   ├── go2_goto_marker.py           # CLI/interactive Nav2 station dispatcher + 3-axis ArUco docking
│   └── go2_telemetry_logger.py      # Motion-gated LiDAR + IMU + map-frame pose logger (JSONL/CSV)
├── maps/                            # Saved maps & stations.yaml (gitignored)
├── tests/
│   └── test_go2_slam_nav.py         # Unit tests
└── requirements.txt
```

---

## Quick Start

### 1. Stage 1 — Build a SLAM Map & Capture ArUco Landmarks
```bash
# Headless on Go2 + Foxglove Studio on laptop (ws://<GO2_IP>:8766)
./scripts/launch_go2_slam_mapping.sh --foxglove
```
Drive Go2 around the environment so L1 LiDAR maps the walls and the front camera captures ArUco landmarks (saved automatically to `maps/stations.yaml`). In a second terminal, save the occupancy map:
```bash
./scripts/save_go2_map.sh room enP8p1s0
```

### 2. Stage 2 — Autonomous Navigation & Self-Localization
Stop Stage 1 (`Ctrl+C`), then launch Nav2:
```bash
./scripts/launch_go2_nav.sh --foxglove room enP8p1s0

# Optional flags:
#   --no-spin-localize       Strictly passive self-localization at startup
#   --start-station 0        Seed AMCL directly at Station ID 0
#   --rviz | --both | --headless
```

### 3. Send Navigation Goals (CLI, Interactive, or Foxglove)
```bash
source /opt/ros/humble/setup.bash

# List captured stations & wall-safe goal coordinates
python3 scripts/go2_goto_marker.py --list

# Interactive dispatcher (type station IDs live, e.g. "3" or "0 2 3")
python3 scripts/go2_goto_marker.py --interactive

# Single station or multi-station route
python3 scripts/go2_goto_marker.py --station 2
python3 scripts/go2_goto_marker.py --route 0 1 2 3 0

# Trigger fresh global self-localization anytime without restarting Nav2
ros2 service call /go2/relocalize std_srvs/srv/Trigger {}
```

### 4. Log Live LiDAR + IMU + Map Pose (While Moving)
Run in another terminal while SLAM or Nav2 is active to record synchronized 2D/3D LiDAR, Go2 body IMU, and `map -> base_link` pose whenever Go2 moves:
```bash
source /opt/ros/humble/setup.bash
# Writes JSONL to logs/go2_telemetry_<timestamp>.jsonl whenever Go2 moves:
python3 scripts/go2_telemetry_logger.py

# With flat CSV summary + 10 Hz cap + downsampled 3D cloud:
python3 scripts/go2_telemetry_logger.py --out logs/run1.jsonl --csv logs/run1.csv --hz 10 --include-3d-cloud

# Stream raw JSON lines to stdout (for piping into a VLM process):
python3 scripts/go2_telemetry_logger.py --stdout-json --no-file
```

### 5. Live Sensors Only (No SLAM/Nav2)
```bash
./scripts/launch_go2_rviz.sh --foxglove enP8p1s0
# Offline mock test (no Go2 hardware required):
./scripts/launch_go2_rviz.sh --rviz --mock
```

---

## VLM Integration Interface (ROS 2 Topics & Services)

When adding a Vision-Language Model (VLM) node or agent on top of this stack, plug directly into these live ROS 2 Humble interfaces:

| Interface | Type | Direction for VLM Agent | Purpose |
|---|---|---|---|
| `/go2/camera/image_raw` | `sensor_msgs/Image` | Subscribe | Live front HD RGB camera frames (`front_camera`) |
| `/go2/camera/image_raw/compressed` | `sensor_msgs/CompressedImage` | Subscribe | Lightweight JPEG frames for remote/API VLMs |
| `/go2/camera/aruco_image/compressed` | `sensor_msgs/CompressedImage` | Subscribe | Annotated camera feed with ArUco boxes & distances |
| `/go2/aruco_detections` | `std_msgs/String` (JSON) | Subscribe | Live detected marker IDs, `cx_norm`, `tz`, `lateral_m` |
| `/scan` | `sensor_msgs/LaserScan` | Subscribe | 360° self-filtered, `robot_z`-relative 2D obstacle ranges |
| `/go2/lidar/points` | `sensor_msgs/PointCloud2` | Subscribe | Self-filtered 3D point cloud in `base_link` |
| `/map` | `nav_msgs/OccupancyGrid` | Subscribe | Saved static map (or live SLAM map in Stage 1) |
| `/go2/odom` + `/tf` (`map -> base_link`) | `nav_msgs/Odometry` / `TF2` | Subscribe | Robot pose + body-frame velocity |
| `/goal_pose` | `geometry_msgs/PoseStamped` | Publish | Send semantic navigation goals in `map` frame to Nav2 |
| `/cmd_vel` | `geometry_msgs/Twist` | Publish | Direct body velocity override (`vx, vy, vyaw`, `0.6 s` deadman) |
| `/go2/relocalize` | `std_srvs/srv/Trigger` | Call | Trigger on-demand ArUco + 2D LiDAR self-localization |

---

## Run Unit Tests
```bash
source /opt/ros/humble/setup.bash
python3 -m unittest discover -s tests -v
```
