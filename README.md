# VERI-SOMA: Physically Verified Somatic-Semantic Mapping & Calibrated Oversight for Quadruped Navigation

**VERI-SOMA** (*Physically **Veri**fied **Soma**tic-Semantic Mapping and Calibrated Oversight*) is a **Unitree Go2 Edu** ROS 2 Humble stack unifying **motion-deskewed L1 LiDAR SLAM**, **hybrid ArUco/LiDAR self-localization**, **Nav2 autonomous navigation**, **full body IMU + EKF fusion**, and **LiDAR-verified onboard Small VLM semantic mapping & human oversight** for **Jetson Orin (16 GB)** deployment and dual-model training.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Hardware["Unitree Go2 Edu Sensors"]
        LIDAR["/utlidar/cloud_deskewed + /utlidar/robot_odom"]
        SPORT["/lf/sportmodestate (Trunk IMU + Body Velocity)"]
        CAM["VideoClient (go2_camera_worker.py)"]
    end

    subgraph BaseStack["ROS 2 Bridge + IMU/EKF + SLAM/Nav2"]
        BRIDGE["go2_rviz_bridge.py\n/scan, /go2/odom, /go2/imu, /go2/cmd_vel_applied"]
        EKF["robot_localization ekf_node (--ekf)\nodom -> base_link TF"]
        SLAM["slam_toolbox (Stage 1)\nor Nav2 + AMCL (Stage 2)"]
    end

    subgraph VERISOMA["VERI-SOMA Cognitive Agent (go2_vlm_node.py)"]
        MON["3-Channel Uncertainty Monitors\nu_imu (slip/tilt/blur) · u_geo (AMCL/LiDAR) · u_sem (VLM)"]
        WM["Model 1A: CogFuseWorldModel (PyTorch)\n2s Risk Prediction · Modality Trust · Disagreement D_t"]
        VLM["Model 2: Pluggable Small VLM\nOllama (qwen2.5vl:3b / go2-soma-vlm) · OpenAI API · Mock"]
        RL["Model 1B: OversightPolicyNet (CQL-RL)\n+ Deterministic IMU/LiDAR SafetyShield"]
        MAP["Shared Metric-Semantic-Hazard Map\nmaps/semantic_map.yaml + /go2/vlm/markers"]
    end

    subgraph HRI["Human-Robot Shared Situation Awareness"]
        FOX["Foxglove Studio (:8766)\n3D Semantic + Felt-Hazard Markers"]
        CLI["scripts/go2_vlm_cli.py\nNL Goals · Q&A · Explainable Situation Cards"]
    end

    LIDAR --> BRIDGE
    SPORT --> BRIDGE
    CAM --> BRIDGE
    BRIDGE --> EKF --> SLAM
    BRIDGE --> MON
    SLAM --> MON
    MON --> WM
    MON -->|"IMU-gated stable frame"| VLM
    VLM --> WM --> RL
    RL -->|"/goal_pose"| SLAM
    RL -->|"Situation Card"| CLI
    CLI -->|"approve / mark_hazard / override"| MAP
    WM -->|"felt IMU slip / VLM hazard"| MAP
    MAP --> FOX
    MAP --> RL
```

---

## Key Capabilities

1. **Motion-Deskewed L1 LiDAR & Self-Filtered 2D/3D Mapping** (`ros2_rviz/go2_rviz_bridge.py`):
   - Strips ~95% zero-padded `(0,0,0)` points, cuts out Go2's legs/trunk, extracts walls relative to `robot_odom.z`, and publishes `RELIABLE` `/scan` with a `0.35 s` keepalive so AMCL's `map -> odom` TF never stalls.
2. **Standardized Trunk IMU, Leg-Slip Residuals & Optional EKF** (`ros2_rviz/ekf_go2_params.yaml`):
   - Publishes `sensor_msgs/Imu` on `/go2/imu` (`imu_link`), commanded twist on `/go2/cmd_vel_applied` (for exact `|v_cmd - v_actual|` leg-slip tracking), non-zero `/go2/odom` covariances, and optional `--ekf` fusion via `robot_localization`.
3. **Hybrid 3-Stage Self-Localization & 3-Axis ArUco Docking** (`ros2_rviz/global_localizer.py`, `ros2_rviz/aruco_docking.py`):
   - Instant ArUco station lock (`DICT_6X6_250`, `60 mm`), ~200 ms passive 2D LiDAR likelihood-field scan matching with 180° symmetry rejection, 360° active spin fallback, and holonomic `(vx, vy, vyaw)` station centering.
4. **VERI-SOMA: Physically Verified Office Mapping, Straight Pathways & Calibrated Oversight** (`vlm/`, `ros2_rviz/go2_vlm_node.py`):
   - **Live Office Semantic Twin + Straight Pathways**: Maps `chair`, `table`, `desk`, `sofa`, `tv`, `monitor`, `whiteboard`, `cabinet`, **`door` (`open` vs. `closed` fused with 2D LiDAR beam depth)**, **`person` (`standing`/`sitting`/`walking` + `(x, y)` coordinates)**, **straight office pathway centerlines** (`LINE_STRIP` + direction arrows extracted from parallel 2D LiDAR walls), and auto-clusters **Room Zones** (`lounge_area`, `meeting_room`, `office_workstation`) in `maps/semantic_map.yaml` and Foxglove 3D.
   - **4-Stage Anti-Hallucination & Multi-Frame Confirmation**: Filters every VLM detection via strict label whitelist + confidence floor (`>=0.80`), horizontal spatial NMS (`|dx_norm| < 0.13`), 2D LiDAR existence & doorway-flank verification (`verify_and_filter_vlm_objects`), and a 2-frame spatial confirmation buffer (`--min-confirm-obs 2`, motion-only keyframes `--periodic-sec 0`).
   - **IMU Motion-Blur & Tilt Gating**: Prevents feeding motion-blurred frames during rapid yaw turns (`|gyro_z| > 0.35 rad/s`) and enforces hard `SAFE_HOLD` on unsafe tilt (`>= 22°`).
   - **Body-to-Mind Loop**: Automatically stamps *felt* IMU floor slip (`slippery_floor`) and *LiDAR-invisible* VLM detections (`glass_barrier`, `cable_clutter`) as persistent **Dynamic Hazard Zones** in `maps/semantic_map.yaml` and Foxglove (`/go2/vlm/markers`).
   - **Explainable Human Oversight**: Emits structured **Modality Attribution Situation Cards** (`/go2/vlm/situation_card`) whenever cross-modal disagreement $D_t$ or path risk is high, allowing one-key human confirmation/override.
5. **Train Your Own Models (`training/`)**:
   - **Model 1 (Trains locally on Jetson Orin in < 1 min)**: Self-supervised PyTorch `CogFuseWorldModel` (with post-hoc temperature scaling for low ECE) + Offline Conservative Q-Learning (`CQL-DQN`) `OversightPolicyNet`.
   - **Model 2 (Trains on external 16–24 GB GPU -> deploys to Jetson Orin Ollama)**: 4-bit QLoRA fine-tuning of `Qwen2.5-VL-3B-Instruct` on recorded low-viewpoint Go2 frames + IMU/LiDAR context.

---

## Directory Structure

```text
go2_slam_vlm/
├── backend/                         # Unitree SDK2 DDS, camera, L1 LiDAR, and ArUco adapters
├── vlm/                             # VERI-SOMA core package (ROS-independent & unit-tested)
│   ├── vlm_client.py                # Pluggable Ollama / OpenAI-compatible / Mock VLM HTTP client
│   ├── sensor_context.py            # IMU stability, AMCL/LiDAR uncertainty, disagreement & projection
│   ├── semantic_map.py              # Shared Metric-Semantic-Hazard world model (maps/semantic_map.yaml)
│   └── cogfuse_model.py             # PyTorch CogFuseWorldModel + OversightPolicyNet + SafetyShield
├── ros2_rviz/
│   ├── go2_rviz_bridge.py           # ROS 2 Humble bridge (LiDAR, camera, /go2/imu, /go2/odom, self-loc)
│   ├── go2_vlm_node.py              # VERI-SOMA ROS 2 cognitive agent & human oversight node
│   ├── ekf_go2_params.yaml          # robot_localization 2D EKF config (--ekf)
│   ├── slam_toolbox_params.yaml     # Online async 2D SLAM config
│   ├── nav2_go2_params.yaml         # AMCL + Regulated Pure Pursuit + Back-up-first BT config
│   ├── global_localizer.py          # Fast 2D Gaussian distance-field global scan matcher
│   ├── aruco_docking.py             # 3-axis holonomic ArUco docking controller
│   └── go2_robot.urdf               # 12-DOF Go2 URDF (base_link, utlidar_lidar, front_camera, imu_link)
├── scripts/
│   ├── launch_go2_slam_mapping.sh   # Stage 1: L1 LiDAR SLAM + ArUco capture [--ekf]
│   ├── save_go2_map.sh              # Save SLAM map to maps/<name>.{pgm,yaml}
│   ├── launch_go2_nav.sh            # Stage 2: Autonomous Nav2 + self-localization [--ekf]
│   ├── launch_go2_vlm.sh            # Launch VERI-SOMA VLM node (ollama | openai | mock)
│   ├── go2_vlm_cli.py               # Interactive HRI operator console (NL goals, Q&A, Situation Cards)
│   ├── go2_soma_recorder.py         # Synchronized 20Hz IMU + slip + LiDAR + keyframe episode recorder
│   ├── go2_goto_marker.py           # Deterministic Nav2 ArUco station dispatcher
│   └── go2_telemetry_logger.py      # Motion-gated JSONL/CSV telemetry logger
├── training/
│   ├── dataset_utils.py             # Episode loader, synthetic scenario generator & ECE metric
│   ├── train_cogfuse.py             # Train Model 1A: PyTorch CogFuseWorldModel (Orin or GPU)
│   ├── train_oversight_rl.py        # Train Model 1B: Offline CQL-DQN + LinUCB Oversight Policy
│   ├── export_vlm_dataset.py        # Export Go2 keyframes + telemetry into multimodal SFT JSONL
│   ├── train_vlm_qlora.py           # Train Model 2: 4-bit QLoRA Qwen2.5-VL-3B (external GPU)
│   ├── Modelfile.go2_vlm            # Ollama Modelfile for deploying Go2-SOMA-VLM on Jetson Orin
│   ├── requirements_gpu.txt         # Isolated venv dependencies for external GPU QLoRA training
│   └── evaluate_ablation.py         # Generate conference Markdown/JSON ablation tables
└── tests/
    ├── test_go2_slam_nav.py         # Base SLAM, Nav2, URDF, localizer & docking tests
    └── test_go2_vlm_imu.py          # VERI-SOMA IMU, EKF, VLM, disagreement, PyTorch & ablation tests
```

---

## Quick Start

### 1. Stage 1 — SLAM Mapping + Optional EKF + Semantic/Hazard Tagging

```bash
# Terminal 1: Start L1 LiDAR SLAM + IMU/Odom EKF + Foxglove WebSocket (:8766)
./scripts/launch_go2_slam_mapping.sh --foxglove --ekf

# Terminal 2 (optional): Run VERI-SOMA in passive IMU-gated semantic + pathway mapping mode
# Uses qwen2.5vl:3b (~3.0 GB), 392px ViT patch width, LiDAR verification, and 2-frame confirmation (--reset-map clears prior map):
OLLAMA_MAX_LOADED_MODELS=1 ./scripts/launch_go2_vlm.sh --mode map --model qwen2.5vl:3b --reset-map

# Terminal 3: Save occupancy grid when finished walking the area
./scripts/save_go2_map.sh room enP8p1s0
```
ArUco stations save automatically to `maps/stations.yaml`, while VLM landmarks and felt IMU hazards save to `maps/semantic_map.yaml`.

---

### 2. Stage 2 — Autonomous Nav2 + Natural-Language Control & Calibrated Oversight

```bash
# Terminal 1: Launch Nav2 + Hybrid Self-Localization + EKF
./scripts/launch_go2_nav.sh --foxglove --ekf room enP8p1s0

# Terminal 2: Launch VERI-SOMA Cognitive Agent (loads trained PyTorch models if present)
./scripts/launch_go2_vlm.sh \
    --mode navigate \
    --model qwen2.5vl:3b \
    --map-yaml maps/room.yaml \
    --cogfuse-ckpt checkpoints/cogfuse_world_model.pt \
    --policy-ckpt checkpoints/oversight_policy.pt

# Terminal 3: Open Interactive Operator Console (NL goals, Q&A, and Situation Card responses)
source /opt/ros/humble/setup.bash
python3 scripts/go2_vlm_cli.py
```

Inside `go2_vlm_cli.py`, you can type:
- `what do you see ahead?` — fused RGB + 6-sector LiDAR + IMU posture/slip Q&A
- `go to the wooden desk` or `go to station 2` — resolves against `semantic_map.yaml` + `stations.yaml`, checks the corridor against stamped hazard zones, and dispatches a wall-safe `/goal_pose` to Nav2
- `:a` (`approve`), `:h` (`mark_hazard`), `:o` (`override_safe`), `:hold` — respond to **Explainable Situation Cards** whenever cross-modal disagreement escalates to human oversight

**Offloading VLM to a Remote Laptop/Server GPU (Optional):**
```bash
./scripts/launch_go2_vlm.sh --backend openai --url http://<SERVER_IP>:8000/v1 --model Qwen/Qwen2.5-VL-3B-Instruct
```

---

### 3. Record Real-World Go2 Episodes & Train Your Own Models

#### Step A — Record Synchronized Multi-Sensor Episodes on Go2
Run while teleoperating or navigating across real scenarios (`glass_door`, `slippery_floor`, `fast_turn`, `corridor`):
```bash
source /opt/ros/humble/setup.bash
python3 scripts/go2_soma_recorder.py --scenario glass_door --out-dir datasets/ep_glass_01
```
Press `Ctrl+C` to stop; the recorder automatically annotates self-supervised `future_2s_risk` (upcoming IMU slip, tilt jolt, or close obstacle) and cross-modal disagreement labels into `datasets/ep_glass_01/episode.jsonl`.

#### Step B — Train Model 1 Directly on Jetson Orin (or Any GPU)
Trains `CogFuseWorldModel` (~55K params, temperature-calibrated for low ECE) and the Offline Conservative Q-Learning (`CQL-DQN`) `OversightPolicyNet`:
```bash
# Train on your recorded datasets/ (or pass --synthetic-demo to test immediately):
python3 training/train_cogfuse.py --data datasets --out checkpoints/cogfuse_world_model.pt
python3 training/train_oversight_rl.py --data datasets --out checkpoints/oversight_policy.pt
```

#### Step C — Fine-Tune Model 2 (`Go2-SOMA-VLM`) via 4-bit QLoRA on Your External GPU
1. Export multimodal instruction-tuning JSONL from your recorded Go2 episodes:
   ```bash
   python3 training/export_vlm_dataset.py --episodes-root datasets --out-dir datasets/vlm_sft
   ```
2. Copy `datasets/vlm_sft` (and referenced `frames/`) to your external 16–24 GB GPU machine, create an isolated virtualenv, and run QLoRA fine-tuning:
   ```bash
   python3 -m venv .venv_gpu
   .venv_gpu/bin/pip install -r training/requirements_gpu.txt
   .venv_gpu/bin/python training/train_vlm_qlora.py \
       --train-jsonl datasets/vlm_sft/vlm_sft_train.jsonl \
       --out-adapter checkpoints/go2_soma_vlm_lora \
       --merge-out checkpoints/go2_soma_vlm_merged
   ```
3. Convert `checkpoints/go2_soma_vlm_merged` to `Q4_K_M` GGUF using `llama.cpp`, copy to Jetson Orin, and register in Ollama:
   ```bash
   ollama create go2-soma-vlm -f training/Modelfile.go2_vlm
   ./scripts/launch_go2_vlm.sh --mode navigate --model go2-soma-vlm
   ```

#### Step D — Generate Conference Ablation Tables
Compare *2D LiDAR Only*, *Always-On Uncalibrated sVLM*, *Heuristic IMU-Gated sVLM*, and *VERI-SOMA* on Safety Violation Rate, Blur Hallucination Rejection, VLM Compute Savings, Appropriate Reliance F1, and Risk ECE:
```bash
python3 training/evaluate_ablation.py --data datasets --out-md checkpoints/ablation_report.md
```

---

## ROS 2 Humble Topic & Service Interface

| Interface | Type | Producer / Consumer | Description |
|---|---|---|---|
| `/go2/imu` | `sensor_msgs/Imu` | `go2_rviz_bridge` → EKF / VLM | Trunk IMU (`imu_link`) orientation, gyro, accel & covariances |
| `/go2/odom` | `nav_msgs/Odometry` | `go2_rviz_bridge` → EKF / Nav2 | Robot pose & body twist with non-zero covariances |
| `/go2/cmd_vel_applied` | `geometry_msgs/TwistStamped` | `go2_rviz_bridge` → VLM / Recorder | Applied velocity command for exact leg-slip residual calculation |
| `/scan` | `sensor_msgs/LaserScan` | `go2_rviz_bridge` → SLAM / Nav2 / VLM | 360° self-filtered, `robot_z`-relative 2D obstacle scan |
| `/go2/camera/image_raw/compressed` | `sensor_msgs/CompressedImage` | `go2_rviz_bridge` → VLM / Foxglove | 640px JPEG stream from Go2 front camera |
| `/go2/vlm/command` | `std_msgs/String` | CLI / Foxglove → `go2_vlm_node` | Natural-language navigation command or spatial question |
| `/go2/vlm/human_response` | `std_msgs/String` (JSON) | CLI / Foxglove → `go2_vlm_node` | Operator decision (`approve`, `mark_hazard`, `override_safe`, `hold`) |
| `/go2/vlm/annotated_image/compressed` | `sensor_msgs/CompressedImage` | `go2_vlm_node` → Foxglove | Live camera HUD showing VLM scene summary, object reticles, risk & IMU/LiDAR state |
| `/go2/vlm/scene` | `std_msgs/String` (JSON) | `go2_vlm_node` → CLI / Foxglove | Structured scene summary, $(u_{\text{imu}}, u_{\text{geo}}, u_{\text{sem}})$, $D_t$, risk, weights |
| `/go2/vlm/situation_card` | `std_msgs/String` (JSON) | `go2_vlm_node` → CLI / Foxglove | Auditable multimodal Situation Card emitted on human escalation |
| `/go2/vlm/markers` | `visualization_msgs/MarkerArray` | `go2_vlm_node` → RViz2 / Foxglove | 3D semantic landmarks + felt IMU / VLM hazard cylinders in `map` |
| `/go2/vlm/status` | `std_msgs/String` (JSON) | `go2_vlm_node` → CLI / Foxglove | Cognitive agent state & operator answers |
| `/goal_pose` | `geometry_msgs/PoseStamped` | `go2_vlm_node` → Nav2 | Wall-safe semantic navigation target in `map` frame |
| `/go2/relocalize` | `std_srvs/srv/Trigger` | Client → `go2_rviz_bridge` | On-demand hybrid ArUco + 2D LiDAR global relocalization |

---

## Offline Mock Verification & Unit Tests

Run all unit tests (no robot hardware or live Ollama required):
```bash
source /opt/ros/humble/setup.bash
python3 -m unittest discover -s tests -v
```

Test the live ROS 2 stack end-to-end in offline `--mock` mode:
```bash
# Terminal 1: Synthetic Go2 URDF + Camera + LiDAR + IMU
./scripts/launch_go2_rviz.sh --headless --mock

# Terminal 2: VERI-SOMA node with offline mock VLM
./scripts/launch_go2_vlm.sh --backend mock --mode navigate

# Terminal 3: Query the agent
source /opt/ros/humble/setup.bash
python3 scripts/go2_vlm_cli.py --ask "what do you see ahead?"
```
