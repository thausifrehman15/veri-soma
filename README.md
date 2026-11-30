# VERI-SOMA: Physically Verified Somatic-Semantic Mapping & Calibrated Oversight for Quadruped Navigation (Powered by Qwen3-VL)

**VERI-SOMA** (*Physically **Veri**fied **Soma**tic-Semantic Mapping and Calibrated Oversight*) is a **Unitree Go2 Edu** ROS 2 Humble & Pure-VLM stack unifying **motion-deskewed L1 LiDAR SLAM**, **hybrid ArUco/LiDAR self-localization**, **Nav2 autonomous navigation**, **full body IMU + EKF fusion**, and **onboard Qwen3-VL-2B (`Q8_0` + `FP16` `mmproj` CUDA `llama.cpp` & Ollama `qwen3-vl:2b`) 2D visual grounding, Door Open/Closed recognition, irregular floor Path extraction, semantic mapping & human oversight** for **Jetson Orin NX (16 GB)** deployment and dual-model training.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Hardware["Unitree Go2 Edu Sensors"]
        LIDAR["/utlidar/cloud_deskewed + /utlidar/robot_odom"]
        SPORT["/lf/sportmodestate (Trunk IMU + Body Velocity)"]
        CAM["Front Camera SDK (go2_camera_worker.py / camera_sdk)"]
    end

    subgraph BaseStack["ROS 2 Bridge + IMU/EKF + SLAM/Nav2"]
        BRIDGE["go2_rviz_bridge.py\n/scan, /go2/odom, /go2/imu, /go2/cmd_vel_applied"]
        EKF["robot_localization ekf_node (--ekf)\nodom -> base_link TF"]
        SLAM["slam_toolbox (Stage 1)\nor Nav2 + AMCL (Stage 2)"]
    end

    subgraph VERISOMA["VERI-SOMA Cognitive Agent & Pure Qwen3-VL Grounding"]
        MON["3-Channel Uncertainty Monitors\nu_imu (slip/tilt/blur) · u_geo (AMCL/LiDAR) · u_sem (VLM)"]
        WM["Model 1A: CogFuseWorldModel (PyTorch)\n2s Risk Prediction · Modality Trust · Disagreement D_t"]
        VLM["Model 2: Onboard Qwen3-VL-2B\nCUDA llama.cpp (Q8_0 + FP16 mmproj, 48ac7369) · Ollama (qwen3-vl:2b) · OpenAI API · Mock"]
        PURE["live_vlm/ Pure Qwen3-VL Grounding\nCompact 2D Boxes · Door Open/Closed · CPU GrabCut Floor Path · Streaming & Static Gate"]
        RL["Model 1B: OversightPolicyNet (CQL-RL)\n+ Deterministic IMU/LiDAR SafetyShield"]
        MAP["Shared Metric-Semantic-Hazard Map\nmaps/semantic_map.yaml + /go2/vlm/markers"]
    end

    subgraph HRI["Human-Robot Shared Situation Awareness"]
        FOX["Foxglove Studio (:8766) & Live Web UI (:18765)\n2D Boxes + Irregular Path + 3D Semantic/Hazard Markers + Same-Frame Q&A"]
        CLI["scripts/go2_vlm_cli.py\nNL Goals · Q&A · Explainable Situation Cards"]
    end

    LIDAR --> BRIDGE
    SPORT --> BRIDGE
    CAM --> BRIDGE
    CAM --> PURE
    BRIDGE --> EKF --> SLAM
    BRIDGE --> MON
    SLAM --> MON
    MON --> WM
    MON -->|"IMU + Static-Scene gated frame"| VLM
    PURE <--> VLM
    VLM --> WM --> RL
    RL -->|"/goal_pose"| SLAM
    RL -->|"Situation Card"| CLI
    CLI -->|"approve / mark_hazard / override"| MAP
    WM -->|"felt IMU slip / VLM hazard"| MAP
    MAP --> FOX
    PURE --> FOX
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
4. **Qwen3-VL-2B Pure 2D Grounding, Door Open/Closed & Irregular Floor Path (`live_vlm/`, `vlm/vlm_client.py`)**:
   - **Upgraded Onboard Backbone (`Qwen3-VL-2B-Instruct`)**: Replaces `Qwen2.5-VL-3B` with **`Qwen3-VL-2B-Instruct`** (`Q8_0` language weights + `FP16` `mmproj` vision encoder on pinned CUDA `llama.cpp` `48ac7369` `SM 87`, or `qwen3-vl:2b` via Ollama). All 29/29 language layers and vision run on CUDA0 with Flash Attention, 512 image-token budget, and 160 output-token cap (~1.34 s first streamed box, ~1.4–2.8 s full frame on Orin NX).
   - **Grounded 2D Boxes, Door State & Layout Prior**: Single-pass compact array grounding (`scene_path` / `door_label_four`) returns `0..1000` 2D bounding boxes for `door` (`open` green / `closed` red, suppressing touching/overlapping duplicate door boxes), `table`, `chair`, and `person`, fused directly with 2D LiDAR depth in `go2_vlm_node.py`.
   - **CPU GrabCut Main Irregular Floor Region**: Refines VLM's floor ROI at 320 px width via 2-iteration GrabCut + morphological opening + largest connected component (`>= 4%` image area), preserving interior obstacle holes and rendering translucent cyan contours in both the `:18765` Web UI and Foxglove HUD (`/go2/vlm/annotated_image/compressed`).
   - **Per-Box Streaming, Static-Scene Gating & Same-Frame Q&A**: Streams each completed box progressively, pauses redundant GPU inference when consecutive camera frames are unchanged (`StaticInferenceGate`), and supports zero-extra-GPU same-frame location chat in `live_vlm/go2_fast_preview.py`.
5. **VERI-SOMA: Physically Verified Office Mapping, Straight Pathways & Calibrated Oversight** (`vlm/`, `ros2_rviz/go2_vlm_node.py`):
   - **4-Stage Anti-Hallucination & Multi-Frame Confirmation**: Filters VLM detections via strict label whitelist + confidence floor (`>=0.80`), horizontal spatial NMS (`|dx_norm| < 0.13`), 2D LiDAR existence & doorway-flank verification (`verify_and_filter_vlm_objects`), and a 2-frame spatial confirmation buffer (`--min-confirm-obs 2`).
   - **IMU Motion-Blur & Tilt Gating + Body-to-Mind Loop**: Blocks motion-blurred frames during rapid yaw turns (`|gyro_z| > 0.35 rad/s`), enforces hard `SAFE_HOLD` on unsafe tilt (`>= 22°`), stamps *felt* IMU floor slip (`slippery_floor`) and *LiDAR-invisible* VLM hazards (`glass_barrier`, `cable_clutter`) into `maps/semantic_map.yaml`, and emits **Modality Attribution Situation Cards** (`/go2/vlm/situation_card`).
6. **Dataset Collection, Local Pre-Annotation & Dual-Model Training (`data_collection/`, `tools/dataset/`, `training/`)**:
   - Standalone SDK raw JPEG/MJPEG capture (`data_collection/`), ROS 2 continuous bag + MP4 + timestamp index recorder (`tools/dataset/run_dataset.sh`), PC OpenVINO `Qwen3-VL-4B-Instruct-int4-ov` batch pre-annotation + web annotation editor (`tools/dataset/annotation_editor.py`, `:18767`), PyTorch `CogFuseWorldModel` + `OversightPolicyNet` (`CQL-DQN`), and 4-bit QLoRA fine-tuning of `Qwen/Qwen3-VL-2B-Instruct` (`training/train_vlm_qlora.py`).

---

## Directory Structure

```text
veri-soma/
├── backend/                         # Unitree SDK2 DDS, camera, L1 LiDAR, and ArUco adapters
├── camera_sdk/                      # Standalone headless Go2 SDK JPEG camera reader
├── live_vlm/                        # Pure Qwen3-VL-2B CUDA llama.cpp grounding, streaming, GrabCut floor Path & Web UI (:18765)
├── vlm/                             # VERI-SOMA core package (ROS-independent & unit-tested)
│   ├── vlm_client.py                # Pluggable Qwen3-VL client (llama_cpp | ollama | openai | mock)
│   ├── sensor_context.py            # IMU stability, AMCL/LiDAR uncertainty, disagreement & projection
│   ├── semantic_map.py              # Shared Metric-Semantic-Hazard world model (maps/semantic_map.yaml)
│   └── cogfuse_model.py             # PyTorch CogFuseWorldModel + OversightPolicyNet + SafetyShield
├── ros2_rviz/
│   ├── go2_rviz_bridge.py           # ROS 2 Humble bridge (LiDAR, camera, /go2/imu, /go2/odom, self-loc)
│   ├── go2_vlm_node.py              # VERI-SOMA ROS 2 cognitive agent & Qwen3-VL 2D box/Path HUD node
│   ├── ekf_go2_params.yaml          # robot_localization 2D EKF config (--ekf)
│   ├── slam_toolbox_params.yaml     # Online async 2D SLAM config
│   ├── nav2_go2_params.yaml         # AMCL + Regulated Pure Pursuit + Back-up-first BT config
│   ├── global_localizer.py          # Fast 2D Gaussian distance-field global scan matcher
│   ├── aruco_docking.py             # 3-axis holonomic ArUco docking controller
│   └── go2_robot.urdf               # 12-DOF Go2 URDF (base_link, utlidar_lidar, front_camera, imu_link)
├── models/                          # Pinned Qwen3-VL-2B (Q8_0 / Q4_K_M) & 4B GGUF + FP16 mmproj SHA256 manifest
├── runtime/                         # Onboard CUDA llama.cpp (`48ac7369`) runtime layout & server config
├── data_collection/                 # Standalone SDK raw JPEG / MJPEG lab dataset capture
├── tools/
│   ├── dataset/                     # ROS 2 continuous recorder, MP4/timestamp exporter, OpenVINO pre-annotator & web editor
│   ├── deepstream/                  # Jetson DeepStream 7.1 hardware/GPU frontend decode benchmark
│   └── model_comparison/            # Qwen3-VL CUDA, quantization (Q8 vs Q4), compact-array & streaming benchmarks
├── scripts/
│   ├── build_qwen3_runtime.sh       # Build pinned CUDA llama.cpp (`48ac7369`, SM 87) on Go2 Jetson Orin NX
│   ├── launch_go2_slam_mapping.sh   # Stage 1: L1 LiDAR SLAM + ArUco capture [--ekf]
│   ├── save_go2_map.sh              # Save SLAM map to maps/<name>.{pgm,yaml}
│   ├── launch_go2_nav.sh            # Stage 2: Autonomous Nav2 + self-localization [--ekf]
│   ├── launch_go2_vlm.sh            # Launch VERI-SOMA VLM node (llama_cpp | ollama | openai | mock)
│   ├── go2_vlm_cli.py               # Interactive HRI operator console (NL goals, Q&A, Situation Cards)
│   ├── go2_soma_recorder.py         # Synchronized 20Hz IMU + slip + LiDAR + keyframe episode recorder
│   ├── go2_goto_marker.py           # Deterministic Nav2 ArUco station dispatcher
│   └── go2_telemetry_logger.py      # Motion-gated JSONL/CSV telemetry logger
├── training/
│   ├── dataset_utils.py             # Episode loader, synthetic scenario generator & ECE metric
│   ├── train_cogfuse.py             # Train Model 1A: PyTorch CogFuseWorldModel (Orin or GPU)
│   ├── train_oversight_rl.py        # Train Model 1B: Offline CQL-DQN + LinUCB Oversight Policy
│   ├── export_vlm_dataset.py        # Export Go2 keyframes + telemetry into multimodal SFT JSONL
│   ├── train_vlm_qlora.py           # Train Model 2: 4-bit QLoRA Qwen3-VL-2B-Instruct (external GPU)
│   ├── Modelfile.go2_vlm            # Ollama Modelfile for deploying Qwen3-VL-2B (`qwen3-vl:2b`) on Jetson Orin
│   ├── requirements_gpu.txt         # Isolated venv dependencies for external GPU QLoRA training
│   └── evaluate_ablation.py         # Generate conference Markdown/JSON ablation tables
├── docs/ & results/                 # Qwen3-VL live runbook (`docs/qwen3_live.md`) and benchmark/validation reports
└── tests/                           # ROS/SLAM, VERI-SOMA IMU/VLM, Qwen3 protocol/streaming/floor-path & editor unit tests
```

---

## Quick Start

### 0. Prepare Qwen3-VL-2B Weights & CUDA `llama.cpp` Runtime on Go2 (Jetson Orin NX 16 GB)

Download the pinned **`Qwen3-VL-2B-Instruct` `Q8_0` language weights + `FP16` `mmproj` vision encoder** (verified against [`models/assets.json`](models/assets.json)) and build the CUDA `llama-server` (`48ac7369`, `SM 87`):

```bash
mkdir -p models/Qwen3-VL-2B-Instruct-GGUF

curl -L "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/Qwen3VL-2B-Instruct-Q8_0.gguf" \
  -o models/Qwen3-VL-2B-Instruct-GGUF/Qwen3VL-2B-Instruct-Q8_0.gguf
curl -L "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/52d6c8ffea26cc873ac5ad116f8631268d7eb503/mmproj-Qwen3VL-2B-Instruct-F16.gguf" \
  -o models/Qwen3-VL-2B-Instruct-GGUF/mmproj-Qwen3VL-2B-Instruct-F16.gguf

echo "1e8db19207c8ce0733ddd78c2eff8a9e22c27c82f4443df94c25792ed8fe04f2  models/Qwen3-VL-2B-Instruct-GGUF/Qwen3VL-2B-Instruct-Q8_0.gguf" | sha256sum -c -
echo "c3d5afbef5287953acd57b4043d2269456e5761a4eaccb3b71b062996970aea5  models/Qwen3-VL-2B-Instruct-GGUF/mmproj-Qwen3VL-2B-Instruct-F16.gguf" | sha256sum -c -

# Build pinned CUDA llama.cpp (`48ac7369`) into runtime/llama_cpp_48ac7369/
bash scripts/build_qwen3_runtime.sh
```

**Standalone Pure Qwen3-VL Live Preview & Same-Frame Q&A (`:18765`, no ROS/SLAM required):**
```bash
bash live_vlm/run_qwen3_compact.sh
# Forward port 18765 in VS Code and open http://127.0.0.1:18765/ (stop with Ctrl+C or `bash tools/stop_live_vlm.sh`)
```

---

### 1. Stage 1 — SLAM Mapping + Optional EKF + Qwen3-VL Semantic/Hazard Tagging

```bash
# Terminal 1: Start L1 LiDAR SLAM + IMU/Odom EKF + Foxglove WebSocket (:8766)
./scripts/launch_go2_slam_mapping.sh --foxglove --ekf

# Terminal 2A (CUDA llama.cpp Qwen3-VL-2B Q8_0 + 2D boxes + GrabCut floor Path):
./scripts/launch_go2_vlm.sh --backend llama_cpp --url http://127.0.0.1:8080 --model qwen3vl-2b --mode map --reset-map

# OR Terminal 2B (Local Ollama Qwen3-VL-2B):
OLLAMA_MAX_LOADED_MODELS=1 ./scripts/launch_go2_vlm.sh --mode map --model qwen3-vl:2b --reset-map

# Terminal 3: Save occupancy grid when finished walking the area
./scripts/save_go2_map.sh room enP8p1s0
```
ArUco stations save automatically to `maps/stations.yaml`, while Qwen3-VL landmarks and felt IMU hazards save to `maps/semantic_map.yaml`.

---

### 2. Stage 2 — Autonomous Nav2 + Natural-Language Control & Calibrated Oversight

```bash
# Terminal 1: Launch Nav2 + Hybrid Self-Localization + EKF
./scripts/launch_go2_nav.sh --foxglove --ekf room enP8p1s0

# Terminal 2: Launch VERI-SOMA Cognitive Agent (with Qwen3-VL via llama_cpp or ollama)
./scripts/launch_go2_vlm.sh \
    --mode navigate \
    --model qwen3-vl:2b \
    --map-yaml maps/room.yaml \
    --cogfuse-ckpt checkpoints/cogfuse_world_model.pt \
    --policy-ckpt checkpoints/oversight_policy.pt

# Terminal 3: Open Interactive Operator Console (NL goals, Q&A, and Situation Card responses)
source /opt/ros/humble/setup.bash
python3 scripts/go2_vlm_cli.py
```

**Offloading Qwen3-VL to a Remote Laptop/Server GPU (Optional):**
```bash
./scripts/launch_go2_vlm.sh --backend openai --url http://<SERVER_IP>:8000/v1 --model Qwen/Qwen3-VL-2B-Instruct
```

---

### 3. Record Real-World Go2 Episodes & Train Your Own Models

1. **Record Episodes**:
   ```bash
   source /opt/ros/humble/setup.bash
   python3 scripts/go2_soma_recorder.py --scenario glass_door --out-dir datasets/ep_glass_01
   ```
   *(For standalone high-res SDK JPEG/MJPEG capture or 20-min ROS 2 bag + MP4 + OpenVINO pre-annotation, see [`data_collection/README.md`](data_collection/README.md), [`tools/dataset/README.md`](tools/dataset/README.md), and [`tools/dataset/README_local_annotation.md`](tools/dataset/README_local_annotation.md).)*

2. **Train Model 1 (`CogFuseWorldModel` + `OversightPolicyNet`)**:
   ```bash
   python3 training/train_cogfuse.py --data datasets --out checkpoints/cogfuse_world_model.pt
   python3 training/train_oversight_rl.py --data datasets --out checkpoints/oversight_policy.pt
   ```

3. **Fine-Tune Model 2 (`Qwen/Qwen3-VL-2B-Instruct`) via 4-bit QLoRA**:
   ```bash
   python3 training/export_vlm_dataset.py --episodes-root datasets --out-dir datasets/vlm_sft
   python3 -m venv .venv_gpu && .venv_gpu/bin/pip install -r training/requirements_gpu.txt
   .venv_gpu/bin/python training/train_vlm_qlora.py \
       --base-model Qwen/Qwen3-VL-2B-Instruct \
       --train-jsonl datasets/vlm_sft/vlm_sft_train.jsonl \
       --out-adapter checkpoints/go2_soma_vlm_lora \
       --merge-out checkpoints/go2_soma_vlm_merged
   ollama create go2-soma-vlm -f training/Modelfile.go2_vlm
   ```

---

## Offline Mock Verification & Unit Tests

Run all unit tests (no robot hardware or live VLM server required):
```bash
source /opt/ros/humble/setup.bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```
