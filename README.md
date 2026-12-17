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
        PURE["live_vlm/ Pure Qwen3-VL Grounding\nCompact 2D Boxes · Glass/Standard Doors · Parallel CPU Handle Rule\nEntry-Frame Refinement · Furniture Dedup · GrabCut Floor Path"]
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
   - **Upgraded Onboard Backbone (`Qwen3-VL-2B-Instruct`)**: Replaces `Qwen2.5-VL-3B` with **`Qwen3-VL-2B-Instruct`** (`Q8_0` language weights + `FP16` `mmproj` vision encoder + `q8_0` KV-cache quantization on pinned CUDA `llama.cpp` `48ac7369` `SM 87`, or `qwen3-vl:2b` via Ollama). All 29/29 language layers and vision run on CUDA0 with Flash Attention, `VLM_IMAGE_MAX_TOKENS=384` (configurable), and 160 output-token cap (`VLM_QUANTIZATION=Q4_K_M` is also supported as an opt-in, though `Q8_0` remains default to preserve door/furniture grounding accuracy).
   - **Grounded 2D Boxes, Glass-Door Material, Fragment Consolidation & Furniture Deduplication** (`live_vlm/qwen3_fourclass.py`, `live_vlm/qwen3_door_layout.py`, `live_vlm/qwen3_object_quality.py`): Single-pass compact array grounding (`scene_path` / `door_label_four`) returns `0..1000` 2D bounding boxes for `door` (`open door` / `closed door`) and **`glass_door`** (`open glass door` / `closed glass door`, `door_material='glass'`, explicitly rejecting transparent-glass-as-open hallucinations and fixed partitions), `table`, `chair`, and `person`. Before display and LiDAR fusion, `distinct_furniture` removes near-identical duplicate `chair`/`table` boxes (`IoU >= 0.90`) while preserving neighbors, `consolidate_door_fragments` unions tightly adjacent narrow vertical double-door strips, and `non_overlapping_doors` suppresses touching duplicate door boxes. In `vlm/vlm_client.py`, `door_material='glass'` maps directly to VERI-SOMA's `glass_door` class and emits a closed-glass hazard into `CrossModalDisagreementEngine` (`vision_vs_lidar_hazard`).
   - **Parallel Non-Blocking CPU Joined Door-Handle Rule** (`live_vlm/qwen3_handle_rule.py`, `live_vlm/assets/joined_handles/`, `results/handle_rule/20261211/REPORT.txt`): Runs an OpenCV multi-scale normalized cross-correlation (`TM_CCOEFF_NORMED`) template check for calibrated joined round double-door handle pairs **in parallel on a background CPU thread during the seconds-long GPU VLM call** (`7–26 ms` CPU replay, `0.03–0.24 ms` apply, `added_vlm_requests=0`, `waited_for_cpu=false`, strictly bound by JPEG `SHA256`). Only a complete match of both left and right handle halves within plausible doorway proportions can flip a false `OPEN` prediction into `CLOSED` (`#ef4444`), rejecting background handle pairs inside larger openings and never fabricating doors or blocking VLM output (toggle via `VLM_HANDLE_RULE=1|0`).
   - **Same-Image Foreground Entry-Frame Refinement** (`live_vlm/qwen3_entry_refinement.py`): Optional secondary single-door localization pass (`max_objects=1, max_tokens=64`, default ON in `run_qwen3_compact.sh` via `VLM_ENTRY_REFINEMENT=1`, opt-in in ROS 2 `LlamaCppQwen3VLMClient`) triggered when an open doorway or adjacent door fragments are detected, expanding clipped door leaves to the complete jamb-to-jamb foreground entrance while recording inner closed doors separately as `background_doors` (`inside_foreground_opening`). Also supports nearest-entry mode via `VLM_PRIMARY_ENTRY=1`.
   - **CPU GrabCut Main Irregular Floor Region**: Refines VLM's floor ROI at 320 px width via 2-iteration GrabCut + morphological opening + largest connected component (`>= 4%` image area), preserving interior obstacle holes and rendering translucent cyan contours in both the `:18765` Web UI and Foxglove HUD (`/go2/vlm/annotated_image/compressed`).
   - **Per-Box Streaming, Static-Scene Gating & Same-Frame Q&A**: Streams each completed box progressively, pauses redundant GPU inference when consecutive camera frames are unchanged (`StaticInferenceGate`), and supports zero-extra-GPU same-frame location chat in `live_vlm/go2_fast_preview.py`.
5. **VERI-SOMA: Physically Verified LiDAR + VLM Fused Mapping, Straight Pathways & Calibrated Oversight** (`vlm/`, `ros2_rviz/go2_vlm_node.py`):
   - **Cooperative LiDAR + VLM Occupancy Map (`/go2/fused_map`)**: Subscribes to `slam_toolbox`'s `/map` and publishes a live latched `/go2/fused_map` (`OccupancyGrid`) that seals verified `closed` doors and LiDAR-invisible `glass_door` (`p_glass > 0.60`) / `glass_barrier` / `wet_floor` hazards, carves navigable gaps through `open` doors, and clears unknown floor speckles along confirmed pathways without erasing real walls. Static furniture (`table`, `chair`, `desk`, `sofa`, `cabinet`) stays in `SemanticMapStore` (`/go2/vlm/markers` and `maps/semantic_map.yaml`, queried directly by `"go to the table"` / `"find person"`) and is **not** painted into `/go2/fused_map`.
   - **Two-Tier Static vs. Temporary Boxes & Bold Open/Closed Doors**: Permanent **static** fixtures (`table`, `desk`, `cabinet`, `sofa`, bold green `DOOR: OPEN` / red `DOOR: CLOSED` eye-level panels) persist in `maps/semantic_map.yaml`, movable **temporary** items (`chair`, `stool`, `trash_bin`, `plant`) auto-expire after `--temp-ttl-sec 120`, and **dynamic** `person` detections render as non-box magenta pin markers (`25 s` TTL).
   - **4-Stage Anti-Hallucination, Symmetric Door Re-Classification & `glass_suspect` Tracking**: Verifies VLM objects against 2D LiDAR rays (`verify_and_filter_vlm_objects`, up to `5.5 m` with `±24°` doorframe checks for grounded `Qwen3-VL-2B` doors). 2D LiDAR **never** promotes `VLM=closed` into `open` (`resolve_door_open_state`): doors where VLM says `closed` while LiDAR shoots deep between jambs are flagged `glass_suspect: True` and kept `closed`. Both `closed ↔ open` flips are governed symmetrically in `vlm/semantic_map.py` by distance-weighted `state_confidence` (`1.0` `<1.5 m`, `0.65` `1.5–3.0 m`, `0.35` `>3.0 m`), distinct-pose (`>= 0.40 m`) consecutive streaks, and `180 s` staleness decay (`glass_suspect` immune; `cpu_joined_handle_pair_rule` / `glass_door(closed)` flip immediately). Also extracts 64-D visual descriptors for online revisit loop closure (`vlm/visual_align.py`) and straightens tilted corridors onto Manhattan axes (`scripts/align_slam_map.py`).
   - **IMU Motion-Blur & Tilt Gating + Body-to-Mind Loop**: Blocks motion-blurred frames during rapid yaw turns (`|gyro_z| > 0.35 rad/s`), enforces hard `SAFE_HOLD` on unsafe tilt (`>= 22°`), stamps *felt* IMU floor slip (`slippery_floor`) and *LiDAR-invisible* VLM hazards into `maps/semantic_map.yaml`, and emits **Modality Attribution Situation Cards** (`/go2/vlm/situation_card`).
   - **Automatic Dark-Hallway Headlight (`/go2/headlight_brightness`)**: Monitors front-camera center/lower ROI luminance in `go2_vlm_node.py` with hysteresis (ON `8/10` after 2 dark frames `< 65`, OFF `0/10` after 4 bright frames `> 105`) and controls Go2's onboard LED headlight via Unitree `VuiClient.SetBrightness` inside `go2_motion_worker.py` (auto-reset to `0` on shutdown).
6. **VLM-Synchronized, Doorway-Squeezing Big-Office & Two-Phase Loop Mapper (`ros2_rviz/go2_vlm_explorer.py`, `scripts/launch_go2_auto_map.sh`)**:
   - Uses a strict single-tick precedence pipeline (**Hard Safety Shields → Wall-Normal Doorway Commit Box → Asymmetric Hysteresis Furniture Guard → Tactical Exploration**) with closed-loop **VLM-Plan-Then-Execute** (`--vlm-sync`, ON by default), **Pass-1 coverage-first visited regions (`T1, T2, ...`, `maps/explore_targets.yaml`)**, and live Foxglove 3D markers (`/go2/explore/markers`, mirrored on `/go2/aruco_markers`: `2.4 m` cyan covered-region discs, gold/green active goal beacon + ray, violet `#a855f7` `GAP #n` deferred-doorway pins, and floating `[MACRO]/[EXPLOIT]/[RETURN] [STATE]` badge).
   - **Wall-Aligned Doorway Commit Box & Asymmetric Furniture Guard (active in both `legacy` and `two_phase`)**: Fits local wall normal from map cells (`estimate_door_normal_yaw`), scales lateral half-width to observed door width (`0.55–1.10 m`), defers `AWAIT_VLM` strictly while committed (`-1.00 m..+0.80 m`) with jitter-proof high-water-mark progress (`+0.20 m`, `8.0 s` stall / `20.0 s` cap) and transient safety-abort cooldown (`12.0 s`, max `3` aborts), and evaluates furniture obstruction with hysteresis and 2-frame trigger / 1-frame release (`FURN_BLOCK_NARROW_M=1.50`, `FURN_BLOCK_FRONT_M=1.10`, `FURN_BLOCK_FLOOR_FRAC=0.20`, tunable via `--furn-block-front-m`).
   - **Unified Inflated Planning Grid, Map-Aware Far-LiDAR Rays & `40 m` Outward Frontier Scoring (`go2_vlm_explorer.py`, `semantic_map.py`)**: Shares one `_build_planning_grid()` (`eff_res <= 0.20 m`, speckle-filtered, `<= 0.20 m` clearance) across single-pass `heapq` Dijkstra and BFS — extracting lookahead waypoints directly from the Dijkstra parent tree (`extract_dijkstra_lookahead_waypoint`, `0%` finder-vs-follower mismatch, verified `18/18` on saved `0.05 m` office maps). Scores connected frontiers up to `40.0 m` with `T1..Tk` outward-reach bonus, `30%` hysteresis, `12 s` covered-region dwell escape, escalating blacklist ladder (`30 s -> 90 s -> map-change`, capped at `300 s`), and map-aware far-LiDAR ray projection (`find_longest_clear_lidar_bearing` in `6°` steps, boosting rays entering `-1` unknown / outside `T1..Tk` and suppressing already-mapped corridors). Also applies enclosed-pocket-only semantic masking (`_mask_enclosed_semantic_pockets`) and reversible `GLASS_CLOSED`/`CLOSED_DOOR` virtual walls in output-only `/go2/fused_map`.
   - **Dual-Source Side-Door Discovery, Deadlock-Free 2-View `DoorVerifyController` & Default `two_phase` Loop Closure**: Queues side doorways from VLM `known_open_doors`, wall-fitted `LidarOpeningTracker` (`0.6–1.5 m` gaps over `>= 4` low-yaw scans), and `find_unvisited_lidar_doorways()` map wall-breaks whenever `>= 25%` unknown map exists beyond the opening outside `T1..Tk`. In default **`two_phase`** mode (`MACRO_EXPLORE -> GAP_EXPLOIT -> LOOP_RETURN`), `DoorVerifyController` stages at `0.90 m`, aligns heading, enforces strictly fresh `vlm_seq` 2-view verification (`±12°` shift) + `compute_scan_to_map_consistency() >= 0.55` + live local LiDAR clearance before crossing, stamps virtual walls on closed/glass rejections, bounds room excursions via `ExcursionLeash` (`20 m` path, `150 s`), triggers global low-battery `LOOP_RETURN` below `--min-battery-soc 5.0` (`< 5%`), finishes small rooms cleanly (`25 s` warm-up) and scales up to `50 m+` halls, closes `LOOP_RETURN` unconditionally within `1.6 m` of `start_xy`, and supports `--auto-save-map <site_name>` (`--explore-strategy legacy` remains available).
   - **3-Layer Under-Table Protection & Map-Guided Unstuck (`MAP_ESCAPE`)**: Combines a real-time 3D L1 overhead tabletop canopy detector in `go2_rviz_bridge.py` (`/go2/safety/overhead_obstacle`), strengthened table/chair footprints (`0.58 m` / `0.26 m`) on `/go2/fused_map`, and live forward-footprint checking (`is_fused_map_blocked_ahead`) so Go2 won't walk under tables after the tabletop leaves camera view. Whenever Go2 stalls (`>= 2.0 s`), dwells in motion (`>= 18 s` excluding `AWAIT_VLM` pauses), ping-pongs (`4` flips in `6 s`), or hits an overhead/table trap (with a `25 s` anti-oscillation cooldown), `find_map_escape_anchor()` routes Go2 to the nearest wide-open anchor (`>= 2.0 m` away, orange `ESCAPE` marker in Foxglove) and resumes exploring. Every state transition and 1 Hz snapshot logs to `/tmp/go2_active_run_logs/explorer_states.log` (archived on save).
7. **Spatial Natural-Language Navigation & Dataset/Dual-Model Training (`scripts/go2_vlm_cli.py`, `data_collection/`, `tools/dataset/`, `training/`)**:
   - Supports ordinal/side/state NL goals directly over the built semantic map (e.g., `"go to the third door on the right"`), standalone SDK JPEG/MJPEG capture (`data_collection/`), ROS 2 bag + MP4 recorder + PC OpenVINO `Qwen3-VL-4B` pre-annotation editor (`tools/dataset/`), PyTorch `CogFuseWorldModel` + `OversightPolicyNet`, and 4-bit QLoRA fine-tuning of `Qwen/Qwen3-VL-2B-Instruct`.

---

## Directory Structure

```text
veri-soma/
├── AGENTS.md                        # Always-on workspace rules (changelog, README & safety tracking)
├── CHANGELOG_AND_BUGS.md            # Running log of all project changes, bugs, root causes & fixes
├── backend/                         # Unitree SDK2 DDS, camera, L1 LiDAR, and ArUco adapters
├── camera_sdk/                      # Standalone headless Go2 SDK JPEG camera reader
├── live_vlm/                        # Pure Qwen3-VL-2B grounding, glass doors, parallel CPU handle rule, entry refinement, furniture dedup, GrabCut floor Path & Web UI (:18765)
│   └── assets/joined_handles/       # SHA256-verified joined double-door handle reference templates & profile.json
├── vlm/                             # VERI-SOMA core package (ROS-independent & unit-tested)
│   ├── vlm_client.py                # Pluggable Qwen3-VL client (llama_cpp | ollama | openai | mock)
│   ├── belief_state.py              # Bayesian log-odds DoorBelief, ObjectBelief & BeliefStore (Level 2)
│   ├── exploration_core.py          # Pure-Python FrontierBlacklist, DoorVerifyController, DeferredDoorQueue & Dijkstra frontiers
│   ├── sensor_context.py            # IMU stability, AMCL/LiDAR uncertainty, disagreement action table & LiDAR projection
│   ├── semantic_map.py              # Metric-Semantic-Hazard world model, ordinal NL goals & /go2/fused_map builder
│   ├── visual_align.py              # 64-D visual loop closure monitor & SE(2) / Manhattan map alignment
│   └── cogfuse_model.py             # PyTorch CogFuseWorldModel + OversightPolicyNet + SafetyShield
├── ros2_rviz/
│   ├── go2_rviz_bridge.py           # ROS 2 Humble bridge (LiDAR, camera, /go2/imu, /go2/odom, 3D overhead & stall guards)
│   ├── go2_safety_monitor.py        # Standalone 10 Hz safety monitor (0.5s /cmd_vel_nav deadman, sole /cmd_vel publisher)
│   ├── launch_nav2_gated.py         # Nav2 launch wrapper routing velocity_smoother & behavior_server -> /cmd_vel_nav
│   ├── go2_vlm_node.py              # VERI-SOMA ROS 2 async VLM, BeliefStore, /go2/fused_map & Qwen3-VL HUD node
│   ├── go2_nav2_explorer.py         # Goals-only 3-state Nav2 explorer (--mode baseline|belief|vlm_chooser)
│   ├── go2_explorer_params.yaml     # Centralized safety monitor, belief reasoner & frontier explorer parameters
│   ├── ekf_go2_params.yaml          # robot_localization 2D EKF config (--ekf)
│   ├── slam_toolbox_params.yaml     # Online async 2D SLAM config
│   ├── nav2_go2_slam_params.yaml    # Live-SLAM Nav2 NavfnPlanner (A*) + RPP + 0.45 m inflation config
│   ├── nav2_go2_params.yaml         # AMCL + Regulated Pure Pursuit + Back-up-first BT config
│   ├── global_localizer.py          # Fast 2D Gaussian distance-field global scan matcher
│   ├── aruco_docking.py             # 3-axis holonomic ArUco docking controller
│   └── go2_robot.urdf               # 12-DOF Go2 URDF (base_link, utlidar_lidar, front_camera, imu_link)
├── legacy/
│   └── go2_vlm_explorer.py          # Archived reactive VLM explorer (kept for --reactive fallback)
├── models/                          # Pinned Qwen3-VL-2B (Q8_0 / Q4_K_M) & 4B GGUF + FP16 mmproj SHA256 manifest
├── runtime/                         # Onboard CUDA llama.cpp (`48ac7369`) runtime layout & server config
├── data_collection/                 # Standalone SDK raw JPEG / MJPEG lab dataset capture
├── tools/
│   ├── dataset/                     # ROS 2 continuous recorder, MP4/timestamp exporter, OpenVINO pre-annotator & web editor
│   ├── deepstream/                  # Jetson DeepStream 7.1 hardware/GPU frontend decode benchmark
│   └── model_comparison/            # Qwen3-VL CUDA, quantization (Q8 vs Q4), compact-array & streaming benchmarks
├── scripts/
│   ├── build_qwen3_runtime.sh       # Build pinned CUDA llama.cpp (`48ac7369`, SM 87) on Go2 Jetson Orin NX
│   ├── launch_go2_slam_mapping.sh   # Stage 1: L1 LiDAR SLAM + ArUco capture [--foxglove --ekf]
│   ├── launch_go2_vlm.sh            # Launch VERI-SOMA VLM node (auto-starts CUDA Qwen3-VL-2B on :18080; supports --auto-map)
│   ├── launch_go2_auto_map.sh       # Brisk VLM-guided autonomous office & corridor-loop explorer
│   ├── save_go2_map.sh              # Save raw + fused maps AND archive timestamped LiDAR/IMU/VLM/Explorer logs & metrics
│   ├── finalize_run_logs.py         # Commit staged /tmp/go2_active_run_logs into logs/saved_runs/<timestamp>_<map>/ on map save
│   ├── align_slam_map.py            # Post-map Manhattan + SE(2) visual loop closure map aligner
│   ├── launch_go2_nav.sh            # Stage 2: Autonomous Nav2 + self-localization [--foxglove --ekf]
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
├── docs/ & results/                 # Qwen3-VL live runbook (`docs/qwen3_live.md`), handle-rule report (`results/handle_rule/20261211/`) & paper verification JSONs
└── tests/                           # 210 unit tests: ROS/SLAM & VERI-SOMA IMU/VLM/Explorer (87), Qwen3 glass/handle/entry/quality/streaming (95), editor/collection/stability (28) + corridor replay fixture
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

### 1. Stage 1 — LiDAR + VLM Fused Office Mapping (Manual or Autonomous Corridor Loop)

Open 4 terminals on the Go2 Jetson Orin NX (in `/home/unitree/go2_slam_vlm`). All commands below are single-line copy-pasteable:

```bash
# One-Command Drop-Anywhere Field Launch (starts SLAM + EKF + Foxglove, async Qwen3-VL + BeliefStore, Standalone Safety Monitor, Gated Nav2 -> /cmd_vel_nav, and Goals-Only Explorer):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh new_site --dry-run
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh new_site
# 3-Way Ablation Modes (baseline vs belief vs Phase 5 safe VLM-as-Chooser):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh eval_baseline --mode baseline
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh eval_belief --mode belief
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh eval_chooser --mode vlm_chooser
# Optional fallback to archived legacy reactive explorer:
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh new_site --reactive

# OR Multi-Terminal Launch:
# Terminal 1: Start L1 LiDAR SLAM + IMU/Odom EKF + Foxglove WebSocket (:8766)
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_slam_mapping.sh --foxglove --ekf

# Terminal 2 (Recommended — auto-starts CUDA Qwen3-VL-2B on :18080, resets previous map, publishes /go2/fused_map):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_vlm.sh --auto-map

# OR Terminal 2B (Resume/append to existing semantic_map.yaml without resetting):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_vlm.sh --mode map --keyframe-dist 0.35 --keyframe-yaw-deg 20 --periodic-sec 6

# Terminal 3A (Autonomous mapping — default unified 'two_phase': MACRO_EXPLORE corridors -> GAP_EXPLOIT side doors -> LOOP_RETURN; test with --dry-run first):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_auto_map.sh --dry-run
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_auto_map.sh

# OR Terminal 3B (Optional 'legacy' immediate doorway entry mode):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_auto_map.sh --explore-strategy legacy --furn-block-front-m 1.10

# Terminal 4 (When finished mapping): Save raw + LiDAR/VLM fused maps, archive run logs, snap tilted corridors to Manhattan axes, and evaluate map quality offline against ground truth
cd /home/unitree/go2_slam_vlm && ./scripts/save_go2_map.sh office enP8p1s0
cd /home/unitree/go2_slam_vlm && python3 scripts/align_slam_map.py --map-yaml maps/office.yaml --semantic-yaml maps/semantic_map.yaml --in-place
cd /home/unitree/go2_slam_vlm && python3 scripts/eval_map_against_gt.py --gt maps/lab_corridor.yaml --maps maps/test_baseline2.yaml maps/test_belief.yaml --out-dir logs/map_eval
cd /home/unitree/go2_slam_vlm && python3 scripts/generate_paper_metrics.py --gt maps/lab_corridor.yaml --out-dir logs/paper_metrics
```
- **Foxglove Studio**: Connect to `ws://<GO2_IP>:8766` (or `ws://127.0.0.1:8766` over SSH port forward) and import `ros2_rviz/go2_foxglove_layout.json` (`Layout -> Import from file`). The 3D panel displays `/go2/fused_map` (SLAM + VLM furniture/glass virtual walls, with raw `/map` off by default to avoid Z-fighting), `/go2/vlm/markers` (3D tables, chairs, doors, pathways, `[MEETING ROOM]`, and live cyan `vlm_floor_path` direction arrow), `/go2/explore/markers` (`T1..TN` discs, gold `EXPLORE GOAL`, `GAP #n` pins), and `/go2/explorer/goal_pose`; the HUD Image panel displays `/go2/vlm/annotated_image/compressed` (2D boxes + cyan `floor_path` polygon over reliable QoS). During autonomous Nav2 mapping, Go2 pauses briefly (`<= 6.5 s`, 1 crisp stationary Qwen3-VL frame) on frontier arrivals / every `6 m` and prints live `vlm=fp:..%/lm:..` sensor-fusion telemetry on every `[NAV2]` line.
- **Saved Outputs**: ArUco stations save to `maps/stations.yaml`, verified Qwen3-VL landmarks/doors/hazards save to `maps/semantic_map.yaml`, and `save_go2_map.sh` exports `maps/office.{pgm,yaml}`, `maps/office_fused.{pgm,yaml}`, plus a timestamped run archive under `logs/saved_runs/<YYYYMMDD_HHMMSS>_office/` (`vlm_events.jsonl`, `lidar_imu_metrics.jsonl`, `explorer_events.jsonl`, `metrics_summary.{json,md}`). Unsaved/aborted runs stay ephemeral in `/tmp/go2_active_run_logs` and are discarded automatically on the next `--reset-map` / `--auto-map` run.
- **Safety Stop**: Press `Ctrl+C` at any time; `go2_nav2_explorer.py` cancels Nav2, `go2_safety_monitor.py` (sole `/cmd_vel` publisher with `0.5 s` deadman timeout) zeros `/cmd_vel`, and `launch_go2_autonomous_site.sh` cleanly shuts down all processes.

---

### 1b. Autonomous 4-Arm Ablation Data Collection & All-in-One Paper Metrics

Run one trial at a time (repeat `t1`, `t2`, `t3` from the same 3 open start poses for 95% CIs). Each command automatically saves `maps/<run_name>.{pgm,yaml}` and archives telemetry to `logs/saved_runs/<timestamp>_<run_name>/` upon completion or `Ctrl+C`:

```bash
# 1. Baseline (pure SLAM + Nav2 + safety monitor, no VLM beliefs or topological graph):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh eval_baseline_t1 --mode baseline

# 2. Belief + Disagreement (async Qwen3-VL + Bayesian DoorBelief + CrossModalDisagreementEngine):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh eval_belief_t1 --mode belief

# 3. Belief + Topological Belief Graph (+ walked-waypoint multi-hop RETURN_HOME, portal hysteresis rerouting, entropy VoI, plateau deferral):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh eval_belief_graph_t1 --mode belief_graph

# 4. Belief + Topological Belief Graph + Safe VLM-as-Chooser (optional 4th arm adding near-tie VLM frontier ranking):
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_autonomous_site.sh eval_belief_graph_chooser_t1 --mode belief_graph_chooser

# Optional (second terminal while a run is active): verify sole /cmd_vel publisher & live inflation radii (0.45):
ros2 topic info /cmd_vel -v
ros2 param get /global_costmap/global_costmap inflation_layer.inflation_radius
ros2 param get /local_costmap/local_costmap inflation_layer.inflation_radius

# 5. Generate ALL metrics, 95% t-CIs, LaTeX tables, and PNG+PDF figures into ONE folder (logs/paper_metrics/):
cd /home/unitree/go2_slam_vlm && python3 scripts/generate_paper_metrics.py --gt maps/lab_corridor.yaml --out-dir logs/paper_metrics

# OR evaluate specific 4-arm runs directly:
cd /home/unitree/go2_slam_vlm && python3 scripts/generate_paper_metrics.py --gt maps/lab_corridor.yaml --runs eval_baseline_t1 eval_belief_t1 eval_belief_graph_t1 eval_belief_graph_chooser_t1 --out-dir logs/paper_metrics_final

# 6. Run fast zero-leakage offline 80-episode raycast 4-arm ablation (open_loop + broken_loop, 10 seeds/arm):
cd /home/unitree/go2_slam_vlm && python3 scripts/sim_ablation_on_real_map.py --gt maps/lab_corridor.yaml --seeds 10 --out-dir logs/sim_ablation

# 7. Run full automated unit test suite (269 tests):
cd /home/unitree/go2_slam_vlm && python3 -m unittest discover -s tests -p "test_*.py"
```

Outputs written to `--out-dir`: `all_metrics.json`, `metrics_summary.md`, `paper_tables.tex`, `fig1_gt_overlays_grid.{png,pdf}`, `fig2_exploration_vs_time.{png,pdf}`, `fig3_ablation_metrics.{png,pdf}`, `fig4_vlm_latency_safety.{png,pdf}`, and per-run `overlay_<run>_vs_lab_corridor.png`.

---

### 2. Stage 2 — Autonomous Nav2 + Natural-Language Control & Calibrated Oversight

```bash
# Terminal 1: Launch Nav2 + Hybrid Self-Localization + EKF
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_nav.sh --foxglove --ekf office enP8p1s0

# Terminal 2: Launch VERI-SOMA Cognitive Agent (auto-starts CUDA Qwen3-VL-2B & auto-loads trained checkpoints)
cd /home/unitree/go2_slam_vlm && ./scripts/launch_go2_vlm.sh --mode navigate --map-yaml maps/office.yaml

# Terminal 3: Open Interactive Operator Console (supports multi-step missions like "go to the home station and then find the nearest person and go near him", 'list', 'stop', Q&A, Situation Cards with 'a'/'o'/'h'/'hold')
cd /home/unitree/go2_slam_vlm && source /opt/ros/humble/setup.bash && python3 scripts/go2_vlm_cli.py
```
- **Multi-Step Missions, Sequential Teleop Commands, 360° Visual Search & Lifelong Map Updates**: In `--mode navigate`, VERI-SOMA splits compound commands (e.g., `"turn left a little bit, take 2 steps, then proceed to home station and then find the nearest person and go near him"`), executes LiDAR+IMU-guarded relative teleop moves/rotations (`turn/rotate left/right`, `take N steps`, `back up`, `step left/right`) sequentially, navigates via Nav2 `NavigateToPose`, performs up to a 4-heading (`360°`) live Qwen3-VL visual search with polite standoff approach (`1.15 m` for people, `0.80 m` for objects), **persistently logs every mission/step/motion/HITL event to `logs/mission_log.jsonl`** (and staged `mission_events.jsonl`), and **continuously updates `maps/semantic_map.yaml`** on every navigation run.
- **Human-in-the-Loop Safety**: When a planned path crosses a detected hazard (e.g., IMU-felt `slippery_floor`), VERI-SOMA pauses and emits an **Explainable Situation Card** asking the human operator to intervene: reply **`a`** / **`yes`** (approve & go via Nav2 `NavigateToPose`), **`o`** / **`safe`** (mark safe, clear hazard & go), **`h`** (confirm hazard & hold), or **`hold`**. Type **`list`** to inspect all mapped stations/landmarks or **`stop`** to cancel an active mission/Nav2 goal immediately.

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
