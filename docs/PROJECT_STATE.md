# VERI-SOMA Project State

> **Purpose**: Minimal startup context for new sessions. Do not duplicate setup commands, topic lists, or full bug history — consult [README.md](../README.md) and [CHANGELOG_AND_BUGS.md](../CHANGELOG_AND_BUGS.md) only when needed.
> **Last Updated**: 2026-12-17 | **Git HEAD**: working tree on `b63defa` (LiDAR dome safety + `TopologicalBeliefGraph` + 4-arm ablation)

---

## 1. Current Architecture

Five-process ROS 2 Humble stack running onboard Unitree Go2 (Jetson Orin NX) over DDS (`enP8p1s0`):

1. **Hardware Bridge + SLAM (`go2_rviz_bridge.py` + EKF + `slam_toolbox` + `foxglove_bridge :8766`)**
   - Isolated camera and motion worker subprocesses (`Unitree SDK2`); publishes `/scan`, `/go2/odom`, `/go2/imu`, `/go2/cmd_vel_applied`, `/go2/camera/image_raw/compressed`, `/go2/safety/{overhead_obstacle,rear_blocked,forward_stall}`.
   - `slam_toolbox` (online async) provides `/map` and `map->odom` TF; `robot_localization` EKF fuses `/go2/odom` + `/go2/imu` (`odom->base_link`).
2. **Standalone Fast Safety Monitor (`go2_safety_monitor.py`, 10 Hz, ZERO VLM)**
   - **Sole `/cmd_vel` publisher** in the autonomous stack: gates `/cmd_vel_nav -> /cmd_vel` with `0.50 s` deadman timeout, IMU tilt (`>= 15°`), stale `/scan` & `/go2/odom` (`> 1.0 s`), front LiDAR hard stop (`< 0.56 m` in `base_link`, `>= 20 cm` buffer ahead of `+0.36 m` dome) + proportional slow-down (`< 0.85 m`) over `±38°`, bounded guarded escapes (overhead canopy, proprioceptive rear/front stall), and 5× zero `/cmd_vel` shutdown.
3. **Async Semantic & Belief Node (`go2_vlm_node.py` + CUDA `llama-server :18080`)**
   - Runs `Qwen3-VL-2B-Instruct` asynchronously (`live_vlm/` compact grounding + CPU GrabCut `floor_path` + parallel CPU joined-handle rule), projects detections via LiDAR range into `BeliefStore` (`vlm/belief_state.py`: Bayesian log-odds `DoorBelief` / `ObjectBelief` weighted by `loc_conf` and blur gating).
   - Fuses `/map` + verified glass/closed-door virtual walls + non-LiDAR hazards into `/go2/fused_map` (`paint_furniture=False`; furniture stays in `SemanticMapStore` & `/go2/vlm/markers`).
   - Publishes `/go2/vlm/scene` (including `beliefs`, `loc_conf`, `motion_conf`), `/go2/vlm/markers`, and `/go2/vlm/annotated_image/compressed` (`2 Hz`, `RELIABLE`).
4. **Gated Nav2 Live-SLAM Stack (`launch_nav2_gated.py` + `nav2_go2_slam_params.yaml` + `go2_slam_explore_bt.xml`)**
   - `controller_server -> /cmd_vel_raw -> velocity_smoother -> /cmd_vel_nav` and `behavior_server -> /cmd_vel_nav` (never touches `/cmd_vel`).
   - `NavfnPlanner` (`use_astar: true`, `allow_unknown: true`, `tolerance: 0.65`) on `global_costmap` (`/go2/fused_map`, `combination_method: 1`) + `RegulatedPurePursuitController` (`use_cost_regulated_linear_velocity_scaling: true`) on `local_costmap`, both sharing Go2's identical `0.72 × 0.38 m` rectangular `footprint` (`footprint_padding: 0.01`, `inflation_radius: 0.45`, `cost_scaling_factor: 3.0`).
5. **Goals-Only Autonomous Explorer (`go2_nav2_explorer.py`, launched by `scripts/launch_go2_autonomous_site.sh`)**
   - 3-state Nav2 `NavigateToPose` controller (`EXPLORE_FRONTIER` -> `VERIFY_AND_ENTER_DOOR` -> `RETURN_HOME`), **zero `/cmd_vel` publisher**, `--mode {baseline,belief,vlm_chooser}`, strict map/TF readiness gate (`45 s` timeout), `0.65 m` pullback / `0.60 m` arrival, local-sweep alcove bonus, coverage-plateau auto-finish (`< 2.5 m² / 60 s`), spatial anti-loop (`120 s / 1.5 m`), `8 s` no-progress watchdog, `known_free_m2` coverage telemetry, honest `DONE`, `map_wall_break` disabled in `baseline` & gated in `belief`, `CrossModalDisagreementEngine.evaluate_door_belief()`, hysteresis mid-drive glass cancel (`<= 3.5 m`), and Phase 5 bounded-async VLM-as-Chooser (`0.60*geo + 0.30*vlm + 0.10*info`). Legacy reactive explorer archived at `legacy/go2_vlm_explorer.py` (`--reactive`).

---

## 2. Key Technical Decisions (Preserve Across Sessions)

- **No rear LiDAR**: Go2's L1 LiDAR is front-mounted. Rear contact/stall detection MUST remain proprioceptive (`MotionSafetyGuard`: body-frame odom stall, IMU pitch/decel, `/lf/lowstate` `foot_force` imbalance, straight-line gated `|cmd_vyaw| < 0.25` & `|actual_vyaw| < 0.12`).
- **Zero blind `<BackUp>` during exploration**: `go2_slam_explore_bt.xml` intentionally omits `<BackUp>` and `ClearGlobalCostmap`. Reversing is allowed ONLY via `go2_nav2_explorer.py` after confirmed front obstruction, overhead canopy, or `>= 2` same-spot Nav2 aborts (`STUCK_POCKET_ESCAPE`), always guarded by proprioceptive rear contact.
- **Hard safety precedence**: IMU tilt (`>= 15°`), 3D overhead canopy, VLM glass/closed/hazard shields, proprioceptive stall guards, and zero-`/cmd_vel` shutdown always outrank Nav2/exploration commands.
- **LiDAR cannot override VLM `closed` doors**: Prevents glass-door collisions. Closed/glass doors require fresh close-range or 2-pose VLM evidence to flip; confirmed closed/glass doors stamp `2.20 m × 0.36 m` lethal virtual walls on `/go2/fused_map`.
- **Map saving & `Ctrl+C` behavior**: Keep `launch_go2_autonomous_site.sh` `Ctrl+C` behavior unchanged; operators save maps from a second terminal via `./scripts/save_go2_map.sh <site_name>`.
- **Git hygiene**: Never push to git remotes unless the user explicitly asks.

---

## 3. Feature Verification Status

### Implemented & Verified (Live Go2 Hardware + Unit Tests)
- Live L1 LiDAR SLAM + EKF + Foxglove WebSocket streaming (`:8766`) and ArUco station capture.
- Onboard CUDA `Qwen3-VL-2B` grounding (`~2.8–4.1 s` avg on Orin NX), LiDAR projection, `maps/semantic_map.yaml` persistence, visual loop closure, and `/go2/fused_map` publication.
- Stage 2 interactive CLI (`scripts/go2_vlm_cli.py`): multi-step NL missions, Nav2 `NavigateToPose`, HITL Situation Cards (`slippery_floor` approval `'a'/'o'/'h'/'hold'`), and 360° visual person/object search.
- Nav2 Live-SLAM frontier dispatch, free-space pullback, frontier blacklisting, IMU tilt emergency stop (`>= 15°`), and proprioceptive guard without false curved-turn reverses.

### Implemented & Unit-Tested Only (Awaiting Live Go2 Verification on `b63defa`)
- Crisp single-frame `VLM_KEYFRAME_DWELL` (`<= 6.5 s` cap, `4.5 m` / `6.0 m` spacing) + stationary high-confidence (`>= 0.85`, `lidar_fused`) static landmark confirmation.
- Fixed `_publish_fused_map_cb()` ego-disc clear (`self._lookup_pose()`, `0.32 m`) + `global_costmap` `robot_radius: 0.19` / `movement_time_allowance: 6.0` / BT `number_of_retries="1"` to eliminate `Starting point in lethal space!` and `35–45 s` Nav2 hangs.
- Unconditional `/go2/vlm/markers` publishing, `RELIABLE` `2 Hz` `/go2/vlm/annotated_image/compressed`, 3D cyan `vlm_floor_path` arrow marker, updated `go2_foxglove_layout.json` (`/map` off, `/go2/fused_map` + `/go2/explore/markers` on), and live `vlm=fp:..%/lm:..` console telemetry.
- Tighter `map_wall_break` door cap (`4`) and `14 s` door staging timeout.

### Partially Implemented / Unproven on Hardware
- **Autonomous doorway entry (`VERIFY_AND_ENTER_DOOR`)**: Full state machine + 2-view `DoorVerifyController` + scan-to-map consistency (`>= 0.45`) are unit-tested, but in `new_site2` `0/5` queued doors were entered (all `9` were noisy `map_wall_break` gaps and `5/5` hit `staging_timeout`; `num_doors: 0` in `semantic_map.yaml`). Real open-door traversal via Nav2 still needs live validation.
- **Glass-door live avoidance**: Virtual wall stamping (`2.20 m × 0.36 m`) and `GLASS_BARRIER_STOP` / `GLASS_BUMP_PROVEN` are unit-tested, but live closed-glass-door stopping without physical contact has not yet been re-verified since the `b63defa` fixes.

---

## 4. Known Bugs & Risks

1. **VLM latency spikes (`7.5–8.2 s`)**: Observed late in `new_site2` (`VLM #062..#065`) vs. `2.8–3.9 s` early in the run; likely Jetson thermal/GPU contention with SLAM + Nav2 + `foxglove_bridge`. Dwell is now hard-capped at `6.5 s`, so Go2 won't freeze, but slow frames can still miss dwell windows.
2. **Synthetic `map_wall_break` false doors**: Wall-break detection still queues cluttered wall gaps when no real VLM door exists; capped at `4` pending, not yet eliminated.
3. **Untracked file in repo root**: `map_generated.png` is untracked in `/home/unitree/go2_slam_vlm` (left untouched intentionally).

---

## 5. Current Development Priorities

1. **Live hardware verification (`new_site3`)** of `b63defa`:
   - Re-import `ros2_rviz/go2_foxglove_layout.json` in Foxglove Studio and confirm 2D HUD (`/go2/vlm/annotated_image/compressed`) + 3D `vlm_floor_path` arrow + `/go2/fused_map` + `/go2/explore/markers` render cleanly.
   - Verify VLM dwell stays `<= 6.5 s`, Nav2 never hangs `> 15 s` on a blocked frontier, and `SmacPlanner2D` no longer logs `Starting point in lethal space!`.
2. **Validate real open-door detection & entry** (`VERIFY_AND_ENTER_DOOR`) in a live run with actual open/closed doors, and reduce false `map_wall_break` candidates if they still dominate `doors_q`.
3. **Collect clean live mapping/navigation metrics** for the `paper/VERI-Soma/` CogSIMA paper (addressing reviewer items on real-world ablations, drift metrics, and small-n confidence intervals).

---

## 6. Important Files & Responsibilities

| File | Responsibility |
|---|---|
| `ros2_rviz/go2_nav2_explorer.py` | Active 3-state Nav2 autonomous explorer, VLM+LiDAR bearing fusion, crisp VLM dwell, door queue/verify, safety guards, Foxglove explorer markers. |
| `ros2_rviz/go2_vlm_node.py` | Qwen3-VL-2B ROS 2 node, `/go2/fused_map` builder, 3D semantic + `vlm_floor_path` markers, `RELIABLE` 2D HUD stream, Stage 2 NL mission executor. |
| `ros2_rviz/go2_rviz_bridge.py` | Unitree Go2 SDK2 bridge, LiDAR/camera/motion workers, 3D overhead canopy detector, proprioceptive `MotionSafetyGuard`. |
| `ros2_rviz/nav2_go2_slam_params.yaml` | Live-SLAM Nav2 config (`SmacPlanner2D`, `RegulatedPurePursuitController`, `/go2/fused_map` global costmap). |
| `ros2_rviz/go2_slam_explore_bt.xml` | No-`<BackUp>`, no-`ClearGlobalCostmap` Nav2 BT for live-SLAM exploration. |
| `ros2_rviz/go2_foxglove_layout.json` | Foxglove Studio layout (`/go2/fused_map`, `/go2/vlm/markers`, `/go2/explore/markers`, `/go2/vlm/annotated_image/compressed`). |
| `vlm/semantic_map.py` | Metric-semantic-hazard store, two-tier persistence, door reclassification rules, virtual-wall grid fusion, stationary confirmation. |
| `scripts/launch_go2_autonomous_site.sh` | One-command 4-stage field launcher (`SLAM+EKF+Foxglove` -> `Qwen3-VL` -> `Nav2` -> `go2_nav2_explorer.py`). |
| `vlm/topology_belief_graph.py` | Online `TopologicalBeliefGraph`: walked-waypoint merging (`1.0 m`), SLAM-drift snapping, per-edge failure penalty, 4-state hysteresis portals (`180 s` decay), entropy VoI, multi-hop `RETURN_HOME`. |
| `tests/test_go2_nav2_explorer.py` | Core unit tests for Nav2 explorer, safety guards, VLM dwell, 3D floor-path ray, Nav2 params/BT, and Foxglove layout. |

---

## 7. Last Verified Test Results

- **Command**: `python3 -m unittest discover -s tests -p "test_*.py" -v`
- **Result**: **`269/269 OK`** (`0` failures, `0` errors) on 2026-12-17.
- **Live Hardware Status**:
  - 7 clean hardware runs completed across 4 arms (`test_baseline2`: `77.6%`, `eval_baseline`: `75.3%`, `eval_baseline_t1`: `51.6%`, `test_belief`: `78.1%`, `eval_belief_t1`: `46.3%`, `eval_belief_graph_t1`: `50.8%` with `completed_cleanly=True`, `eval_belief_graph_chooser_t1`: `56.6%` with `48.1%` IoU & `31.8 cm` Chamfer; `0` LiDAR hits on `belief_graph` / `belief_graph_chooser`).
  - Doorway-crossing through-pose projection (`detect_doorway_frontier_through_pose`) and 3-phase turn-first `POCKET_ESCAPE` are **unit-tested (`269/269 OK`)** and ready for the final 3 × 5-min live wind-up runs (`eval_belief_t2`, `eval_belief_graph_t2`, `eval_belief_graph_chooser_t2`).
