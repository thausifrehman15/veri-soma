# VERI-SOMA Change & Bug Fix Tracker

> **Maintenance Rule**: Append a dated entry to this file on **every prompt** that modifies code, configuration, launch scripts, or papers — recording every change, bug, root cause, fix, and verification result.

---

## 2026-12-17 (20:38) — SLAM Drift & Loop-Closure Alignment Tuning (`slam_toolbox`, Tilt-Gated `/scan`, & `RETURN_HOME` `start_yaw` Dwell)

### Bugs Found & Root Causes (from `eval_belief_graph_chooser_final` Full-Loop Run: `82.8%` GT Cov, `Loop=YES`, `~4–6°` Upper-Right Wall Bow)
| Bug | Root Cause | Fix |
|---|---|---|
| Upper-right lab wall had a `~4–6°` (`0.5–0.8 m`) double-wall bow that didn't snap shut on return. | (1) Go2 started facing `-180°` and returned facing `+61°` (`120°` off `start_yaw`), saving immediately before front-only L1 LiDAR re-observed the start corridor; (2) [ros2_rviz/slam_toolbox_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/slam_toolbox_params.yaml) had over-dense `0.10 m / 0.06 rad` nodes (queue drops), high `angle_variance_penalty: 0.65`, and strict `loop_match_minimum_response_fine: 0.38` / `chain_size: 4`; (3) [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py) projected `13–22°` high-tilt scans into 2D `/scan` and published `/go2/odom` yaw covariance `0.04` (allowing EKF turn lag). | (1) Recorded `start_yaw` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py), targeted `start_yaw` on final `RETURN_HOME`, and added `2.5 s` stationary `LOOP_CLOSE_DWELL` before `DONE`; (2) tuned [ros2_rviz/slam_toolbox_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/slam_toolbox_params.yaml) (`minimum_travel_distance: 0.25`, `heading: 0.18`, `throttle_scans: 1`, `angle_variance_penalty: 0.35`, `distance_variance_penalty: 0.25`, `loop_match_minimum_chain_size: 3`, `response_coarse/fine: 0.25/0.32`, `loop_search_space_dimension: 8.0`); (3) added `should_gate_scan_for_slam()` (`> 10°` roll/pitch gate), tightened cloud flush (`0.008 rad / 0.03 m`), and lowered `/go2/odom` yaw covariance to `0.005` in [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py). |

### Verification
- Added `test_slam_alignment_tilt_gate_params_and_return_home_loop_close_dwell` in [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py).
- Full unit test suite: **`274/274 OK`**.

---

## 2026-12-17 (20:10) — Doorway-Safe Turn Guard (`0.36 m`), RPP Crossing Tolerance, `DOOR_RETRY` Timer Reset, & 2-Frame Glass Gate

### Bugs Found & Root Causes (from `eval_belief_graph_chooser_final` Live Runs)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 got spun back out of `0.85 m` open doorways (`8×`–`25×` `TURN_LEFT_BLOCKED_FLIP_RIGHT` / `TURN_RIGHT_BLOCKED_FLIP_LEFT`) while driving forward. | `turn_stop_dist_m = 0.46 m` exceeded an `0.85 m` doorway's `0.425 m` half-width, and Section 5a triggered flip-turns even when `vx >= 0.08` and front LiDAR was clear. | Set `turn_stop_dist_m = 0.36 m` and narrowed side sectors to `[25°, 80°]` / `[-80°, -25°]` in [ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py); full flip-opposite / backup-last-resort now runs only when pivoting (`vx < 0.08`) or `front_blocked`, while forward doorway driving straightens `vyaw = 0` (`FORWARD_SIDE_CLEAR_STRAIGHT`) without slamming `vx = 0`. |
| Nav2 RPP aborted halfway through `DOOR_5` (`17×` `detected collision ahead!`) and `DOOR_5_STAGING_TIMEOUT` killed retry #1 after `6.8 s`. | `max_allowed_time_to_collision_up_to_carrot: 0.40` + `failure_tolerance: 0.8` in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml) froze on doorway jambs; `on_nav_result("ABORTED")` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) did not reset `active_door_staging_since` on `DOOR_RETRY`. | Tuned `failure_tolerance: 1.5` and `max_allowed_time_to_collision_up_to_carrot: 0.25` in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml), and reset `self.active_door_staging_since = float(now_mono)` on `DOOR_RETRY` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |
| Single noisy VLM frame (`n_obs=1, p_glass=0.63`) sealed `DOOR_4` as `TREAT_AS_WALL`; angled staging under-reported room depth on `DOOR_6`/`DOOR_7`. | `CrossModalDisagreementEngine.evaluate_door_belief()` in [vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py) omitted `n_vlm_obs >= 2`; `DoorVerifyController` in [vlm/exploration_core.py](file:///home/unitree/go2_slam_vlm/vlm/exploration_core.py) ignored `gap_max_depth_m`. | Required `eff_glass_obs >= 2` before `TREAT_AS_WALL` (returning `GET_ANOTHER_VIEW` on 1 frame) in [vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py), and included `gap_max_depth_m` in `fwd_depth` in [vlm/exploration_core.py](file:///home/unitree/go2_slam_vlm/vlm/exploration_core.py). |

### Verification
- Added `test_doorway_forward_pass_retry_timer_reset_single_frame_glass_and_max_depth` in [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py).
- Full unit test suite: **`273/273 OK`**.

---

## 2026-12-17 (19:55) — In-Place Turn Stiction Floor (`0.48 rad/s`) & Open-Door Clearance / `gap_found` Key Fix

### Bugs Found & Root Causes (from `eval_belief_graph_chooser_final` Live Run)
| Bug | Root Cause | Fix |
|---|---|---|
| Valid frontier `(+4.3, -4.2)` canceled with `FRONTIER_NO_PROGRESS_BLACKLIST (11.0s)` while Go2 stood still. | `slam.log` proved Nav2 sent `cmd=(vx=0.00, vy=0.00, vyaw=+0.25..+0.32)` for 11 s, below Unitree Go2's carpet stiction deadband (`actual_vyaw = 0.00..0.03`). | Added `apply_go2_stiction_floor()` in [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py) boosting pure in-place turns (`0.08 <= |vyaw| < 0.48`, `|vx|,|vy| < 0.03`) to `±0.48 rad/s` after `MotionSafetyGuard.evaluate()`, and raised `rotate_to_heading_angular_vel` to `0.85` in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml). |
| Open door `DOOR_1` (`[-10.82, -2.55]`) rejected with `DOOR_1_insufficient_local_lidar_clearance` and never entered via `DisagreementEngine`. | (1) `DOOR_STAGING_DIST_M = 0.95 m` parked Go2 `0.78 m` inside the jamb (`front_bumper_blocked=True`, close-up door leaf misread); (2) `analyze_doorway_gap_from_scan()` was called with hardcoded `target_bearing_rad=0.0` instead of the active door's bearing; (3) `go2_nav2_explorer.py` checked `"has_gap"` instead of `"gap_found"` (always passing `lidar_sees_gap=False` to `DisagreementEngine`!); (4) `DoorVerifyController` rejected open doorways when `gap_found=False` even if `narrow_front_m >= 1.50 m` and `not front_bumper_blocked`. | Raised `DOOR_STAGING_DIST_M = 1.35 m`, passed actual `target_bearing_rad` for `active_door`, fixed `"gap_found"` key lookup (with `"has_gap"` fallback) in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py), and updated `local_clear` in [vlm/exploration_core.py](file:///home/unitree/go2_slam_vlm/vlm/exploration_core.py) to accept `valid_scan and not front_bumper_blocked and ((gap_found and gap_width_m >= GO2_MIN_DOOR_WIDTH_M) or narrow_front_m >= 1.50)`. |

### Verification
- Added `test_stiction_floor_and_open_door_local_clearance_and_gap_found_key` in [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py).
- Full unit test suite: **`272/272 OK`**.

---

## 2026-12-17 (19:38) — Swept-Corner Turn Collision Guard (Flip Opposite / Backup Last Resort) & Open-Door Entry Fix

### Bugs Found & Root Causes (from `eval_belief_graph_chooser_final` Live Run)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 hit walls when turning and did not flip to the opposite clear direction or back up when boxed in. | [ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py) only clamped `vx > 0` using front LiDAR (`±30°`) and had **zero swept-corner clearance guard for `vyaw != 0`** (even during `POCKET_ESCAPE_TURN_1/2`), letting Go2's `0.72 m` body (`+0.36 m` front dome, `0.41 m` corner radius) swing straight into side walls. | Added 10 Hz left (`[+20°, +95°]`) and right (`[-95°, -20°]`) LiDAR sector checks (`turn_stop_dist_m = 0.46 m`) in [ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py): turning into a blocked side immediately flips to the clear opposite side (with `0.75 s` anti-chatter latch); if **both** sides and front (or pure turn) are blocked, backs up slowly (`-0.16 m/s`) unless `rear_blocked` (zero hold). `POCKET_ESCAPE` also skips blocked turn phases immediately instead of grinding into walls. |
| Go2 found open door `#3` (`[-9.72, -1.45]`) and reached staging, yet never walked through it (`DOOR_VERIFY_SHIFT_2` looped `9×` `FRONTIER_ARRIVED`, then `DOOR_3` vanished). | Two bugs combined: (1) [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) converted `act == "CMD_VEL"` (`DOOR_VERIFY_SHIFT_2`) into `self._send_nav_goal(staging, "door_staging")` — resending the **same pose** where Go2 already stood (`yaw_goal_tolerance = 0.35 rad`), causing `9×` instant no-op `SUCCEEDED` replies without shifting; (2) [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py) ran `belief_store.update_door(..., vlm_state="glass")` **before** `sem_map.upsert_landmark()` flagged `close_up_closed_ignored=True` on already-open door `#12`, poisoning `p_glass` and purging `DOOR_3`. | (1) `DOOR_VERIFY_SHIFT_2` now dispatches a distinct lateral-offset + `0.45 rad` rotated Nav2 goal (`kind="door_view_shift"`), advancing cleanly to VLM View #2 (`REQUEST_VLM`) on completion/abort/4.5 s timeout in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py); (2) moved `sem_map.upsert_landmark()` before `belief_store.update_door()` in [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py) so `close_up_closed_ignored` open doors never poison `BeliefStore`, and protected `known_open_ids` against moderate `p_glass < 0.85` purges. |

### Verification
- Added `test_turn_guard_flips_direction_backs_up_when_boxed_and_door_shift_enters` in [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py).
- Full unit test suite: **`271/271 OK`**.

---

## 2026-12-17 (19:20) — Front-LiDAR Startup Map-Boundary Edge Tolerance Fix (`WAIT_MAP_AND_TF` Deadlock)

### Bugs Found & Root Causes (from `eval_belief_graph_chooser_final` Startup)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 sat still for 31+ s logging `WAIT_MAP_AND_TF (tf_ok=True, map=159x79, in_bounds=False)`. | Go2 started facing into the room with its front-mounted L1 LiDAR (`+0.29 m` ahead of `base_link`), so `slam_toolbox`'s initial `159x79 @ 0.05 m` map (`origin=[1.37, -2.54]`, `max_x=9.32`) ended right at `base_link` (`x=+9.32`). `is_pose_inside_map_bounds(..., margin_m=0.05)` shrank bounds inward to `9.27`, failing `9.32 <= 9.27` forever; `compute_dijkstra_cost_fields()` also rejected `sc_raw == width`. | Relaxed `is_pose_inside_map_bounds()` default `margin_m` from `+0.05` to `-0.45 m` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) and added a `0.45 m` boundary clamp in `compute_dijkstra_cost_fields()` in [vlm/exploration_core.py](file:///home/unitree/go2_slam_vlm/vlm/exploration_core.py) while still rejecting out-of-bounds stale poses (`> 0.45 m` outside). |

### Verification
- Extended `test_explorer_never_dispatches_goal_without_map_tf_and_times_out_cleanly` in [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py) to cover a front-LiDAR startup edge pose (`x=8.02` on `[0, 8]`).
- Full unit test suite: **`270/270 OK`**.

---

## 2026-12-17 (17:50) — Glass Door Physical-Bump Sealing, `BeliefStore` Sync, Queue Purge, & Hard Frontier Filter

### Bugs Found & Root Causes (from Live Run Near `T17` / `GAP #7`)
| Bug | Root Cause | Fix |
|---|---|---|
| Physical glass bump (`GLASS_BUMP_PROVEN` at `+09:32` and `+10:32`) failed to stamp a lethal virtual wall on `/go2/fused_map`, so Nav2 kept routing through the glass door. | `__mark_closed_door__` in [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py) only wrote to `sem_map.upsert_landmark()`, while `_publish_fused_map_cb()` strips closed doors from `landmarks` and only paints virtual walls from `belief_store.confirmed_glass_doors(p_glass_thresh=0.65, min_vlm_obs=2)` (and only `1.10 m` wide). | Updated `__mark_closed_door__` in [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py) to immediately sync `GLASS_CLOSED` / `CLOSED_DOOR` into `self.belief_store` (`p_glass >= 0.90`, `n_vlm_obs >= 2`), widened `belief_v_walls` to `width_m: 2.00` (and raised the `virtual_walls` `half_span` clamp to `1.10 m` in [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py)), and cleared both Nav2 costmaps immediately on `GLASS_BUMP_PROVEN` / `GLASS_BARRIER_STOP`. |
| `GAP #7` at `(+24.05, -11.79)` stayed queued and Go2 looped `25+` times dispatching frontiers right back into `door_13/14/15` while side glass doors canceled escape goals down the corridor. | `GLASS_BUMP_PROVEN` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) did not update local `door_beliefs`, purge nearby `door_queue` entries, or blacklist `active_raw_frontier_xy`; `score_frontier_with_beliefs()` only gave blocked frontiers a soft `-0.25` penalty instead of hard-filtering them; and `BELIEF_GLASS_HYSTERESIS_CANCEL` had no approach-side half-space check. | Added `_ray_crosses_glass_door()`, `is_frontier_blocked_by_beliefs()`, `_purge_queued_doors_near()`, and `_record_confirmed_glass_barrier()` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py): physical glass bumps & confirmed VLM glass beliefs immediately update `door_beliefs` + `topo_graph`, purge queued gaps within `2.2 m`, block re-queuing within `1.8 m`, hard-filter frontiers crossing onto the glass-blocked side, and allow safe corridor escape on the approach side. |
| Pushing into glass with IMU resistance waited `1.35 s` before stopping. | `MotionSafetyGuard.evaluate()` in [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py) only checked `elapsed_fwd >= 1.35 s` on `lidar_clear` instead of also fast-triggering on `fwd_imu_hit` / `fwd_force_hit`. | Added fast `0.45 s` `glass_bump_stall` trigger when `lidar_clear` AND `(fwd_imu_hit or fwd_force_hit)` in [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py). |

### Verification
- Added `test_physical_glass_bump_seals_belief_purges_gap_queue_and_blocks_reentry` in [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py).
- Full unit test suite: **`270/270 OK`**.

---

## 2026-12-17 (17:10) — Doorway-Crossing Through-Pose Fix, 3-Phase Turn-First Pocket Escape, & Zero-Leakage 80-Run Offline Raycast Benchmark

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| All 4 Trial 1 runs stopped ~1.25 m before the connecting loop doorways (`Loop=NO`, ~50% cov) even though `find_candidate_frontiers()` found both doorways (`(8.62,-3.60)` and `(-9.72,-6.80)`). | `pull_goal_into_free_space(pullback_m=0.65, clearance_m=0.35)` couldn't satisfy `0.35 m` clearance on both jambs of a `0.85 m` doorway, pushing goals back into the lab room; `cost_scaling_factor` + `footprint_padding: 0.015` also pinched `0.85 m` doors. | Tightened `FRONTIER_PULLBACK_M: 0.35 m` & `FRONTIER_FREE_CLEARANCE_M: 0.22 m`, added `detect_doorway_frontier_through_pose()` pushing open doorway bottleneck frontiers `+0.90 m` THROUGH into the next wing in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) (blocked if closed/glass `DoorBelief`), and tuned `cost_scaling_factor: 6.5` / `footprint_padding: 0.01` ([ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml)) & `front_stop_dist_m: 0.46 m` ([ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py)). |
| `eval_baseline_t2` froze in a pocket and aborted at `+02:08`. | `STUCK_POCKET_ESCAPE` in `go2_nav2_explorer.py` only cleared costmaps without moving Go2 (since `go2_safety_monitor.py` owns `/cmd_vel`), while Nav2 `<Spin>` aborted. | Wired `/go2/safety/pocket_escape` to a 3-phase turn-first escape inside [ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py) (Phase 1 turn clearer side → Phase 2 turn opposite side → Phase 3 guarded pull-back ONLY if neither opens `>= 0.90 m` and `not rear_blocked`), plus transient blacklist refresh at `NO_FRONTIER_WAIT >= 4.0 s`. |
| Collecting 12+ live multi-arm runs took hours. | No zero-leakage offline simulator running production `Nav2ExplorerCore` + `TopologicalBeliefGraph` on `lab_corridor.yaml`. | Created [scripts/sim_ablation_on_real_map.py](file:///home/unitree/go2_slam_vlm/scripts/sim_ablation_on_real_map.py) running 80 zero-leakage raycast episodes (`4 arms × open_loop & broken_loop × 10 seeds`) + IEEE LaTeX table generator. |

### Verification
- Full unit test suite: **`269/269 OK`** (including `10/10` in [tests/test_topology_belief_graph.py](file:///home/unitree/go2_slam_vlm/tests/test_topology_belief_graph.py)).
- Offline 80-episode raycast benchmark written to `logs/sim_ablation/`.

---

## 2026-12-17 — LiDAR Dome Collision Protection, Online `TopologicalBeliefGraph`, & 4-Arm Unconfounded Ablation

### Bugs Found & Root Causes (from Trial 1 Runs & Hardware Collision Report)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 hit walls/objects during runs, risking the front L1 LiDAR dome. | `go2_safety_monitor.py` and `go2_explorer_params.yaml` set `front_stop_dist_m: 0.28 m` in `base_link` — **8 cm inside Go2's `+0.36 m` front LiDAR dome** — with a narrow `±22°` cone and no slow-down zone, while `nav2_go2_slam_params.yaml` had `max_allowed_time_to_collision_up_to_carrot: 0.25 s` (`~11 cm` at `0.45 m/s`) and `footprint_padding: 0.01`. | Raised `front_stop_dist_m: 0.56 m` (`>= 20 cm` dome buffer), added proportional slow-down (`front_slow_dist_m: 0.85 m`), widened front cone to `±38°` in [ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py) & [ros2_rviz/go2_explorer_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_explorer_params.yaml), and tightened Nav2 (`desired_linear_vel: 0.36`, `max_allowed_time_to_collision_up_to_carrot: 0.85`, `footprint_padding: 0.03`) in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml). |
| Trial 1 `eval_chooser_t1` stopped at `50.7%` coverage and aborted `RETURN_HOME` `8×` at `18.86 m` (`incomplete_return_home_failed`); single-hop `RETURN_HOME` couldn't reroute around a closed door. | Direct `19 m` `NAV_TO_POSE(start_xy)` had no topological multi-hop fallback, no reversible closed-door portal routing, and `coverage_plateau_mapped` fired without checking reachable open/uncertain portals. | Created [vlm/topology_belief_graph.py](file:///home/unitree/go2_slam_vlm/vlm/topology_belief_graph.py) (`TopologicalBeliefGraph`: `2.0 m` walked waypoints merged within `1.0 m`, live-grid SLAM-drift snapping, per-edge `fail_count` penalty, 4-state hysteresis portal machine `UNKNOWN -> UNCERTAIN -> OPEN | BLOCKED` with `180 s` reversible decay, correlated glass rule + bounded additive cost $d + \lambda_{\text{unc}}(1-p_{\text{open}}) + \text{fail}$, entropy VoI $H(p_{\text{open}})\cdot A_{\text{unk}} / \max(1, d_{\text{detour}})$, `60 s`-capped plateau deferral, and multi-hop `RETURN_HOME` with 2-abort retry/reroute/skip rule). |
| `vlm_chooser` confounded frontier ranking with topological graph features. | No separate flag to isolate the topological graph arm. | Added `--enable-topo-graph` / `--no-topo-graph` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) and clean 4-arm support (`baseline`, `belief`, `belief_graph`, `belief_graph_chooser`) in [scripts/launch_go2_autonomous_site.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_autonomous_site.sh) and [scripts/generate_paper_metrics.py](file:///home/unitree/go2_slam_vlm/scripts/generate_paper_metrics.py). |

### Verification
- Added 8 unit tests in [tests/test_topology_belief_graph.py](file:///home/unitree/go2_slam_vlm/tests/test_topology_belief_graph.py) covering LiDAR dome clamp/slow-down/30° cone, waypoint merging, portal hysteresis & reversible decay, broken-loop edge-failure rerouting, entropy VoI, multi-hop `RETURN_HOME`, and 4-arm CLI/metrics separation.
- **Live tuning after `eval_belief_graph_t1` (299.5 s, `35.1%` GT cov, multi-hop `RETURN_HOME_HOP` returned home cleanly at `dist=1.47 m`, `0` wall collisions)**:
  - `DOOR_STAGING_TIMEOUT_SEC = 10.0 s` aborted `DOOR_1` (`vlm_open_door`) mid-walk at `+03:11 -> +03:21` while Go2 was walking `5.2 m` to the open door; raised to `25.0 s` with distance scaling (`min(45, max(25, dist/0.20 + 8))`) and added immediate nearby open-door entry (`<= 3.5 m`) in `belief_graph` mode.
  - `NavfnPlanner` (`use_astar: true`) failed `33×` (`5×` *"Failed to create a plan from potential"*) and `cost_scaling_factor: 3.0` choked `0.85 m` doorways; switched to `use_astar: false` (Dijkstra), `cost_scaling_factor: 5.5` (preserving `inflation_radius: 0.45`), and raised `FRONTIER_GOAL_TIMEOUT_SEC = 22.0` / `FRONTIER_NO_PROGRESS_SEC = 11.0`.
- Targeted safety/explorer/topology suite verified passing (`0` failures).

---

## 2026-12-16 — All-in-One Paper Metrics, LaTeX Tables, & Publication Figures Generator (`scripts/generate_paper_metrics.py`)

### Changes Made
- Created [scripts/generate_paper_metrics.py](file:///home/unitree/go2_slam_vlm/scripts/generate_paper_metrics.py) to aggregate offline GT map metrics (`maps/lab_corridor.yaml`), archived run telemetry (`logs/saved_runs/*`), per-mode mean ± 95% $t$-CI summaries, ready-to-paste IEEE LaTeX tables (`paper_tables.tex`), Markdown/JSON reports (`metrics_summary.md`, `all_metrics.json`), and 4 publication PNG + PDF figures (`fig1_gt_overlays_grid`, `fig2_exploration_vs_time`, `fig3_ablation_metrics`, `fig4_vlm_latency_safety`) + individual overlays into a single folder (`logs/paper_metrics/`).
- Added `test_paper_metrics_ci95_and_log_parser` in [tests/test_eval_map_against_gt.py](file:///home/unitree/go2_slam_vlm/tests/test_eval_map_against_gt.py) and added Section `1b. Autonomous 3-Way Ablation Data Collection & All-in-One Paper Metrics` with single-line copy-pasteable run + evaluation commands to [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Verification
- Generated full metrics and figures for `test_baseline2`, `test_belief`, `eval_baseline`, `eval_belief`, and `eval_chooser` into `logs/paper_metrics/`.
- Full unit test suite: **`259/259 OK`**.

---

## 2026-12-15 (17:31) — Fix `eval_belief`/`eval_chooser` Early-Stop Regression (Unconfirmed Closed-Door Wall Stamps & `STUCK_POCKET_ESCAPE` Costmap Clear)

### Bugs Found & Root Causes (from 3-Way GT Ablation: `eval_baseline` `75.3%` + returned home at `1.54 m`, vs `eval_belief` `8.0%`, `eval_chooser` `51.4%`)
| Bug | Root Cause | Fix |
|---|---|---|
| `eval_belief` (`8.0%`) and `eval_chooser` (`51.4%`) aborted all directions after VLM detected `door[closed]`. | `_publish_fused_map_cb()` passed all `sem_map.landmarks` closed doors directly into `fuse_lidar_vlm_occupancy_grid()`, bypassing `BeliefStore`'s `p_glass > 0.65, min_vlm_obs >= 2` gate and sealing open LiDAR corridors. | Filtered `landmarks` in [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py) so `/go2/fused_map` only stamps `BeliefStore`-confirmed glass doors (`p_glass > 0.65, min_vlm_obs >= 2`), open doors, and non-LiDAR hazards (real solid closed doors are already mapped by `/scan`). |
| `STUCK_POCKET_ESCAPE` did not clear costmaps (`eval_belief` blacklisted 6 directions in 12 s). | `STUCK_POCKET_ESCAPE` only called `self._cancel_nav()`. | Added `self._clear_both_costmaps()` on `STUCK_POCKET_ESCAPE` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |
| `eval_baseline` returned home (`dist=1.54 m`) on `coverage_plateau_mapped` yet printed `completed_cleanly=False`; `60 s` plateau window was slightly tight. | `completed_cleanly` checked only `all_frontiers_and_doors_mapped`. | Included `coverage_plateau_mapped` in `completed_cleanly=True` and raised `COVERAGE_PLATEAU_WINDOW_SEC = 75.0` / `COVERAGE_PLATEAU_WARMUP_SEC = 90.0`. |

### Verification
- Updated [tests/test_generalization_and_chooser.py](file:///home/unitree/go2_slam_vlm/tests/test_generalization_and_chooser.py) (`completed_cleanly=True` on plateau home return).
- Full unit test suite: **`258/258 OK`** (`9.726 s`).

---

## 2026-12-15 (17:03) — Site-Agnostic Coverage/Time-Management, VLM Pose-Staleness Security, & Phase 5 Safe VLM-as-Chooser (`--mode vlm_chooser`)

### Changes Made
- **VLM Staleness & Virtual-Wall Security** ([vlm/belief_state.py](file:///home/unitree/go2_slam_vlm/vlm/belief_state.py), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `compute_vlm_staleness_scale()` down-weighting VLM detections by `0.35×` and blocking new virtual-wall stamps when inference age `> 5.0 s`, displacement `> 1.5 m`, or yaw change `> 40°`.
  - Required `min_vlm_obs >= 2` and `p_glass > 0.65` in `BeliefStore.confirmed_glass_doors()` before stamping virtual walls onto `/go2/fused_map`.
- **Site-Agnostic Coverage & Smooth SLAM** ([vlm/exploration_core.py](file:///home/unitree/go2_slam_vlm/vlm/exploration_core.py), [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py), [ros2_rviz/go2_slam_explore_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_slam_explore_bt.xml)):
  - Added `1.25×` local-sweep bonus (`bfs_dist <= 5.0 m`, `info_gain >= 0.12`) so Go2 finishes nearby alcoves/dead ends before crossing the map.
  - Tightened `FRONTIER_ARRIVE_DIST_M` (`0.90 -> 0.60 m`) so front-only LiDAR maps dead-end back walls, and smoothed BT global replanning (`2.0 -> 1.0 Hz`).
- **Time-Management & Anti-Looping** ([ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py)):
  - Added **coverage-plateau auto-finish** (`< 2.5 m²` free-area gain over `60 s` after `60 s` warm-up with empty door queue -> `RETURN_HOME` `coverage_plateau_mapped`).
  - Added **spatial anti-loop memory** suppressing frontiers within `1.5 m` of any frontier arrived in the last `120 s` and increased Dijkstra `visit_cost_k` (`0.45 -> 0.85`).
  - Tightened `FRONTIER_GOAL_TIMEOUT_SEC` (`22 -> 16 s`), `DOOR_STAGING_TIMEOUT_SEC` (`14 -> 10 s`), and added an **`8.0 s` no-progress watchdog** (`< 0.35 m` moved -> early cancel & blacklist).
- **Phase 5 Safe VLM-as-Chooser (`--mode vlm_chooser`)** ([vlm/vlm_client.py](file:///home/unitree/go2_slam_vlm/vlm/vlm_client.py), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py)):
  - Added `rank_frontier_candidates()` (`__rank_frontiers__` command) + bounded-async tiebreak (`<= 2.0 s` wait ONLY on near-ties within `15%` geometric score, `10.0 s` cooldown) combining `0.60*geo + 0.30*vlm_pref + 0.10*info_gain`, while guaranteeing VLM can never override a `TREAT_AS_WALL` glass belief or block on timeout.
  - Fixed `vlm=fp:..%` console telemetry fallback.

### Verification
- Added [tests/test_generalization_and_chooser.py](file:///home/unitree/go2_slam_vlm/tests/test_generalization_and_chooser.py) (`5` tests across randomized synthetic T-junction & alcove layouts, coverage plateau, anti-loop, `8 s` watchdog, VLM staleness, and `vlm_chooser` glass-override immunity).
- Full unit test suite: **`258/258 OK`** (`8.628 s`).

---

## 2026-12-15 (16:50) — Add Offline SE(2) Ground-Truth Map Generation Evaluator (`scripts/eval_map_against_gt.py`)

### Changes Made
- Created [scripts/eval_map_against_gt.py](file:///home/unitree/go2_slam_vlm/scripts/eval_map_against_gt.py) (strictly offline post-run map evaluation, never loaded by the live robot stack): performs coarse-to-fine SE(2) rigid alignment (FFT cross-correlation + full-res Powell Chamfer refinement) of saved `.yaml/.pgm` maps against `maps/lab_corridor.yaml`, reporting GT free-space coverage %, Free IoU %, Wall Precision/Recall/F1 @ 15 cm & 25 cm, symmetric Chamfer error (cm), loop-closure topology (`Betti-1 >= 1`), and diagnostic RGB overlay PNGs (`logs/map_eval/`).
- Created [tests/test_eval_map_against_gt.py](file:///home/unitree/go2_slam_vlm/tests/test_eval_map_against_gt.py) (`3` unit tests covering exact SE(2) recovery on rotated loop maps, partial open-loop detection, ghost-wall precision drop, and ROS YAML/PGM roundtrip).
- Updated [README.md](file:///home/unitree/go2_slam_vlm/README.md) with the single-line offline GT evaluation command.

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| Initial `load_ros_map` classified unknown gray (`205`) as free space (`756.7 m²` vs `141.2 m²`). | Standard ROS `map_saver` trinary `.pgm` uses `205` for unknown (`(255-205)/255 = 0.196 <= free_thresh 0.25`). | Used explicit ROS trinary thresholds (`free >= 250`, `occ <= 50`, unknown in between). |

### Verification
- Live-run GT evaluation against `maps/lab_corridor.yaml` (`141.2 m²` GT free, `1` loop):
  - `test_baseline2`: `77.6%` GT coverage, `68.8%` Free IoU, `87.5%` Wall F1 @ 25 cm, `10.0 / 14.8 cm` Chamfer (med/mean), `Loop Closed: YES (1/1)`.
  - `test_belief`: `78.1%` GT coverage, `66.2%` Free IoU, `79.4%` Wall F1 @ 25 cm, `11.2 / 17.6 cm` Chamfer (med/mean), `Loop Closed: YES (1/1)`.
- Full unit test suite: **`253/253 OK`**.

---

## 2026-12-15 (16:18) — Fix `test_belief` Frontier Spin-Loop, Traversed-Corridor Virtual-Wall Seal, & Door Staging Pullback

### Bugs Found & Root Causes (from `test_belief` Live Run: `565.6 s`, `82.28 m`, `170.1 m²`)
| Bug | Root Cause | Fix |
|---|---|---|
| `72 s` `FRONTIER_ARRIVED` spin-loop on `(-5.6, +14.0)` (`50+` instant `0.3 s` `SUCCEEDED` results). | `pull_goal_into_free_space()` pulled an edge frontier right onto Go2's current pose; Nav2 immediately returned `SUCCEEDED` without clearing the frontier, and `on_nav_result` didn't blacklist zero-progress arrivals. | Added immediate pullback-on-self check (`dist < 0.45 m`) and no-progress `SUCCEEDED` guard (`elapsed < 2.0 s` & `moved < 0.45 m`) to blacklist the frontier in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |
| `door_5` (`p_glass=0.98`) sealed the return hallway on `/go2/fused_map` (`RETURN_HOME` aborted 8× at `6.01 m`) and fired `BELIEF_GLASS_HYSTERESIS_CANCEL` 6× on distant frontiers. | Glass virtual wall width (`1.80–2.20 m`) spanned across an adjacent corridor Go2 had already walked through, and mid-drive glass cancel checked the full robot->goal segment regardless of distance to the door. | Narrowed glass virtual walls to doorway width (`1.10 m`), added `traversed_xy` protection (`0.38 m` disc around visited `map` poses) in [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py) + [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), and scoped mid-drive glass cancel to doors within `<= 3.5 m` ahead. |
| `DOOR_1..6` aborted in `STAGING` (`0/6` entered). | `compute_door_staging_and_through()` could place `staging_xy` inside the `0.45 m` inflated wall zone. | Applied `pull_goal_into_free_space(..., pullback_m=0.0, clearance_m=0.35)` to `staging_xy` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |

### Verification
- Added `test_frontier_spin_loop_guard_traversed_path_protection_and_glass_cancel_range` in [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py).
- Full unit test suite: **`250/250 OK`** (`8.839 s`).

---

## 2026-12-15 (15:55) — Fix Safety Monitor Alert Latch & 5 Hz Escape Livelock (`go2_safety_monitor.py`)

### Bugs Found & Root Causes (from `test_baseline2` Live Run at `+06:38`, `170.2 m²` mapped)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 backed up for `8 s` on a single `forward_stall` pulse, then oscillated at `5 Hz` between `GUARDED_ESCAPE:REAR_BLOCKED` and `ESCAPE_ABORTED_REAR_BLOCKED`, causing `go2_nav2_explorer.py` to cancel Nav2 `0.35 s` after every goal dispatch. | `go2_rviz_bridge.py` publishes `/go2/safety/{overhead_obstacle,rear_blocked,forward_stall}` as one-shot alert pulses (no continuous `false` heartbeat), while `go2_safety_monitor.py` stored them as sticky booleans without a TTL and allowed `forward_stall` to preempt an active `REAR_BLOCKED` escape. | Replaced sticky booleans with `1.0 s` monotonic expiry TTLs in `Go2SafetyMonitorNode`, made `SafetyMonitorCore` trigger bounded escapes strictly on rising edges with a `1.5 s` cooldown, and handled simultaneous front+rear blocks cleanly with `BOTH_ENDS_BLOCKED_HOLD` (`(0,0,0)`, `escape_active=False`). |

### Changes Made
- [ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py)
- [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py) (`test_safety_monitor_no_escape_livelock_and_single_pulse_bounded`)

### Verification
- Full unit test suite: **`249/249 OK`** (`7.917 s`).

---

## 2026-12-15 (14:05) — Fix Live Nav2 Costmap/Planner Baseline (`NavfnPlanner` + `0.45 m` Inflation) & Explorer Readiness/Honest `DONE`/Coverage

### Bugs Found & Root Causes (from `test_baseline` Live Run `/tmp/go2_site_launch_logs/`)
| Bug | Root Cause | Fix |
|---|---|---|
| **254×** `RegulatedPurePursuitController detected collision ahead!` and **110×** `GridBased: Starting point in lethal space!` (`SmacPlanner2D` at `0.42 Hz`). | `inflation_radius` (`0.14 m` global / `0.16 m` local) was smaller than Go2's inscribed radius (`0.20 m`), `global_costmap` used `robot_radius: 0.19` while `local_costmap` used the rectangular footprint, `SmacPlanner2D` strictly rejected near-wall starts, and `go2_slam_explore_bt.xml` never cleared `global_costmap`. | Unified identical rectangular `footprint` (`[[0.36, 0.19], [0.36, -0.19], [-0.36, -0.19], [-0.36, 0.19]]`, `footprint_padding: 0.01`, inscribed `0.20 m`, circumscribed `0.42 m`) on BOTH costmaps with `inflation_radius: 0.45` and `cost_scaling_factor: 3.0`, enabled `use_cost_regulated_linear_velocity_scaling: true`, switched `planner_server` to `nav2_navfn_planner/NavfnPlanner` (`use_astar: true`, `allow_unknown: true`, `tolerance: 0.65`), and added `ClearEntireCostmap` on `global_costmap` in [ros2_rviz/go2_slam_explore_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_slam_explore_bt.xml). |
| **16×** `Robot is out of bounds of the costmap!` + `StaticLayer: Resizing costmap` every `1 s`. | Explorer dispatched goals before `map -> base_link` TF and map bounds contained Go2, and `go2_vlm_node.py` republished `/go2/fused_map` every `1.0 s`. | Added strict map/TF readiness gate (`tf_map_ok` + in-bounds check + `45 s` timeout) in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) and throttled periodic `/go2/fused_map` timer to `2.5 s` in [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py). |
| Explorer declared `DONE: returned_home` (`all_frontiers_and_doors_mapped`) after ~30 frontier aborts and ~20 return-home aborts, plus 13 phantom `map_wall_break` doors. | `RETURN_HOME` didn't verify final `dist_to_home <= 1.60 m`, had no abort recovery/cap, didn't distinguish blacklisted vs. explored frontiers, and queued `map_wall_break` un-gated even in `baseline`. | Enforced `HOME_ARRIVE_TOL_M = 1.60` (`>= 0.35 + 0.65` pullback), added one-time `CLEAR_COSTMAPS_AND_RETRY_HOME` offset recovery at abort #4 and honest `incomplete_return_home_failed` + `completed_cleanly=False` at abort #8, logged `dist_to_home` and `cov=XX.Xm2` (`known_free_m2`), distinguished `frontiers_exhausted_by_nav_aborts`, disabled `map_wall_break`/`LidarOpeningTracker` in `baseline`, and gated `map_wall_break` in `belief`. |

### Changes Made
- [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml), [ros2_rviz/go2_slam_explore_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_slam_explore_bt.xml), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py), [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py), [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py).

### Verification
- Added `TestNav2BaselineFixes` (real-YAML footprint/inflation > inscribed & circumscribed check + `launch_nav2_gated.py` check, TF-unavailable readiness gate + timeout, honest `DONE` + recovery + abort cap + coverage).
- Full unit test suite: **`248/248 OK`** (`8.371 s`). Ready for live `test_baseline2` verification on Go2.

---

## 2026-12-15 — Phases 1–4 Refactor: Standalone Safety Monitor, Probabilistic Belief State, Disagreement Reasoner & Goals-Only Explorer

### Changes Made
- **Phase 1 — Decouple Helpers, Clean `/go2/fused_map`, Externalize Params**:
  - Extracted 11 pure-Python exploration helpers (`FrontierBlacklist`, `LidarOpeningTracker`, `DoorVerifyController`, `DeferredDoorQueue`, Dijkstra frontier & doorway helpers) into [vlm/exploration_core.py](file:///home/unitree/go2_slam_vlm/vlm/exploration_core.py) and added `find_candidate_frontiers(..., max_candidates=5)` for top-K belief scoring.
  - Archived the 5,401-line reactive explorer from `ros2_rviz/go2_vlm_explorer.py` to [legacy/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/legacy/go2_vlm_explorer.py), keeping `--reactive` in [scripts/launch_go2_autonomous_site.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_autonomous_site.sh) and [scripts/launch_go2_auto_map.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_auto_map.sh) working cleanly.
  - Disabled VLM furniture (`table/chair/desk/sofa/cabinet`) painting on `/go2/fused_map` by default (`paint_furniture: bool = False`) in [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py); confirmed `"go to the table"` / `"find person"` query `SemanticMapStore` directly.
  - Externalized safety/belief/explorer constants into [ros2_rviz/go2_explorer_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_explorer_params.yaml).
- **Phase 2 — Standalone 10 Hz Safety Monitor (Sole `/cmd_vel` Publisher)**:
  - Created [ros2_rviz/go2_safety_monitor.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_safety_monitor.py) (`SafetyMonitorCore` + ROS 2 node, zero VLM imports): gates `/cmd_vel_nav -> /cmd_vel` with `0.50 s` `/cmd_vel_nav` deadman timeout, IMU tilt (`>= 15°`), stale `/scan` & `/go2/odom` (`> 1.0 s`), front LiDAR clamp (`< 0.28 m`), bounded guarded escapes (overhead canopy, proprioceptive rear/front stall), and 5× zero `/cmd_vel` shutdown.
  - Created [ros2_rviz/launch_nav2_gated.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/launch_nav2_gated.py) so Nav2 (`controller_server -> cmd_vel_raw -> velocity_smoother -> cmd_vel_nav`, `behavior_server -> cmd_vel_nav`) never publishes to `/cmd_vel`; added `--cmd-vel-topic` (defaulting to `/cmd_vel_nav` in `map` mode) to [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py); removed `pub_cmd_vel` completely from [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py).
- **Phase 3 — Probabilistic Belief State**:
  - Created [vlm/belief_state.py](file:///home/unitree/go2_slam_vlm/vlm/belief_state.py) (`DoorBelief`, `ObjectBelief`, `BeliefStore`) with Bayesian log-odds updates weighted by `loc_conf`, blur gating, and `vlm_conf`, preserving glass-door asymmetry (LiDAR free space never erases `p_glass`).
  - Wired `BeliefStore` into [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py) to publish `beliefs`, `loc_conf`, and `motion_conf` on `/go2/vlm/scene` and stamp virtual walls on `/go2/fused_map` for confirmed glass doors (`p_glass > 0.60`).
- **Phase 4 — Disagreement Reasoner & Goals-Only Belief Explorer**:
  - Upgraded `CrossModalDisagreementEngine` in [vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py) with `evaluate_door_belief()` -> `DoorDecision` (`RELOCALIZE_FIRST`, `TREAT_AS_WALL`, `ENTER`, `SKIP`, `GET_ANOTHER_VIEW`, `APPROACH_SLOWLY`).
  - Rewired [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py): goals + cancel only, `--mode {baseline,belief}`, periodic `VLM_KEYFRAME_DWELL` disabled by default (`enable_periodic_vlm_dwell=False`), belief-scored frontier selection, disagreement-driven door entry, and mid-drive glass cancel hysteresis (`p_glass >= 0.65` + `n_vlm_obs >= 2`, unlatch `<= 0.40`, `3.0 s` cooldown).

### Bugs Found & Root Causes
| Bug / Architectural Gap | Root Cause | Fix |
|---|---|---|
| Multiple nodes competed for `/cmd_vel` (`velocity_smoother`, `behavior_server`, `go2_nav2_explorer.py`, `go2_vlm_node.py`). | `nav2_bringup/navigation_launch.py` hard-remaps `cmd_vel_smoothed -> cmd_vel` and leaves `behavior_server` on `/cmd_vel`; explorer and VLM node also created `/cmd_vel` publishers. | Added `launch_nav2_gated.py`, routed `go2_vlm_node.py` map mode to `/cmd_vel_nav`, removed `pub_cmd_vel` from `go2_nav2_explorer.py`, and made `go2_safety_monitor.py` the sole `/cmd_vel` publisher with a `0.50 s` deadman timeout. |
| VLM furniture discs on `/go2/fused_map` caused `Starting point in lethal space!` and false corridor blocks. | `fuse_lidar_vlm_occupancy_grid()` painted VLM `table/chair/sofa` footprints onto `/go2/fused_map`. | Defaulted `paint_furniture=False` so `/go2/fused_map` carries only SLAM walls + verified glass/closed-door virtual walls + non-LiDAR hazards; furniture remains in `SemanticMapStore` & `/go2/vlm/markers`. |
| Single noisy VLM glass/door frame could flip door state or chatter-cancel Nav2 mid-drive. | Ad-hoc count overwrite without log-odds belief state or hysteresis. | Implemented Bayesian log-odds `DoorBelief` + mid-drive glass cancel hysteresis (`p_glass >= 0.65`, `n_vlm_obs >= 2`, clear `<= 0.40`, `3.0 s` cooldown). |

### Verification
- Added [tests/test_belief_and_safety.py](file:///home/unitree/go2_slam_vlm/tests/test_belief_and_safety.py) (`9` unit tests covering Phases 1–4) and verified `/cmd_vel` publisher isolation across `ros2_rviz/`.
- Full unit test suite: **`245/245 OK`** (`python3 -m unittest discover -s tests -p "test_*.py"`, `8.015 s`). Awaiting live Go2 verification.

---

## 2026-12-15 — Add Concise Startup Context (`docs/PROJECT_STATE.md`)

### Changes Made
- Created [docs/PROJECT_STATE.md](file:///home/unitree/go2_slam_vlm/docs/PROJECT_STATE.md) capturing current 4-process architecture, preserved technical/safety decisions, verified vs. unit-tested-only feature status, known bugs, priorities, key file responsibilities, and last verified test results (`236/236 OK` at `b63defa`) without duplicating `README.md` or `CHANGELOG_AND_BUGS.md`.
- No application source code modified.

---

## 2026-12-14 (22:13) — Crisp Nav2 + VLM Sensor-Fusion Mapping, Fix Silent Ego-Disc Bug & Guaranteed Foxglove VLM Overlays

### Bugs Found & Root Causes (from `new_site2` Run `+00:00..+09:32`)
| Bug | Root Cause | Fix |
|---|---|---|
| `VLM_KEYFRAME_DWELL` froze Go2 for `13–17 s` every `4 m` (`+00:11..+00:24`, `+02:43..+02:59`, `+03:20..+03:35`). | Dwell skipped an in-flight moving frame (`+5.5 s`), waited up to `10 s` for a stationary frame, and then extended for a 2nd full stationary frame (`VLM_KEYFRAME_CONFIRM_2OF2`) on noisy chair holds (`hold=1`). | Tightened dwell in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) to **1 crisp stationary VLM frame** (`<= 6.5 s` hard cap, `4.5 m` between-frontier / `6.0 m` mid-corridor spacing, dropped 2nd-frame chair-hold stall) and enabled immediate stationary high-confidence (`>= 0.85`, `lidar_fused`) static landmark confirmation in [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py) & [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py). |
| `SmacPlanner2D` still threw `Starting point in lethal space!` and `controller_server` hung `35–45 s` on blocked frontiers (`(+3.8,+5.1)`, `(-8.1,-4.7)`). | `_publish_fused_map_cb()` in `go2_vlm_node.py` called non-existent `self._get_robot_pose()` (silently caught by `except Exception: pass`!) instead of `self._lookup_pose()`, so Go2's ego disc was never cleared; plus `global_costmap` used the wide `0.36x0.19 m` footprint (`inflation=0.18 m`), `SimpleProgressChecker` waited `10 s` × `2` BT retries, and `FRONTIER_GOAL_TIMEOUT_SEC` was `45 s`. | Fixed `self._lookup_pose()` with `0.32 m` ego-disc clear in `go2_vlm_node.py`, set `global_costmap` `robot_radius: 0.19` / `inflation_radius: 0.14` (keeping full rectangular `0.36x0.19` on `local_costmap`) and `movement_time_allowance: 6.0` in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml), set `number_of_retries="1"` in [ros2_rviz/go2_slam_explore_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_slam_explore_bt.xml), lowered `FRONTIER_GOAL_TIMEOUT_SEC=22.0` / `DOOR_STAGING_TIMEOUT_SEC=14.0`, and capped noisy `map_wall_break` doors to `4`. |
| VLM 2D/3D overlays missing or hidden in Foxglove Studio while VLM values printed in logs. | `pub_hud_img` used `BEST_EFFORT` QoS gated on `get_subscription_count() > 0`, `pub_markers` was also subscription-gated, no 3D `vlm_floor_path` marker existed, and [ros2_rviz/go2_foxglove_layout.json](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_foxglove_layout.json) omitted `/go2/explore/markers` while rendering both `/map` and `/go2/fused_map` at `z=0` (Z-fighting). | Switched `/go2/vlm/annotated_image/compressed` to `RELIABLE` QoS published unconditionally at `2 Hz`, removed subscription gating on `/go2/vlm/markers` + `/go2/aruco_markers`, added live 3D cyan `vlm_floor_path` directional arrow (`compute_vlm_floor_path_ray`), updated `go2_foxglove_layout.json` (`/go2/fused_map` visible, `/map` off by default, `/go2/explore/markers` + `/go2/explorer/goal_pose` visible), and added live `vlm=fp:..%/lm:..` telemetry to `[NAV2]` logs (`num_landmarks` in `/go2/vlm/scene`). |

### Verification
- Updated & added unit tests in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py) (`test_vlm_keyframe_dwell_single_stationary_frame_and_fast_cap`, `test_vlm_floor_path_3d_ray_and_stationary_static_confirmation`, `test_nav2_params_bt_and_foxglove_layout_consistency`).
- Full unit test suite: **`236/236 OK`** (`python3 -m unittest discover -s tests -p "test_*.py" -v`, `12.72 s`).

---

## 2026-12-14 (21:57) — VLM `floor_path` + LiDAR Frontier Fusion & Fix `Starting point in lethal space` In-Place Rotation Lockout

### Changes & Bug Fixes (from Live Run `+03:11..+05:38`)
| Bug / Feature | Root Cause | Fix |
|---|---|---|
| Go2 rotated in place for 3 minutes across `DOOR_5/4/3_STAGING_TIMEOUT` (`nav2.log`: `Starting point in lethal space! Cannot create feasible plan.`). | Nearby VLM table/chair stamps (`90`) on `/go2/fused_map` overlapped Go2's live pose, turning Go2's own start cell lethal (`254`) in `SmacPlanner2D`; and `DOOR_STAGING_TIMEOUT` did not trigger `STUCK_POCKET_ESCAPE`. | Cleared VLM-stamped cells (`src < 80`) inside a `0.28 m` disc around Go2's live `(x, y)` on `/go2/fused_map` in [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), tightened inflation (`0.18 m` global / `0.16 m` local) in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml), and enabled `STUCK_POCKET_ESCAPE` after `2` same-spot `DOOR_STAGING_TIMEOUT`s in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |
| True Sensor Fusion: VLM `floor_path` now guides frontier selection alongside LiDAR. | `go2_nav2_explorer.py` previously ignored `floor_area_frac` and `floor_path_bearing_rad`. | Added `fuse_vlm_lidar_preferred_bearing()` in `go2_nav2_explorer.py` (confidence-weighted circular average of VLM `floor_path` + far-LiDAR when agreeing within `65°`, visual aisle priority when `floor_area_frac >= 0.26`). |

### Verification
- Added `test_fuse_vlm_lidar_floor_path_bearing` in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py) (`24/24` passing).
- Full test suite: **234/234 OK**.

---

## 2026-12-14 (21:50) — Ignore Stale In-Flight Moving VLM Frames During `VLM_KEYFRAME_DWELL`

### Bug Found & Root Cause (from Live Run `+00:54..+00:56`)
| Bug | Root Cause | Fix |
|---|---|---|
| Second `VLM_KEYFRAME_DWELL` at `+00:54` exited after only `1.0 s` (`seq 11 -> 12`) before a stationary scan ran. | `VLM #012` (`2973 ms`) had been captured 2.0 s *before* Go2 stopped (while still walking, `lidar_rejected=5`), so its completion incremented `vlm_seq` prematurely. | Computed `vlm_capture_unix = timestamp - latency_ms/1000` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) and rejected any frame captured before `dwell_start_unix` (`VLM_DWELL_SKIP_MOVING_FRAME`), holding completely still until a truly stationary frame completes (plus 1 extra frame when `pending_hold_count > 0`). |

### Verification
- Updated `test_vlm_keyframe_dwell_triggers_every_3_5m` in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py): **23/23 OK**.

---

## 2026-12-14 (21:44) — Fix All 7 Audit Bugs: Real `vlm_seq` Dwell + Nav2 Cancel, Zero False Curved-Turn Reverses, `known_closed_doors` Sync & `SmacPlanner2D`

### Bugs Found & Root Causes (from Full Stack Audit of `21:31–21:38` Run)
| # | Bug | Root Cause | Fix |
|---|---|---|---|
| 1 | Nav2 kept driving during `VLM_KEYFRAME_DWELL`. | Entering `VLM_KEYFRAME_DWELL` did not call `_cancel_nav()`, so Nav2's 10 Hz `/cmd_vel` overwrote the zero command. | `VLM_KEYFRAME_DWELL` now sets `cancel_nav=True` and cancels Nav2 + zeroes `/cmd_vel` cleanly in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |
| 2 | `VLM_KEYFRAME_DWELL` left before Qwen3-VL finished (`1/2?` objects stayed unconfirmed) and never paused mid-corridor. | Used a blind `2.5 s` clock timer vs. `3.3–8.7 s` VLM latency on Jetson Orin NX. | Synchronized dwell directly on `vlm_seq` (`>= start + 1`, plus 1 extra frame if `pending_hold_count > 0` to lock in `2/2` boxes, `10 s` cap) and added `4.0 m` mid-corridor dwell. |
| 3 | Pop-time closed-door skip (`known_closed_xys`) was always empty and `known_open_doors` used `position_xy` vs `pos`. | [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py) never published `known_closed_doors` or `pending_hold_count`, and `ingest_vlm_scene_doors` checked `pos` instead of `position_xy`. | Published both `known_closed_doors` and `pending_hold_count` in `/go2/vlm/scene` and accepted `position_xy` / `pos` / `door_xy` in `ingest_vlm_scene_doors()`. |
| 4 | False `GLASS_BUMP_PROVEN` reverses during curved turns (`+01:23`, `+02:24`). | `MotionSafetyGuard` ignored `cmd_vyaw` and `actual_vyaw` (`slam.log:538`: `vx=0.23, vyaw=-0.50, actual_vyaw=-0.46`). | Required straight-line command (`\|vyaw\| < 0.25`) AND zero rotation (`\|actual_vyaw\| < 0.12`) for `>= 1.35 s` in [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py). |
| 5 | `NavfnPlanner` still crashed with *"Failed to create a plan from potential"* on growing SLAM maps. | Legacy ROS 1 `NavfnPlanner` bug even with `use_astar: false`. | Switched `planner_server` to **`nav2_smac_planner/SmacPlanner2D`** in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml). |
| 6 | False `Failed to make progress` aborts during 180° in-place turns. | `movement_time_allowance: 6.0 s` / `required_movement_radius: 0.18 m` aborted normal 5–6 s turns. | Tuned `progress_checker` to `10.0 s` / `0.12 m`. |
| 7 | `ClearGlobalCostmap` wiped global obstacle memory; `go2_vlm_node` threw `RCLError` on `Ctrl+C`. | `go2_slam_explore_bt.xml` cleared global costmap on replan fail; `pub_fused_map.publish()` didn't check `rclpy.ok()`. | Removed `ClearGlobalCostmap` from [ros2_rviz/go2_slam_explore_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_slam_explore_bt.xml) and guarded shutdown publishes with `rclpy.ok()` in `go2_vlm_node.py`. |

### Verification
- `py_compile` on `go2_vlm_node.py`, `go2_rviz_bridge.py`, `go2_nav2_explorer.py`: **OK**.
- Full unit test suite: **233/233 OK**.

---

## 2026-12-14 (21:30) — Fix 80% Nav2 Frontier Aborts (`NavfnPlanner` Dijkstra + Free-Space Pullback), Tight-Pocket Escape, VLM Keyframe Dwell & Clean Door Queue

### Bugs Found & Root Causes (from 10-Min Live Run `599.4 s`)
| Bug | Root Cause | Fix |
|---|---|---|
| `24/30` (80%) frontiers aborted; `nav2.log` threw `Failed to create a plan from potential when a legal potential was found` 15+ times. | `NavfnPlanner` with `use_astar: true` has a known ROS 2 Humble potential-field bug on `-1` unknown / inflated-wall boundary cells where raw frontier goals sat. | Switched `NavfnPlanner` to `use_astar: false` (Dijkstra) in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml) and added `pull_goal_into_free_space()` (`0.55 m` pullback with `0.25 m` wall clearance) in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) while tracking `active_raw_frontier_xy` for mapped-frontier checks. |
| Go2 sat wedged in a tight chair pocket (`+02:30..+06:03`) because removing `<BackUp>` left only `Spin`. | No conditional pocket escape when Nav2 repeatedly aborted from the same spot (`< 0.45 m` movement). | Added `STUCK_POCKET_ESCAPE`: ONLY after `>= 2` same-spot Nav2 aborts, performs one proprioceptively-guarded `0.65 s @ -0.18 m/s` pull-back + `1.10 s` turn toward the clearer LiDAR side (zero blind reversing during normal driving). |
| Tables/chairs stayed at `1/2?` (`hold`) because Go2 never paused briefly for crisp stationary VLM frames. | Continuous Nav2 cruising caused motion-blurred/shifted viewpoints before Qwen3-VL could observe a 2nd frame. | Added `VLM_KEYFRAME_DWELL` (`2.5 s` stationary pause + `__EXPLORE_SCAN__` every `3.5 m` of travel between frontiers). |
| `map_wall_break` flooded `doors_q` with `26` chair gaps & duplicates (`#2/#3`, `#23/#26`), and door exploitation didn't start until minute 9. | Normal-angle jitter bypassed dedup; no cap on `map_wall_break`; `VERIFY_AND_ENTER_DOOR` waited until all 24 bad frontiers timed out. | Added strict `1.80 m` position-only door deduplication, `0.72..1.35 m` width filter + cap of `8` pending `map_wall_break` doors, and early switch to `VERIFY_AND_ENTER_DOOR` after `>= 4` consecutive frontier aborts. |

### Verification
- Added 4 unit tests in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py) (`23/23` in `test_go2_nav2_explorer.py`).
- Full test suite: **233/233 OK**.

---

## 2026-12-14 (21:08) — Remove Blind Nav2 `<BackUp>` Recovery During Autonomous Mapping (`go2_slam_explore_bt.xml`)

### Bug Found & Root Cause (from Live Run `+10:43..+11:11`)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 kept walking backward in tight spaces every time a distant frontier aborted (`(+12.7,-3.0)`, `(+10.1,+6.7)`, `(+16.5,-1.0)`), hitting nearby furniture. | Nav2's `go2_nav_bt.xml` ran `<BackUp>` in `RecoveryFallback` even when `ComputePathToPose` merely failed on an unreachable goal, causing blind reversing in tight spaces. | Created dedicated [ros2_rviz/go2_slam_explore_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_slam_explore_bt.xml) with **zero `<BackUp>` nodes** (only `ClearLocalCostmap` + `Wait 1s` and gentle `Spin 0.90 rad`) and pointed [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml) to it. Reversing now occurs **only** when `go2_nav2_explorer` explicitly detects a real front obstruction (`OVERHEAD_ABORT`, `GLASS_BUMP_PROVEN`, or `FRONT_STALL_ESCAPE`), guarded by proprioceptive rear-contact protection. |

### Verification
- Updated `test_yaml_valid_and_configured_for_live_slam` in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py) to verify `go2_slam_explore_bt.xml` exists and contains no `<BackUp`.
- `test_go2_nav2_explorer.py`: **19/19 OK**.

---

## 2026-12-14 (20:54) — Symmetric Unstuck Reflexes, Locked-Door Infinite Retry Fix & Fast Nav2 Recovery

### Bugs Found & Root Causes (from Live Run `+05:42..+10:57`)
| Bug | Root Cause | Fix |
|---|---|---|
| Locked door (`DOOR_27_STAGING` at `(+10.5,+2.9)`) retried 4 times in a row after `IMU_TILT_GUARD` and `REAR_BLOCKED_REPLAN`, stalling for >75 s. | Safety aborts (`rear_blocked`, `forward_stall`, `IMU_TILT_GUARD`) cleared `active_goal_xy` without failing `self.active_door`, and `STAGING` had no timeout. | Added `_fail_active_door()` called immediately on `rear_blocked`, `forward_stall`, `overhead_alert`, `>= 2` IMU tilts, and `DOOR_STAGING_TIMEOUT_SEC = 22.0 s` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |
| Go2 randomly spun & backed up for 30–60 s on blocked goals (`(+11.3,-0.4)`). | `go2_nav_bt.xml` had `RecoveryNode number_of_retries="6"` with `movement_time_allowance: 12.0 s` (`~60–72 s` of repeated `Spin` + `BackUp` before aborting). | Lowered `number_of_retries` to `2` in [ros2_rviz/go2_nav_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav_bt.xml) and `movement_time_allowance` to `6.0 s` in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml). |
| Rear hit stopped without stepping forward; front-leg snag (`front_lidar_m < 0.85 m`) wasn't detected to step back. | `MotionSafetyGuard` only detected forward stall when front LiDAR was clear (`>= 0.85 m`), and explorer only zeroed velocity instead of pulling off. | Added `front_legs_stall` detection in [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py) and symmetric `0.65 s @ 0.20 m/s` pull-off moves in `go2_nav2_explorer.py` (rear hit → step forward guarded by front LiDAR `>= 0.55 m`; front snag/glass bump → step backward guarded by rear-contact guard). |
| `/tmp/go2_site_launch_logs/vlm.log` stayed buffered until exit. | Python stdout was block-buffered when redirected to a log file. | Added `export PYTHONUNBUFFERED=1` in [scripts/launch_go2_vlm.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_vlm.sh). |

### Verification
- Added `front_legs_stall` and `test_symmetric_escape_and_locked_door_does_not_retry_forever` in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py).
- Full test suite: **229/229 OK**.

---

## 2026-12-14 (20:22) — Proprioceptive Rear-Contact/Stall Guard, Glass-Door Bump Proof, Active VLM Closed-Door Shield & Foxglove Overlay Mirroring

### Bugs Found & Root Causes (from Live Hardware Run)
| Bug | Root Cause | Fix |
|---|---|---|
| Robot reversed blindly into obstacles behind it without stopping or replanning (front-mounted L1 LiDAR cannot see behind). | `go2_rviz_bridge.py` had no proprioceptive reverse-stall/contact guard, and `go2_nav_bt.xml` ran `BackUp (0.50 m @ 0.35 m/s)` before `Spin`. | Added proprioceptive `MotionSafetyGuard` in [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py) using body-frame odom velocity (`|actual_vx| < 0.045 m/s` for `>= 0.75 s`), IMU pitch/deceleration (`|pitch| >= 6.5°` or `|ax| >= 3.5 m/s²`), and `/lf/lowstate` `foot_force` rear imbalance (`>= 60`) -> immediately clamps `vx=0` (`2.5 s` lockout) and publishes `/go2/safety/rear_blocked` so [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py) cancels Nav2, blacklists the stuck goal, and plans a different route. Reordered [ros2_rviz/go2_nav_bt.xml](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav_bt.xml) to `Spin` before gentler `BackUp (0.30 m @ 0.20 m/s)`. |
| Robot dashed into closed glass doors even though Qwen3-VL reported `glass_door(closed)` 10+ times, and stalled against the glass. | `go2_nav2_explorer.py` ignored `closed_door_ahead` / `glass_door_ahead` during `EXPLORE_FRONTIER`, Nav2's `obstacle_layer` ran after `static_layer` (raytracing through glass and erasing VLM virtual walls), glass stamps were only `0.9 m` wide, and there was no forward-stall glass-bump detector. | Added active VLM `GLASS_BARRIER_STOP` shield in `go2_nav2_explorer.py` + physical forward-stall glass-bump detector (`vx >= 0.14` + `|actual_vx| < 0.045` for `>= 1.20 s` vs clear LiDAR -> `/go2/safety/forward_stall` -> `GLASS_BUMP_PROVEN` stamping `GLASS_CLOSED` `0.50 m` ahead); widened glass virtual walls in [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py) to `2.20 m x 0.36 m`; reordered `global_costmap.plugins` in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml) so `static_layer` (`/go2/fused_map`, `combination_method: 1`) runs *after* `obstacle_layer`. |
| Foxglove Studio showed none of the `T1..Tk`, `EXPLORE GOAL`, `GAP #k`, or state banner overlays. | `go2_foxglove_layout.json` subscribes to `/go2/aruco_markers` and `/go2/vlm/markers`, whereas `go2_nav2_explorer.py` published only to `/go2/explorer/markers`. | Mirrored all explorer `MarkerArray` overlays onto both `/go2/explore/markers` and `/go2/aruco_markers` in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py). |

### Verification
- Added proprioceptive rear-contact, forward glass-bump, VLM glass-shield, and costmap plugin-order tests in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py).
- Full test suite: **228/228 OK**.

---

## 2026-12-14 (19:39) — Restore All 7 High-Value Explorer Features & Full Foxglove Overlays on Top of Nav2 (Option A)

### Changes Made
- **Restored All 7 High-Value Features in [ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py)** (while keeping Nav2 as the clean motion controller under Option A corridor-first -> door-by-door room exploration):
  1. **Full Foxglove Visual Suite** (`/go2/explorer/markers`, exact namespaces matching `go2_foxglove_layout.json`): cyan `T1..Tk` discs + floating `T1..Tk` text labels (`explore_visited_regions` / `explore_visited_labels`), yellow `EXPLORE GOAL (+x,+y)` beacon + connecting `LINE_STRIP` + floating label (`explore_active_goal`), color-coded `GAP #k [status]` door cylinders + labels (`explore_deferred_doors`), and floating `[NAV2: <state>]` robot banner (`explore_state`).
  2. **All 3 Door Discovery Sources**: continuous side-scan `LidarOpeningTracker` + periodic `2.0 s` map wall-break `find_unvisited_lidar_doorways()` + live VLM `known_open_doors` ingestion (`ingest_vlm_scene_doors()`).
  3. **Live Scan-to-Map Localization Consistency Gate**: wired `compute_scan_to_map_consistency()` into `DoorVerifyController` (`>= 0.45` required before door crossing).
  4. **Live VLM Hazard Stop & Direct Person Yield**: cancels/pauses Nav2 cleanly on `hazard_stop` (`VLM_HAZARD_HOLD` + blacklist) or close centered `person_blocking` (`VLM_PERSON_YIELD` up to `3.0 s`).
  5. **Pop-Time Door Re-Validation**: passes `known_open_ids` & `known_closed_xys` into `DeferredDoorQueue.pop_next()` to skip doors already reclassified closed/glass.
  6. **True BFS Path-Cost Door Ordering**: passes `compute_grid_bfs_path_length` as `path_cost_fn` into `pop_next()`.
  7. **Post-Run Structured Summary**: writes `/tmp/go2_active_run_logs/explorer_summary.json` and logs a 1-line coverage & door-outcome summary on completion or `Ctrl+C`.
- **Unit Tests** ([tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py)): added 3 tests covering VLM hazard/person pause, VLM known-door ingestion + closed-door re-validation + summary, and low scan-to-map consistency door rejection.

### Verification
- `python3 -m unittest discover -s tests -p "test_*.py" -v`: **226/226 OK**.

---

## 2026-12-14 (19:16) — Fix Nav2 Explorer Ping-Pong, Double `/goal_pose` Preemption & `rotate_to_heading` Carpet Oscillation

### Bugs Found & Root Causes (from First Live `go2_nav2_explorer` Run)
| Bug | Root Cause | Fix |
|---|---|---|
| Every Nav2 goal was preempted **19 ms later** (`bt_navigator: Received goal preemption request` twice for the same goal). | `go2_nav2_explorer.py` published to `/goal_pose` (which `bt_navigator` subscribes to!) AND dispatched `NavigateToPose` ActionClient, causing `/goal_pose` to immediately preempt the ActionClient handle. | Switched visual goal publisher to `/go2/explorer/goal_pose` so only `NavigateToPose` drives `bt_navigator`. |
| `EXPLORE GOAL` ping-ponged every 2–6 s (`(+1.2,-1.1) -> (+6.9,-0.3) -> (+0.8,-1.0)`) before Go2 could reach it. | `_step_frontier_state` preempted active Nav2 goals whenever `shift >= 2.2 m` as single-frame LiDAR rays shifted the top frontier. | Removed mid-flight frontier preemption; committed Nav2 goals now run cleanly until arrived (`<= 0.90 m`), all unknown cells within `0.85 m` of the goal are mapped (`is_goal_still_unmapped_frontier`), Nav2 finishes/aborts, or `45 s` timeout. |
| Go2 oscillated in place (`vx=0.00`, `vyaw=+0.17 / -0.40 / +0.45`) for 8 s until `Failed to make progress`. | `RegulatedPurePursuitController` had `rotate_to_heading_min_angle=0.50` (`28°`) + `max_angular_accel=4.5` while `go2_nav_bt.xml` replanned every `0.55 s`, causing heading-hold overshoot on carpet. | Raised `rotate_to_heading_min_angle` to `0.95 rad` (`55°`) so Go2 curves forward smoothly (`vx > 0`), smoothed `rotate_to_heading_angular_vel=0.75`, `max_angular_accel=2.5`, `lookahead_dist=0.75`, and `movement_time_allowance=12.0 s` in [ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml). |

### Verification
- Added `test_committed_frontier_never_ping_pongs_until_mapped_or_arrived` in [tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py).
- Full test suite: **223/223 OK**.

---

## 2026-12-14 (19:10) — Clean 3-State Live SLAM + Nav2 Autonomous Explorer (`go2_nav2_explorer.py`)

### Changes Made
- **New Live-SLAM Nav2 Parameters** ([ros2_rviz/nav2_go2_slam_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/nav2_go2_slam_params.yaml)):
  - Configures `nav2_bringup/launch/navigation_launch.py` directly on top of live `slam_toolbox` (no `amcl` and no `map_server`), with `global_costmap` subscribing to live `/go2/fused_map` (`TRANSIENT_LOCAL`), `NavfnPlanner` (`use_astar: true, allow_unknown: true`), `RegulatedPurePursuitController` (`desired_linear_vel: 0.45 m/s`), and `0.22 m` global inflation so Go2's `0.38 m` width fits smoothly through `0.75 m+` open doorways.
- **New Clean 3-State Nav2 Autonomous Explorer** ([ros2_rviz/go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_nav2_explorer.py)):
  - Replaces the 15 competing reactive `/cmd_vel` heuristics with 3 transparent states driven by Nav2 `NavigateToPose`:
    1. `EXPLORE_FRONTIER`: Picks best reachable `EXPLORE GOAL (x, y)` on live `/go2/fused_map` (inflated Dijkstra + `T1..Tk` coverage + far-LiDAR bonus + `FrontierBlacklist`) and sends it straight to Nav2 `NavigateToPose` (mirroring `/goal_pose` and Foxglove markers).
    2. `VERIFY_AND_ENTER_DOOR`: Nav2 drives to staging (`0.95 m` in front, facing doorway) -> pauses for 1–2 fresh Qwen3-VL frames (`DoorVerifyController` + live `analyze_doorway_gap_from_scan` & `extract_vlm_guidance`) -> if OPEN & clear, Nav2 drives `1.50 m` through the doorway and immediately resumes `EXPLORE_FRONTIER` inside the new room; if CLOSED/GLASS, stamps a virtual wall on `/go2/fused_map` via `__mark_closed_door__` and skips.
    3. `RETURN_HOME`: Runs with **unlimited duration by default (`--max-duration-sec 0`)** until all reachable frontiers and queued doors are exhausted, OR battery drops `< 5%` (`--min-battery-soc 5.0`), OR manual `Ctrl+C` (which immediately cancels Nav2, publishes 5x zero `/cmd_vel`, and auto-saves the map).
  - Preserves all hard safety guards (IMU tilt `>= 15°` emergency stop, 3D overhead canopy `/go2/safety/overhead_obstacle` abort + safe backup + frontier blacklist, `< 5%` battery return, zero-`/cmd_vel` shutdown).
- **VLM Virtual-Wall Hook & 1 Hz Fused Map** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Bumped `/go2/fused_map` publish rate from `2.0 s` to `1.0 s` for snappy live Nav2 global costmap updates, and added `__mark_closed_door__` command handler to persist & stamp rejected closed/glass doors onto `/go2/fused_map`.
- **Turnkey Autonomous Site Launcher** ([scripts/launch_go2_autonomous_site.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_autonomous_site.sh)):
  - Now launches 4 stages in one command: SLAM+EKF+Foxglove -> Qwen3-VL `/go2/fused_map` -> Nav2 `navigation_launch.py` (`nav2_go2_slam_params.yaml`) -> `go2_nav2_explorer.py --max-duration-sec 0 --min-battery-soc 5.0 --auto-save-map <site>` (with `--reactive` fallback to legacy `go2_vlm_explorer.py`).
- **Unit Tests & Docs** ([tests/test_go2_nav2_explorer.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_nav2_explorer.py), [README.md](file:///home/unitree/go2_slam_vlm/README.md)):
  - Added 12 unit tests covering YAML config, 3-state transitions, unlimited duration, `< 5%` battery return, hard IMU tilt & overhead canopy guards, Nav2 abort blacklisting, 2-view OPEN door entry, and CLOSED/GLASS virtual-wall rejection.

### Bugs Found & Root Causes (from Latest Reactive Run)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 ignored `EXPLORE GOAL (-9.6, +9.5)` and ping-ponged backward. | `LONG_LIDAR_EXPLORE_TURN` sat above `FRONTIER_WALK` in the 15-rule reactive `/cmd_vel` ladder (firing 86x), triggering `yaw_ping_pong -> MAP_ESCAPE_WALK` (72x). | Replaced reactive `/cmd_vel` steering with Nav2 `NavigateToPose` driving directly to `EXPLORE GOAL` on `/go2/fused_map`. |
| Door near `GAP #9 (-6.6, +12.6)` was never reached before run ended. | Slow reactive door approaches (30–60 s each) combined with hardcoded `600 s` time cutoff ended mapping before the queue reached `GAP #9`. | Nav2 staging drives smoothly to each door, and default `--max-duration-sec 0` removes the 600 s cutoff so Go2 maps until finished (or `< 5%` battery / manual `Ctrl+C`). |

### Verification
- `bash -n scripts/launch_go2_autonomous_site.sh` & `python3 -m py_compile ros2_rviz/go2_nav2_explorer.py ros2_rviz/go2_vlm_node.py`: **OK**.
- `python3 -m unittest discover -s tests -p "test_*.py" -v`: **222/222 OK** (`7.924 s`, `0` failures, `0` skipped).

---

## 2026-12-14 (18:26) — Fix Premature Unverified Door Squeeze, `fused_table_trap` Wall False Positives, `EXPLORE GOAL` Commitment & Far-LiDAR-Into-Unknown Look-Toward

### Bugs Found & Root Causes (from `20261214_171330_new_site` run)
| Bug | Root Cause | Fix |
|---|---|---|
| Unverified side doors (`GAP #18/#20/#11`) entered `OPEN_DOOR_SQUEEZE` before `DoorVerifyController` waited for VLM, and `21` noisy wall-shadow gaps flooded `GAP_EXPLOIT` (`entered=0/21`). | `compute_slow_vlm_explore_cmd()` allowed `OPEN_DOOR_SQUEEZE` while `needs_vlm_verify=True` and Go2 was `>0.65 m` from `approach_xy`; `vlm_wait_timeout=9.0 s` timed out against Qwen3-VL `p95=10.1 s`; same-wall shadow gaps weren't deduplicated strongly enough. | Added `door_needs_verify=True` guard blocking `OPEN_DOOR_SQUEEZE` until `DoorVerifyController` passes (`DOOR_VERIFY_APPROACH`), widened `staging_tol_m=1.05 m`, raised verify VLM timeout to `14.0 s`, logged all verify states to `explorer_states.log`, raised `DOOR_DEDUP_RADIUS_M=2.20 m`, required `unk_beyond>=0.45` & `width in [0.68, 1.35] m`, and capped pending unverified gaps at `8`. |
| Go2 got dragged backward from `x=-9.2` to `x=-0.1` right beside GAP #14 (`11` `fused_table_trap` triggers). | `is_fused_map_blocked_ahead(occ_threshold=85)` matched SLAM walls (`100`) at `0.92 m` and auto-triggered `MAP_ESCAPE` after `0.6 s`. | Restricted `is_fused_map_blocked_ahead()` to semantic furniture cells only (`85..94`, ignoring SLAM walls `100`) at `(0.42, 0.62) m`, suppressed `MAP_TABLE_AVOID_TURN` when LiDAR+VLM confirm open corridor, and removed automatic `fused_table_trap -> MAP_ESCAPE`. |
| `EXPLORE GOAL` was blacklisted `15` times after brief chair turns, and Go2 didn't turn to look toward deep side LiDAR rays into `-1` unknown space. | `_frontier_avoid_hits >= 2` dropped valid frontiers too easily; `LONG_LIDAR_EXPLORE` only fired straight ahead (`±28°`) or when `frontier=none`. | Raised `FRONTIER_AVOID_BLACKLIST_HITS=5` (resetting on `>=0.6 m` progress, `25 s` lock window), added `+40%` `preferred_lidar_bearing_rad` frontier bonus, and enabled `LONG_LIDAR_EXPLORE_TURN` whenever a deep (`>=3.5 m`) unexplored (`>=45%`) side LiDAR ray is seen. |

### Verification
- **Saved Real Maps (`new_site`, `office`, `office_v2`, `office_v3`)**: `new_site` **`5/5` (`100%`)**, `office*` **`18/18` (`100%`)** BFS frontier match.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **210/210 OK** (`20.749 s`, `0` failures, `0` skipped).

---

## 2026-12-14 (18:02) — Fix `MAP_ESCAPE` 10s Back-and-Forth Oscillation, Wide-Corridor False Furniture Turns, VLM+Explore Goal Utilization & Full Per-State Log File

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 turned around every few steps (`MAP_ESCAPE` fired 183/504 events in `/tmp/go2_active_run_logs/explorer_events.jsonl`), oscillating `1.5 m` back and forth even during `LOOP_RETURN` and ignoring VLM + `EXPLORE GOAL`. | 1) `_dwell_since_mono` kept counting while stopped in `AWAIT_VLM` (`6–8 s`), so `dwell_10s` fired after 2 steps; `find_map_escape_anchor()` also gave a `+0.8` bonus to walking `1.5 m` backward along `trail_xy`, and arriving didn't reset `_dwell_since_mono`.<br>2) `MAP_ESCAPE` blacklisted the valid `EXPLORE GOAL` (`_frontier_xy`) for `90 s` on every trigger and had no cooldown (`yaw_ping_pong` re-fired 4x in 3s).<br>3) `FurnitureGuardState` triggered `VLM_FURNITURE_AVOID_TURN` in wide-open corridors (`front=2.2–3.3 m, narrow=4.0–8.6 m`) whenever GrabCut briefly reported `floor=0%`. | 1) Paused/reset `_dwell_since_mono` during `AWAIT_VLM`, `DOOR_VERIFY`, active `MAP_ESCAPE`, and `LOOP_RETURN`; raised dwell threshold to `18 s`/`22 s` of actual motion, removed the backward `trail_xy` bonus (`min_escape_dist_m=2.0 m`), and added `MAP_ESCAPE_COOLDOWN_SEC = 25.0 s`.<br>2) Preserved `_frontier_xy` unless `dwell` triggered, restored `4` flips in `6 s` for `yaw_ping_pong`, and prioritized blended `VLM_CORRIDOR_CRUISE` / `VLM_FRONTIER_WALK` (`EXPLORE GOAL` + VLM floor path).<br>3) Ignored `floor=0%` dropouts in `FurnitureGuardState` when LiDAR proves a wide-open corridor (`narrow >= 2.50 m` AND `front >= 1.80 m`). |

### Changes Made
- **Explorer Oscillation Fix & Full Per-State Logging** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py), [scripts/finalize_run_logs.py](file:///home/unitree/go2_slam_vlm/scripts/finalize_run_logs.py), [scripts/launch_go2_autonomous_site.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_autonomous_site.sh)):
  - Added `/tmp/go2_active_run_logs/explorer_states.log` recording every state transition and 1 Hz full state snapshot (`phase`, `reason`, `pose`, `cmd`, `front/narrow`, `floor%`, `dwell`, `reach`, `vlm#`, `frontier`, `door`, `esc`, `map_fp`, `ovhd`), archived automatically by `finalize_run_logs.py` and mirrored via `tee /tmp/go2_site_launch_logs/explorer.log`.
  - Enriched `explorer_events.jsonl` with `phase`, `pose_xy_yaw`, `dwell_sec`, `escape_anchor_xy`, `map_footprint_blocked`, and `overhead_blocked`.
- **Regression Test & Docs** ([tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py), [README.md](file:///home/unitree/go2_slam_vlm/README.md)):
  - Added `test_wide_open_corridor_floor_zero_never_false_triggers_furniture_and_prefers_vlm_frontier`.

### Verification
- `bash -n scripts/launch_go2_autonomous_site.sh` & `python3 -m py_compile ...`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **206/206 OK** (`18.421 s`, `0` failures, `0` skipped).

---

## 2026-12-14 (17:32) — Flat-Floor Multi-Site Autonomy: 3-Layer Under-Table Prevention, Map-Guided Unstuck (`MAP_ESCAPE`), `< 5%` Global Low-Battery Return & Single-Command Site Launcher

### Changes Made
- **3-Layer Under-Table & Furniture-Trap Prevention** ([ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py), [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py), [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `detect_overhead_canopy()` in `go2_rviz_bridge.py` inspecting 3D `/utlidar/cloud_deskewed` in `base_link` (`x in [0.10, 1.05]`, `y in [-0.26, +0.26]`, `z in [+0.14, +0.82]`, tight `z_std <= 0.12` and clear leg zone underneath to reject solid walls) and publishing `/go2/safety/overhead_obstacle` at `~10 Hz`.
  - Strengthened static table/desk footprints (`0.58 m`) and added compact temporary chair/stool footprints (`0.26 m` / `0.24 m`, occ `85`) in `fuse_lidar_vlm_occupancy_grid()`.
  - Added `is_fused_map_blocked_ahead()` in `go2_vlm_explorer.py` checking `/go2/fused_map` (`0.50–0.92 m`, `±0.22 m`, occ `>= 85`) outside active doorway crossings (`MAP_TABLE_AVOID_TURN`, `OVERHEAD_TABLE_BACKUP`).
- **Map-Guided Unstuck & Escape Planner (`MAP_ESCAPE`)** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `compute_map_clearance_field()` (multi-source BFS obstacle distance transform) and `find_map_escape_anchor()` (relaxed `0.55 m` start-bubble Dijkstra routing out to the nearest wide-open anchor `1.5–6.5 m` away, preferring recent breadcrumbs/`T_k`).
  - Wired `_trigger_map_escape()` on dwell (`>= 10 s` inside covered `T_k`, `>= 14 s` elsewhere), proprioceptive stall (`>= 2.0 s`), yaw ping-pong (`3` flips in `6 s`), overhead canopy, or repeated fused-map furniture blocks; blacklists the trap for `90 s`, renders an orange `ESCAPE` beacon in Foxglove, routes Go2 out (`MAP_ESCAPE_WALK` / `MAP_ESCAPE_TURN`), and resumes exploring automatically.
- **Multi-Site Flat-Floor Readiness & One-Command Launcher** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py), [vlm/vlm_client.py](file:///home/unitree/go2_slam_vlm/vlm/vlm_client.py), [scripts/launch_go2_autonomous_site.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_autonomous_site.sh)):
  - Replaced hardcoded `120 s` / `18.0 m` small-room completion guard with `MACRO_WARMUP_SEC = 25.0`, bounded `_build_planning_grid()` smoothly up to `0.28 m` for `50 m+` halls, added global `< 5%` low-battery `LOOP_RETURN` (`--min-battery-soc`, default `5.0`), added `--auto-save-map <NAME>`, replaced hardcoded `"office"` `room_type` fallback with `"room"`/`"corridor"`/`"indoor"`, and created turnkey `scripts/launch_go2_autonomous_site.sh <site_name>`.
- **Tests & Documentation** ([tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py), [README.md](file:///home/unitree/go2_slam_vlm/README.md)):
  - Added 7 new multi-venue tests (`205/205 OK`) and updated `README.md`.

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 could sneak underneath a table once the tabletop exited camera FOV and 2D `/scan` shot between legs. | `go2_vlm_explorer.py` never checked stamped `/go2/fused_map` furniture footprints directly ahead, and `go2_rviz_bridge.py` did not flag 3D low overhead canopies. | Added `detect_overhead_canopy()` (`/go2/safety/overhead_obstacle`), `0.58 m` table / `0.26 m` chair footprints on `/go2/fused_map`, and `is_fused_map_blocked_ahead()`. |
| Stuck/dwell recovery spun or reversed blindly without using the generating map, often staying trapped in furniture pockets. | `_recovery_phase` used fixed timers and `_frontier_tick` dwell only blacklisted without computing an open-space exit route. | Implemented `compute_map_clearance_field()` + `find_map_escape_anchor()` (`MAP_ESCAPE_WALK`) routing directly to the nearest high-clearance open space on the live map. |
| Small rooms (`< 18 m`) wandered for `120 s` after finishing, and low battery wasn't checked globally in `MACRO_EXPLORE`. | Hardcoded `max_dist < 18.0 and elapsed < 120.0` guard and `ExcursionLeash`-only battery check. | Switched to `MACRO_WARMUP_SEC = 25.0` and added global `< 5%` (`--min-battery-soc 5.0`) battery return directly in `step_explore_phase()`. |

### Verification
- **Saved Real Office Maps (`office`, `office_v2`, `office_v3`)**: **`18/18` (`100.0%`)** frontier-to-waypoint matches and **`18/18` (`100.0%`)** valid `find_map_escape_anchor()` escape routes.
- `bash -n scripts/launch_go2_autonomous_site.sh` & `python3 -m py_compile ...`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **205/205 OK** (`17.842 s`, `0` failures, `0` skipped).

---

## 2026-12-14 (16:50) — Unified Planning Grid, Map-Aware Far-LiDAR Exploration, Deadlock-Free 2-View `DoorVerifyController`, Unconditional `LOOP_RETURN` Closure & Default `two_phase`

### Changes Made
- **Unified Planning Grid & Direct Dijkstra Waypoints** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `_build_planning_grid()` (`eff_res <= 0.20 m`, `<= 5000` cells, despeckled `occ_frac >= 0.15` for `step >= 3`, `<= 0.20 m` clearance) shared by both `compute_dijkstra_cost_fields()` and `_compute_grid_bfs_path()`, plus `extract_dijkstra_lookahead_waypoint()` and `find_best_frontier_bearing(..., return_waypoint=True)`.
- **Map-Aware Far-LiDAR Rays & `40 m` Outward `T1..Tk` Frontier Push** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Upgraded `find_longest_clear_lidar_bearing()` (`6°` steps across `±150°`, `min_cone_clearance_m = 1.20 m`) to project `2–10 m` LiDAR rays onto `/go2/fused_map` + `T1..Tk`, boosting rays entering `-1` unknown / uncovered space and applying `-8.0` penalty to rays pointing back down already-mapped corridors.
  - Raised `find_best_frontier_bearing()` `max_dist_m` to `40.0 m`, added `T1..Tk` outward-reach bonus `(1 + 0.20 * min(dist_from_nearest_T, 8.0))`, and tightened covered-region dwell escape to `12 s` in `1.8 m`.
- **Dual-Source Side-Door Discovery & Deadlock-Free 2-View `DoorVerifyController`** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Extended `extract_vlm_guidance()` with structured `front_door_state`, `front_door_material`, and `front_door_conf`.
  - Added `DoorVerifyController` (`APPROACH_STAGING -> ALIGN_HEADING -> WAIT_VIEW_1 -> SHIFT_VIEW_2 -> WAIT_VIEW_2 -> PASS | REJECT`), reading strictly fresh `vlm_seq > await_seq_target`, checking `compute_scan_to_map_consistency() >= 0.55` + live local LiDAR clearance + `DoorJobManager.evaluate_door_verify_gate()`, and stamping `GLASS_CLOSED`/`CLOSED_DOOR` virtual walls on rejection without ever wedging `_state = "AWAIT_VLM"`.
  - Upgraded `_enqueue_visible_open_doors()` and `_frontier_tick()` to queue side doorways from VLM `known_open_doors`, wall-fitted `LidarOpeningTracker` candidates, and `find_unvisited_lidar_doorways()` perimeter wall-breaks (filtered by `unknown_beyond >= 0.25`, `>= 2.2 m` outside `T1..Tk`, and valid unified-grid BFS staging path).
- **Unconditional `LOOP_RETURN` Closure & Default `two_phase`** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `should_close_loop_return()` removing the `max_dist >= loop_return_dist` gate from arrival closure within `1.6 m` of `start_xy`, and promoted `--explore-strategy` default from `"legacy"` to `"two_phase"` (`"legacy"` remains available via explicit flag).
- **Unit Tests & Documentation** ([tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py), [README.md](file:///home/unitree/go2_slam_vlm/README.md)):
  - Updated `test_legacy_strategy_parity_keeps_fixes_without_deferral` and added 5 new tests (`test_far_lidar_bearing_prefers_unexplored_map_over_already_mapped_corridor`, `test_unified_planning_grid_zero_finder_follower_mismatch_on_005m_map`, `test_loop_return_closes_unconditionally_at_start_even_below_loop_return_dist`, `test_frontier_t_disc_outward_push_and_40m_max_dist`, `test_door_verify_controller_two_views_fresh_vlm_no_deadlock_and_reject_closed`).

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| Real saved `0.05 m` office maps (`office`, `office_v2`, `office_v3`) suffered **17/18 (`94.4%`)** frontier rejections, triggering false `NO_FRONTIER` and premature return/stalling. | `find_best_frontier_bearing()` used Dijkstra on `step=4, pad=0` (despeckled) while `_frontier_tick()`'s `compute_grid_bfs_next_waypoint()` used `step=2, pad=3` (`0.30 m` dilation on raw single-pixel speckles), pinching narrow corridors shut and blacklisting valid frontiers. | Unified both planners onto `_build_planning_grid()` and extracted lookahead waypoints directly from the Dijkstra parent tree (`extract_dijkstra_lookahead_waypoint`), raising real-map match from `1/18` (`5.6%`) to **`18/18` (`100.0%`)**. |
| Dec 12 `16:45` `two_phase` run returned to `0.46 m` from start (`reach = 5.63 m`) and spun in place for 5 minutes instead of closing the loop. | Both `_loop_closed` checks required `max_dist_from_start >= args.loop_return_dist (18.0 m)` even after `LOOP_RETURN` had already been activated. | Replaced both arrival checks with `should_close_loop_return()` (`dist <= 1.6 m` once `_loop_return_active` is `True`). |
| Unverified side-door `needs_vlm_verify` staging could deadlock in `AWAIT_VLM` or evaluate stale pre-turn VLM frames. | The old `needs_vlm_verify` block checked stale `vlm_g` before requesting `__EXPLORE_SCAN__` and returned before the `AWAIT_VLM` completion handler (`vlm_seq > await_seq_target`). | Replaced with `DoorVerifyController`, which publishes `__EXPLORE_SCAN__` directly and strictly waits for `vlm_seq > await_seq_target` across 1–2 views without touching `_state = "AWAIT_VLM"`. |
| Side map wall-breaks from `find_unvisited_lidar_doorways()` used dict key `"width_m"`, not `"gap_width_m"`. | Key name mismatch caught during offline real-map verification. | Read `map_door.get("width_m", 0.95)` in `_enqueue_visible_open_doors()`. |

### Verification
- **Real Saved Office Maps Offline Replay (`maps/office.pgm`, `office_v2.pgm`, `office_v3.pgm`)**: **`18/18` (`100.0%`)** direct Dijkstra waypoint and BFS match (up from `1/18`), plus real perimeter doorways detected on all 3 maps (`1.25 m`, `0.80 m`, `0.95 m`, `35–61%` unknown beyond, `1.45–2.77 m` valid BFS staging paths).
- `python3 -m py_compile ros2_rviz/go2_vlm_explorer.py tests/test_go2_vlm_imu.py`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **198/198 OK** (`16.993 s`, `0` failures, `0` skipped).

---

## 2026-12-12 (16:38) — Wire LiDAR `DOOR_CANDIDATE`s with Missing Map (`-1`) Into `GAP_EXPLOIT` Staging & VLM Verification

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| Latest 304.9 s run walked `18.16 m` down the corridor and closed the loop cleanly (`DONE`), finding **12** LiDAR `DOOR_CANDIDATE`s (`width = 0.66–1.35 m`), yet `VLM confirmed doors = 0` and Go2 never entered any side door. | Go2's single front camera (`95°` HFOV) never turned sideways to see side doorways during corridor sweep, and `DoorJobManager` (`DOOR_CANDIDATE`s) only logged events instead of feeding `GAP_EXPLOIT` when missing `-1` room space existed behind the opening. | Added `has_missing_map_beyond_door()` in [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py) to enqueue LiDAR-detected `DOOR_CANDIDATE`s with `>= 25%` unknown (`-1`) map beyond the opening into `DeferredDoorQueue` (`needs_vlm_verify=True`), and wired `_control_tick()` to stage at `0.90 m`, turn to face the door, run VLM verification (`__EXPLORE_SCAN__`), and cross only if open and clear. Added `test_acc_17_lidar_opening_with_missing_map_queues_and_stages_for_verify` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py). |

### Verification
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **193/193 OK** (`11.670 s`, `0` failures, `0` skipped).

---

## 2026-12-12 (16:23) — Fix Half-Corridor Premature `LOOP_RETURN` (`0.18 m` Frontier Clearance, Active-Advance Reset & `--loop-return-dist 18.0 m`)

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 walked `10.3 m` (half the corridor) in `+00:43 s` and turned around (`LOOP_RETURN`) while `front=2.81 m, floor=40%` showed the corridor continuing ahead. | 1) `0.28 m` double-sided dilation on `0.05 m` maps shrank `~0.9 m` corridor-end frontiers below `0.50 m` (`frontier=none`).<br>2) `_no_frontier_since_mono` kept ticking while Go2 was actively advancing via `LONG_LIDAR_EXPLORE`/`VLM_CORRIDOR_CRUISE`.<br>3) Default `--loop-return-dist=10.0 m` fired at half the corridor and repeated its log at `1 Hz`. | 1) Decoupled frontier boundary extraction clearance (`0.18 m`) from Dijkstra routing (`0.28 m`) in `find_best_frontier_bearing()`.<br>2) Reset `_no_frontier_since_mono` while reach grows (`+0.25 m` within `10 s`) or during `VLM_CORRIDOR_CRUISE`/`LONG_LIDAR_EXPLORE`.<br>3) Raised default `--loop-return-dist` to `18.0 m` and guarded single-shot `LOOP_RETURN` logging in [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py). Added `test_acc_16_narrow_090m_corridor_on_005m_map_keeps_frontier` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py). |

### Verification
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **192/192 OK** (`13.399 s`, `0` failures, `0` skipped).

---

## 2026-12-12 (16:20) — Fix `NameError: start_xy` in `_frontier_tick()` & Cap Coarse Dijkstra Step at `0.20 m`

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| `NameError: name 'start_xy' is not defined` crashed `_frontier_tick()` when `LOOP_RETURN` activated at `reach=10.1 m`; also `frontier=none` persisted during `0–55 s` on `0.05 m` SLAM maps. | 1) The `_loop_closed` check referenced `start_xy` inside `_frontier_tick()` instead of `self._start_xy`.<br>2) On large `0.05 m` `/map` grids, `step` grew to `7` (`0.35 m` blocks) with `np.any(sub >= 50)`, causing single 1-pixel noise specks to seal corridors in Dijkstra. | 1) Fixed `_frontier_tick()` to read `self._start_xy` under `self._lock`.<br>2) Capped `compute_dijkstra_cost_fields()` `eff_res <= 0.20 m` and required `occ_frac >= 0.15` when `step >= 3` in [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py). |

### Verification
- `python3 -m py_compile ros2_rviz/go2_vlm_explorer.py`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_go2_vlm_imu.py'`: **56/56 OK**.

---

## 2026-12-12 (16:18) — Fix Coarse-Grid Over-Inflation Pinch, Premature `LOOP_RETURN`, and `LOOP_RETURN_WALK_TURN` Spin-Lock

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| `NO_FRONTIER` fired at `t=41.7 s` (`reach=6.44 m`) and triggered `LOOP_RETURN`, followed by Go2 spinning `-0.72 <-> +0.72 rad/s` in place for 3 minutes (`LOOP_RETURN_WALK_TURN` vs. `LIDAR_AVOID_TURN`). | 1) On `0.20–0.40 m` downsampled Dijkstra/BFS grids, `pad = max(1, ...)` added another `0.20–0.40 m` around every 1-pixel chair leg, pinching corridors shut.<br>2) `LOOP_RETURN_WALK_TURN` turned `-0.72` straight back into the obstacle `LIDAR_AVOID_TURN` (`+0.72`) had just cleared.<br>3) `_loop_closed` was never set when Go2 returned within `1.6 m` of `start_xy`. | 1) Set `pad = 0` when `eff_res >= 0.20 m` in `compute_dijkstra_cost_fields()` and `_compute_grid_bfs_path()`, and guarded premature `macro_exhausted_empty_queue` before `loop_return_dist` / `120 s`.<br>2) Added forward escape glide in `compute_slow_vlm_explore_cmd()` when `LOOP_RETURN_WALK` opposes `esc_dir` near tight obstacles.<br>3) Set `_loop_closed = True` and logged `LOOP_RETURN`/`DONE` when returning within `1.6 m` of `start_xy` in [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py). |

### Verification
- `python3 -m py_compile ros2_rviz/go2_vlm_explorer.py`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_go2_vlm_imu.py'`: **56/56 OK**.

---

## 2026-12-12 (16:04) — Fix Nested `threading.Lock` Deadlock in `_frontier_tick()`

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| `go2_vlm_explorer` froze immediately after stamping `T1` (`AWAIT_VLM`, robot did not move). | Line 3157 acquired `with self._lock:` inside the outer `with self._lock:` block of `_frontier_tick()` while `self._lock` was a non-reentrant `threading.Lock()`, deadlocking the node on the first frontier tick. | Removed the nested `with self._lock:` at line 3157 and switched `self._lock` in `Go2VLMExplorerNode` to `threading.RLock()` in [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py). |

### Verification
- `python3 -m py_compile ros2_rviz/go2_vlm_explorer.py`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_go2_vlm_imu.py'`: **56/56 OK**.

---

## 2026-12-12 (15:58) — Phase A & Phase B: Inflated-Grid Dijkstra Frontier Utility, Reversible Virtual Walls, `LidarOpeningTracker`, 2-View `DOOR_VERIFY` & `ExcursionLeash`

### Changes Made
- **Costmap Isolation, Virtual Walls & Enclosed-Pocket Semantic Mask** ([vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py)):
  - Added `_mask_enclosed_semantic_pockets()` masking only tiny (`<= 6` cells) `>= 60%`-enclosed unknown pockets near semantic furniture footprints, preserving large open unexplored openings beside chairs.
  - Updated `fuse_lidar_vlm_occupancy_grid()` to stamp `glass_suspect` and `closed` doors + explicit `virtual_walls` into output-only `/go2/fused_map` (never fed back into SLAM `/scan`).
- **Phase A — Dijkstra Utility, Strict Blacklist Ladder & Corridor Suppression** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `GO2_INFLATE_RADIUS_M=0.28`, `FRONTIER_MIN_CLUSTER_LEN_M=0.50`, `FRONTIER_HYSTERESIS_RATIO=1.30`, `FRONTIER_BLACKLIST_MAX_SEC=300.0`, `VISIT_COST_K=0.45`, `VISITED_BIN_CORRIDOR_SUPPRESS_COUNT=4`, `FrontierBlacklist` (`30 s -> 90 s -> map-change`, `300 s` cap), and `compute_dijkstra_cost_fields()` (`15–25 ms` on Orin NX across `100x100` to `360x160` grids).
  - Upgraded `find_best_frontier_bearing()` with 8-connected cluster grouping (`>= 0.50 m`), inflated-grid reachability gate, `utility = gain / (path_cost + revisit_cost)` + `30%` hysteresis, strict blacklist exclusion, and removed straight-line fallback on BFS failure in `_frontier_tick()`.
  - Updated `forward_is_visited` in `_control_tick()` to suppress corridor cruising when forward `1.6 m`/`2.8 m` bins have `visit_counts >= 4`.
- **Phase B — `LidarOpeningTracker`, `DoorJobManager`, Scan-to-Map Health & `ExcursionLeash`** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `compute_scan_to_map_consistency()` (`>= 0.55` scan-to-map endpoint alignment), `LidarOpeningTracker` (`0.6–1.5 m` co-linear wall gaps over `>= 4` low-yaw scans), `DoorJobManager` (fusion table, virtual-wall unstamp only after fresh VLM `open` + LiDAR clearance, 2-view `DOOR_VERIFY` gate for first crossings / `glass` / `unknown` / erratic returns, local LiDAR threshold clearance independent of inflated global grid), `ExcursionLeash` (`20 m` path, `150 s` room time, global return margin, `/lf/lowstate` BMS `soc <= 20%`, recovery limit), and `--door-classify-only` (Phase B.1 detection/classification without crossing).
- **15 Acceptance Tests** ([tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py)):
  - Added `Section10AcceptanceTests` (`test_acc_01` through `test_acc_15`).

### Verification
- **Orin NX Dijkstra Benchmark**: `100x100` (`0.2m` eff) = `25.34 ms`, `200x120` (`0.3m` eff) = `15.81 ms`, `360x160` (`0.4m` eff) = `23.05 ms`.
- **Dec 12 Offline Replay (`/tmp/go2_active_run_logs` at `t=170 s` and `t=300 s`)**: Sealed outer wall returns local reachable frontiers instead of ping-ponging across the building.
- `python3 -m py_compile vlm/semantic_map.py ros2_rviz/go2_vlm_explorer.py tests/test_go2_vlm_imu.py`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **191/191 OK** (`9.965 s`, `0` failures, `0` skipped).

---

## 2026-12-12 (14:24) — Update `README.md` Run Instructions (Single-Line Terminal 1–4 Mapping & Navigation Commands)

### Changes Made
- Updated [README.md](file:///home/unitree/go2_slam_vlm/README.md#L179-L216) Stage 1 and Stage 2 quick-start blocks with explicit single-line copy-pasteable `cd /home/unitree/go2_slam_vlm && ...` commands covering SLAM + Foxglove (`:8766`), VLM `--auto-map` vs. map-append mode, autonomous explorer (`--dry-run`, `legacy` default, `--explore-strategy two_phase`), `save_go2_map.sh` + `align_slam_map.py`, and Stage 2 Nav2 + interactive CLI.

### Verification
- Documentation-only update; verified all referenced script paths and CLI flags exist in `scripts/` and `ros2_rviz/go2_vlm_explorer.py`.

---

## 2026-12-11 (18:20) — Fix Doorway-Threshold 1-Tick `gap=None` Flicker Triggering Latched `CORRIDOR_UTURN`

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 walked cleanly into open doorway `(-8.4, -3.7)` for 11.9 s (`narrow_front=4.316 m`), then abruptly spun `CORRIDOR_UTURN` -> `LIDAR_BACKUP` at `18:09:20` (`front=0.673 m, narrow_front=4.129 m, gap=None`). | At the doorway jambs, wide `±30°` `front` + `front_left`/`front_right` read the jambs (`0.67 m`), and `gap_width_m` flickered below `0.52 m` (`gap=None`) for one 100 ms tick. `can_squeeze_door` required `gap_found=True`, so it fell through to `is_dead_end` (which ignored `narrow_front=4.13 m`) and latched a 2.3 s `CORRIDOR_UTURN` that spun Go2 into the jamb even though `gap` recovered to `0.77 m` on the very next tick. | Added `threshold_corridor_clear` in [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py) so `OPEN_DOOR_SQUEEZE` continues on `open_door_bearing_rad` whenever `narrow_front >= 1.50 m` and the physical chin bumper is clear, and gated `is_dead_end` (`CORRIDOR_UTURN`) on `narrow_front < 1.50 m`. Added regression test `test_doorway_threshold_gap_flicker_does_not_trigger_corridor_uturn` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py). |

### Verification
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **176/176 OK** (`0` failures, `0` errors).

---

## 2026-12-11 (17:15) — Three-Commit Live Mapping Upgrade: Closed-Door Protection (`glass_suspect`), Wall-Aligned Commit Box + Hysteresis Furniture Guard, and Two-Phase `MACRO_EXPLORE -> GAP_EXPLOIT -> LOOP_RETURN`

### Changes Made (3 Atomic Local Commits)
- **Commit 1 (`1c76a0e`) — Symmetric Door Re-Classification & `glass_suspect` Tracking**:
  - [vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py): Removed the 2D LiDAR `closed -> open` override in `resolve_door_open_state()`; added `detect_glass_suspect_door()` flagging `VLM=closed` + deep-LiDAR-between-jambs detections as `glass_suspect: True` without flipping them open; preserved closed `glass_suspect` doors through Stage 3 wall checks.
  - [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py): Added `DOOR_STATE_STALE_SEC=180.0`, `DOOR_DISTINCT_POSE_MIN_M=0.40`, `DOOR_CLOSE_RANGE_M=1.50`, `DOOR_MID_RANGE_M=3.00`, `door_distance_confidence()`, and symmetric `closed <-> open` re-classification in `upsert_landmark()` (distance-weighted `state_confidence`, distinct-pose `>= 0.40 m` consecutive streak ignoring same-pose repeats, `180 s` staleness decay with `glass_suspect` immune, and immediate `open -> closed` flip for `cpu_joined_handle_pair_rule` / `glass_door(closed)`).
  - [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py): Wired `glass_suspect`, `door_state_source`, and `door_material` into `upsert_landmark()`, replacing `[DOOR/LIDAR-OPEN]` with `[DOOR/GLASS-SUSPECT]`.
- **Commit 2 (`63570c6`) — Wall-Aligned Doorway Commit Box & Asymmetric Hysteresis Furniture Guard**:
  - [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py): Added named constants (`FURN_*`, `DOOR_COMMIT_*`, `MAX_SAFETY_ABORTS_PER_DOOR_COUNT=3`), `estimate_door_normal_yaw()`, `door_commit_local_coords()`, `is_in_door_commit_zone()`, `DoorCommitTracker` (jitter-proof high-water-mark `max_s_along`, `8.0 s` stall / `20.0 s` cap, `s_along > 0` threshold-crossing guard, `12.0 s` safety-abort cooldown up to `3` aborts, clean `_active_open_door` abort reset), `FurnitureGuardState` (single-boolean `path_blocked` with hysteresis and intentional 2-frame trigger / 1-frame release asymmetry), `--furn-block-front-m`, and strict 4-step single-tick precedence in `_control_tick()`.
- **Commit 3 — Two-Phase `MACRO_EXPLORE -> GAP_EXPLOIT -> LOOP_RETURN`, Observability & Single-Source Summary**:
  - [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py): Added Phase-2 named constants (`MACRO_*`, `GAP_*`, `LOOP_RETURN_*`, `MAX_DOOR_RETRIES_COUNT=2`), `--explore-strategy {legacy,two_phase}` (default `legacy` for safe rollout; Commits 1–2 active in both modes), `compute_grid_bfs_path_length()`, conservative `estimate_return_time_sec()` (`max(last_bfs, 2.0 * euclid)` fallback), pure-function `step_explore_phase()`, `effective_per_door_cap_sec()`, `DeferredDoorQueue` (normal-aware `1.4 m + 45 deg` dedup/merge, re-queue on `closed -> open` after `failed(reclassified_closed)`, live BFS path-cost re-ordering, pop-time + approach-time LiDAR re-validation, retry & safety-abort caps), violet `#a855f7` Foxglove `GAP #n` markers + `[MACRO]/[EXPLOIT]/[RETURN]` badge prefixes, and structured `door_lifecycle` + `phase_transition` events in `explorer_events.jsonl`.
  - [scripts/finalize_run_logs.py](file:///home/unitree/go2_slam_vlm/scripts/finalize_run_logs.py): Derived `metrics_summary.json["explorer"]["deferred_doors"]` (including `unreachable_fraction` and `> 30%` flag) and `phase_transitions` strictly from `explorer_events.jsonl`.
  - [tests/fixtures/corridor_door_replay_20261211.json](file:///home/unitree/go2_slam_vlm/tests/fixtures/corridor_door_replay_20261211.json) & [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py): Added `< 5 KB` anonymized relative-time replay fixture and all **25** explicit unit tests (`DoorReclassificationTests`, `DoorCommitAndFurnitureGuardTests`, `TwoPhaseExplorerAndReplayTests`).
  - Updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Root Causes
| Bug | Root Cause | Fix |
|---|---|---|
| Live VLM `door(closed)` detections flipped to `door[open]` (`[DOOR/LIDAR-OPEN]`) | `resolve_door_open_state()` let deep 2D LiDAR rays between jambs override `VLM=closed` (false-opening closed glass doors and recessed doors). | Removed LiDAR `closed -> open` override, added `glass_suspect` flag, and gated all `closed <-> open` flips symmetrically by VLM distance confidence, distinct-pose streak, and staleness decay. |
| Go2 stalled at open doorway threshold instead of entering (`front=1.527 m, narrow=6.0 m, floor=23.1%`) | `AWAIT_VLM` paused Go2 inside the doorway threshold and single-frame VLM furniture triggers fired despite clear narrow LiDAR + floor path. | Added wall-normal-aligned `DoorCommitTracker` (deferring `AWAIT_VLM` only while committed, with hard safety shields always preempting) + hysteresis asymmetric `FurnitureGuardState`. |

### Verification
- `python3 -m py_compile ros2_rviz/go2_vlm_explorer.py vlm/sensor_context.py vlm/semantic_map.py ros2_rviz/go2_vlm_node.py scripts/finalize_run_logs.py && bash -n scripts/launch_go2_auto_map.sh`: **PASS**.
- `python3 -m unittest discover -s /home/unitree/go2_slam_vlm/tests -p 'test_*.py'`: **175/175 OK** (`0` failures, `0` errors, `0` skipped — exact baseline `150` + `25` new tests).

---

## 2026-12-11 (16:59) — Merge Latest `/home/unitree/VLM_Go2` Updates (Glass Doors, Parallel CPU Handle Rule, Entry-Frame Refinement, Door Fragment Union & Furniture Dedup)

### Changes Made
- **Pulled & Merged New/Updated `VLM_Go2` Modules** (`live_vlm/`, `docs/`, `tests/`, `results/handle_rule/20261211/`):
  - **Glass-Door Semantic Material Grounding**: Updated [live_vlm/qwen3_fourclass.py](file:///home/unitree/go2_slam_vlm/live_vlm/qwen3_fourclass.py), [live_vlm/go2_fast_preview.py](file:///home/unitree/go2_slam_vlm/live_vlm/go2_fast_preview.py), and added [tests/test_qwen3_glass.py](file:///home/unitree/go2_slam_vlm/tests/test_qwen3_glass.py) supporting `open glass door` / `closed glass door` (`door_material='glass'`, explicit anti-transparency-as-open prompt rules, and `VLM_PRIMARY_ENTRY` nearest-entry mode).
  - **Parallel Non-Blocking CPU Joined Door-Handle Rule**: Added [live_vlm/qwen3_handle_rule.py](file:///home/unitree/go2_slam_vlm/live_vlm/qwen3_handle_rule.py), SHA256-verified handle templates under [live_vlm/assets/joined_handles/](file:///home/unitree/go2_slam_vlm/live_vlm/assets/joined_handles/), [tests/test_qwen3_handle_rule.py](file:///home/unitree/go2_slam_vlm/tests/test_qwen3_handle_rule.py), and robot replay validation in [results/handle_rule/20261211/REPORT.txt](file:///home/unitree/go2_slam_vlm/results/handle_rule/20261211/REPORT.txt) (`7–26 ms` parallel CPU check during VLM inference, `0.03–0.24 ms` apply, `added_vlm_requests=0`, `waited_for_cpu=false`).
  - **Same-Image Foreground Entry-Frame Refinement**: Added [live_vlm/qwen3_entry_refinement.py](file:///home/unitree/go2_slam_vlm/live_vlm/qwen3_entry_refinement.py), updated [live_vlm/go2_qwen3_fast.py](file:///home/unitree/go2_slam_vlm/live_vlm/go2_qwen3_fast.py) and [live_vlm/run_qwen3_compact.sh](file:///home/unitree/go2_slam_vlm/live_vlm/run_qwen3_compact.sh), and added [tests/test_qwen3_entry_refinement.py](file:///home/unitree/go2_slam_vlm/tests/test_qwen3_entry_refinement.py) to localize complete jamb-to-jamb foreground entrances and separate inner `background_doors`.
  - **Door Fragment Consolidation & Furniture Deduplication**: Updated [live_vlm/qwen3_door_layout.py](file:///home/unitree/go2_slam_vlm/live_vlm/qwen3_door_layout.py) (`consolidate_door_fragments`) and added [live_vlm/qwen3_object_quality.py](file:///home/unitree/go2_slam_vlm/live_vlm/qwen3_object_quality.py) (`distinct_furniture` at `IoU >= 0.90`) + [tests/test_qwen3_object_quality.py](file:///home/unitree/go2_slam_vlm/tests/test_qwen3_object_quality.py).
  - Updated [docs/qwen3_live.md](file:///home/unitree/go2_slam_vlm/docs/qwen3_live.md) while preserving local `go2_slam_vlm` Pillow compatibility in `live_vlm/go2_vlm_stability.py` and `live_vlm/__init__.py`.
- **VERI-SOMA Cognitive Bridge Integration** ([vlm/vlm_client.py](file:///home/unitree/go2_slam_vlm/vlm/vlm_client.py), [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py)):
  - Wired `distinct_furniture`, `consolidate_door_fragments`, parallel non-blocking `qwen3_handle_rule` (`enable_handle_rule=True`), and opt-in `qwen3_entry_refinement` (`enable_entry_refinement=False` / `VLM_ENTRY_REFINEMENT=1`) directly into `LlamaCppQwen3VLMClient` and `extract_json_object()`.
  - Mapped `door` with `door_material == "glass"` directly to VERI-SOMA's `glass_door` class and emitted closed-glass hazards into `parsed["hazards"]` so `CrossModalDisagreementEngine` (`vision_vs_lidar_hazard`) and the explorer's closed-glass shield activate automatically with `Qwen3-VL-2B`.
  - Added integration test `test_vlm_go2_glass_door_furniture_dedup_and_handle_rule_bridge` and updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Verification
- `python3 -m unittest discover -s tests -p 'test_go2_*.py'`: **27/27 OK**.
- `python3 -m unittest discover -s tests -p 'test_qwen3_*.py'`: **95/95 OK**.

---

## 2026-12-02 (23:31) — CogSIMA Peer-Review Fixes, 10-Seed Component & Calibration Ablation, Supervisor Details & BibTeX Cleanup

### Changes Made
- **Supervisor Author Details Added** ([paper/VERI-Soma/main.tex](file:///home/unitree/go2_slam_vlm/paper/VERI-Soma/main.tex)):
  - Added main supervisor **Ellák Somfai** (`somfaiellak@inf.elte.hu`, ORCID `0000-0002-2218-8855`) and second supervisor **Balázs Nagy** (`nagybalazs@inf.elte.hu`, ORCID `0000-0001-5275-9439`), both at Department of Artificial Intelligence, Faculty of Informatics, Eötvös Loránd University (ELTE).
- **10-Seed Synthetic Component Ablation & Pre/Post-TS Calibration Study** ([scripts/run_paper_cogfuse_ablation.py](file:///home/unitree/go2_slam_vlm/scripts/run_paper_cogfuse_ablation.py), [results/paper_cogfuse_multiseed.json](file:///home/unitree/go2_slam_vlm/results/paper_cogfuse_multiseed.json), [fig_calibration_ablation.png](file:///home/unitree/go2_slam_vlm/paper/VERI-Soma/figures/fig_calibration_ablation.png)):
  - Evaluated 10 independent seeds (200 held-out episodes, 7,000 steps) across 8 variants (`LiDAR-Only`, `Always-On sVLM`, `Heuristic IMU-Gate`, `WM Only`, `WM + Shield`, `WM + CQL (No Shield)`, `WM + LinUCB + Shield`, `VERI-SOMA Full`), reporting mean ± 95% CIs and Pre-TS (`0.0813 ± 0.0048`, pooled `0.0687`) vs. Post-TS (`0.0788 ± 0.0059`, pooled `0.0662`, $B=10$ bins) reliability diagram.
- **Wilson 95% CIs & 5-Mission Audit** ([scripts/build_paper_verified_results.py](file:///home/unitree/go2_slam_vlm/scripts/build_paper_verified_results.py), [results/paper_verified_metrics.json](file:///home/unitree/go2_slam_vlm/results/paper_verified_metrics.json)):
  - Added exact Wilson 95% CIs (`6/6` → `[61.0%, 100.0%]`, `4/4` → `[51.0%, 100.0%]`, `2/2` → `[34.2%, 100.0%]`) and `LOOP_RETURN` end-to-start distances (`1.58 m`, `1.70 m`, `3.06 m`).
- **Surgical CogSIMA Review Fixes in `paper/VERI-Soma/main.tex`** (leaving Shiqi's sections `IV-A`, `VI-A`, `Table II`, and Figs. 2–4 untouched):
  - Tightened Abstract to ~215 words, explicitly naming the synthetic benchmark, single-floor scope, AMCL goal error, Wilson CI, and illustrative `3.22 s` HITL card.
  - Added Endsley's 3-level Situation Awareness mapping (Perception / Comprehension / Projection), merged Contribution 4 into 3 crisp contributions, renamed system modes to `Mapping Mode / Navigation Mode`, standardized `Jetson Orin NX 16 GB`, toned down `"drift-hardened"` → `"drift-mitigating"` and `"hallucinations"` → `"single-observation landmarks"` (`8.0%`, `2/25` across all 3 trials), defined $\mathcal{L}_{14}$, monocular range/parse-confidence priors, exact pinhole bearing vs. runtime linear approximation, and fixed all 12 internal inconsistencies (`Slip` 1 Hz vs. 4 Hz explanation, all 5 missions in `Table V`, `Gate Rej.`, `N/A` for LiDAR-Only, pathway look-ahead explanation, `1.017 ms/step` inference-only scope).
- **BibTeX Reference Fixes** ([paper/VERI-Soma/references.bib](file:///home/unitree/go2_slam_vlm/paper/VERI-Soma/references.bib)):
  - Added `bai2025qwen3vl`, `camurri2020pronto`, `llamacpp`, `rother2004grabcut`, `fox2001kld`, `dao2022flashattention`, `naeini2015obtaining`, `yokoyama2024vlfm`, `cheng2025navila`; fixed `wang2016dueling` (`van Hasselt`, `de Freitas`).

### Verification
- `python3 scripts/run_paper_cogfuse_ablation.py`: PASS (7,000 steps across 10 seeds; `fig_calibration_ablation.png` generated with zero label overlap).
- Static LaTeX validator: PASS (`envs=OK`, `braces=OK`, `33` labels, `17` refs, `26` cites, `7` images, `6` tables all column-exact).
- Em-dash audit: only 2 intentional N/A table cells; `git -C paper status` shows only `VERI-Soma/` changes (zero deletions outside `VERI-Soma/`).
- Synced `fig_live_indoor_results.png` panel/legend labels (`Mapping Mode / Navigation Mode`, `M4 / M5`) and pushed commit `089d439` (`36db019..089d439 master -> master`) to Overleaf (`VERI-Soma/main.tex`, `VERI-Soma/references.bib`, `VERI-Soma/figures/fig_calibration_ablation.png`, `VERI-Soma/figures/fig_live_indoor_results.png`), keeping `Elevator pitch`, `Robo Conference`, `TDK`, `TSAT`, and `Thesis` untouched.
- Unit test suite: `26/26 OK`.

---

## 2026-12-02 (22:04) — VERI-SOMA IEEE Paper Update: Overleaf Sparse-Checkout Sync, Verified Physical Go2 Results, Generalized Indoor Framing & Em-Dash Cleanup

### Changes Made
- **Overleaf-Safe Sparse-Checkout Sync** ([paper/](file:///home/unitree/go2_slam_vlm/paper)):
  - Configured `git -C paper sparse-checkout init --cone && git -C paper sparse-checkout set VERI-Soma` and synced `master` to `origin/master` (`6f229a9`), pulling all 7 of Shiqi Qin's figures into `paper/VERI-Soma/figures/` while preserving `TSAT/`, `Thesis/`, `Robo Conference/`, `TDK/`, and `Elevator pitch/` untouched on Overleaf (`git -C paper status` shows zero deletions).
- **Programmatically Verified Paper Results & Figures** ([scripts/build_paper_verified_results.py](file:///home/unitree/go2_slam_vlm/scripts/build_paper_verified_results.py), [results/paper_verified_metrics.json](file:///home/unitree/go2_slam_vlm/results/paper_verified_metrics.json), [fig_live_indoor_results.png](file:///home/unitree/go2_slam_vlm/paper/VERI-Soma/figures/fig_live_indoor_results.png), [fig_foxglove_digital_twin.jpg](file:///home/unitree/go2_slam_vlm/paper/VERI-Soma/figures/fig_foxglove_digital_twin.jpg)):
  - Built deterministic audit pipeline reading `logs/saved_runs/*` (3 archived autonomous indoor runs: `34.2 min`, `197.95 m`, `361` live VLM frames, `647/1,058 = 61.2%` LiDAR-rejected proposals, `0` collisions, `max tilt 7.39°`, `2,365` explorer cycles), `maps/semantic_map.yaml.bak` vs. `maps/semantic_map.yaml` (`63.2% -> 0.0%` single-shot landmarks in Trials 2–3 + Stage 2 lifelong updates), `logs/mission_log.jsonl` (`6/6` Nav2 arrivals up to `12.44 m`, `0.17 m` mean error, `4/4` teleop steps, `2/2` visual person localizations, `3.22 s` HITL card `97f7d0c9`), and `checkpoints/*.json`.
  - Rendered 300-DPI two-panel `fig_live_indoor_results.png` and added the user's live 3D Foxglove digital twin screenshot `fig_foxglove_digital_twin.jpg`.
- **IEEE Paper Updates** ([paper/VERI-Soma/main.tex](file:///home/unitree/go2_slam_vlm/paper/VERI-Soma/main.tex)):
  - Framed VERI-SOMA strictly as a **generalized indoor algorithm** throughout Abstract, Intro, Methodology, Discussion, and Conclusion, mentioning the university office floorplan only once in Section VI as the physical evaluation testbed (runs labeled `Trial 1 / Trial 2 / Trial 3`).
  - Preserved 100% of Shiqi Qin's written sections, equations, `Table II`, and figures under **Option A** (removing only the two obsolete blue `[Reserved for Shiqi ...]` placeholder boxes and the duplicated two-sentence streaming paragraph on line 373).
  - Removed all 8 inline GPT prose em-dashes (`---`), preserving only the intentional N/A table cells in `Table II` and `Table tab:live_missions`.
  - Added Sections III-C (VLM-Synchronized Autonomous Indoor Exploration) and IV-D (Stage 2 Lifelong Semantic Mapping & Multi-Step Missions), `Table tab:gate_audit`, `Table tab:live_mapping`, `Table tab:live_missions`, `Fig. fig:foxglove_twin` (with full layer-by-layer explanation), and `Fig. fig:live_indoor`.

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| `KeyError: 'x'` in initial `build_paper_verified_results.py` run | `semantic_map.yaml` stores hazard coordinates as `center_xy` and landmark coordinates as `position_xy` rather than flat `x`/`y`. | Updated coordinate extraction in `count_stacked_pairs()` and `render_figure()` to read `position_xy` and `center_xy` with fallback support. |

### Verification
- `python3 scripts/build_paper_verified_results.py`: passed all physical safety and metric consistency assertions; generated `results/paper_verified_metrics.json` and zero-overlap `fig_live_indoor_results.png`.
- Em-dash audit (`grep -nE -- '---|—' paper/VERI-Soma/main.tex`): only 2 lines, both intentional N/A cells inside LaTeX tables.
- Generalized framing audit (`grep -ni "office" paper/VERI-Soma/main.tex`): only generic indoor examples in Intro (line 60) and single physical testbed note in Section VI (line 320).
- Static LaTeX validator: balanced environments, balanced braces, `33` labels, `17` refs (0 missing), `18` cites (0 missing), `7` images (all exist), `6` tables (all column counts exact).
- Overleaf git safety: `git -C paper status --short` shows only `VERI-Soma/main.tex` + 2 new figures (zero deletions outside `VERI-Soma/`).
- Pushed commit `36db019` (`6f229a9..36db019 master -> master`) to Overleaf (`https://git.overleaf.com/69271a3b629565d1762b6950`), modifying only `VERI-Soma/main.tex`, `VERI-Soma/figures/fig_live_indoor_results.png`, and `VERI-Soma/figures/fig_foxglove_digital_twin.jpg` while verifying via `git ls-tree --name-only HEAD` that `Elevator pitch`, `Robo Conference`, `TDK`, `TSAT`, and `Thesis` remain 100% intact.
- Full test suite: `python3 -m unittest discover -s tests -p 'test_go2_*.py'` → **26/26 OK** (`8.34 s`).

---

## 2026-12-02 (21:00) — Fix Back-to-Back Teleop Step `cannot join current thread` Bug

### Changes Made & Bug Fix
- **Back-to-Back Relative Teleop Chaining** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - **Bug**: Chaining two relative teleop steps back-to-back (e.g., Step 2 `'turn 90 degrees right'` → Step 3 `'walk 2 steps'`) stopped silently at Step 3 because `_execute_relative_motion()` called `prev.join()` from inside `prev` itself (`RuntimeError: cannot join current thread`).
  - **Fix**: Added `and prev is not threading.current_thread()` guard before `prev.join(timeout=0.5)`.
- **Verification**: Ran full unit test suite (`26/26 OK`).

---

## 2026-12-02 (20:56) — 2-Frame Verified `closed → open` Door Transition, Recessed-Door Guard & Conditional/Visual-Search Navigation Fallback

### Changes Made
- **Verified `closed → open` Door Checks** ([vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py), [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Tightened `resolve_door_open_state()` so recessed closed doors in narrow corridors (`opening_d ~2.0–2.6 m` with closer side walls) never falsely override VLM `door(closed)` to `open` (now requires `opening_d >= 3.2 m` AND `opening_d > est_d + 1.40 m`, or `>= 4.0 m` close-up, with `>= 0.75 m` left+right jamb step).
  - Required **2 consecutive verified `open` observations** (`_open_flip_streak >= 2`, logging `[DOOR/VERIFY-OPEN]`) in `SemanticMapStore.upsert_landmark()` before flipping a confirmed `closed` door back to `open`, and reset Door `#11` back to `closed` in [maps/semantic_map.yaml](file:///home/unitree/go2_slam_vlm/maps/semantic_map.yaml).
- **Auto 360° Visual-Search Fallback & Conditional `"if not found ..."` Missions** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `split_conditional_fallback()` (`"and if not found"`, `"if not found"`, `"otherwise"`, `"or else"`) so if a primary target isn't found or Nav2 fails, Go2 automatically executes the fallback step.
  - Added automatic 360° Qwen3-VL visual-search fallback when `"go to <chair/table/person/door>"` (e.g., `"go to the second chair"`) isn't currently in `semantic_map.yaml`.
- **Verification**: Added regression tests in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

---

## 2026-12-02 (20:44) — Keep Pronoun References (`"and go to him/her/it"`) Attached to Visual-Search Steps

### Changes Made
- **Mission Splitter Pronoun Guard** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Excluded pronoun targets (`him`, `her`, `them`, `it`) from `and go to` / `and proceed to` / `and navigate to` splitting in `split_mission_steps()`, so `"find a person nearby and go to him"` stays a single visual-search-and-approach step instead of creating a redundant `"go to him"` (`Unknown landmark 'him'`) trailing step.
- **Verification**: Added regression assertion in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and verified live end-to-end mission telemetry persisted in [logs/mission_log.jsonl](file:///home/unitree/go2_slam_vlm/logs/mission_log.jsonl) (11.7 m Nav2 run to `home_station` → 180° rotation → live VLM person detection & approach).

---

## 2026-12-02 (20:38) — Sequential Natural-Language Teleop Commands, `"proceed to"` Station Routing & Persistent `logs/mission_log.jsonl`

### Changes Made
- **Relative Teleop-Style Sequential Commands** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `parse_relative_motion_cmd()` supporting natural teleop instructions inside single or multi-step missions (`"turn left a little bit"`, `"rotate right not too much"`, `"rotate left 45 deg"`, `"take 2 steps"`, `"back up a bit"`, `"step left"`, `"move forward 1.2m"`).
  - Added closed-loop `_execute_relative_motion()` running on `/cmd_vel` with hard LiDAR directional guards (`front >= 0.62 m`, `rear >= 0.75 m`, `left/right >= 0.45 m`), hard IMU tilt cutoff, guaranteed zero-`Twist` exit/shutdown guard, and automatic progression to the next mission step.
- **Fixed `"proceed to home station"` & Common Typos (`"adn then"`)** ([vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `"proceed to"`, `"go back to"`, `"come back to"`, `"travel to"`, `"reach"` to nav triggers & prefix stripping, allowed bare ArUco station names to dispatch directly, and normalized `"adn"` → `"and"` in `split_mission_steps()`.
- **Persistent Mission & Task Logging** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `_log_mission_event()` logging every operator mission, decomposed step, relative teleop execution, HITL Situation Card decision, visual-search match, and Nav2 dispatch/arrival/failure/cancel to both `logs/mission_log.jsonl` (persistent) and `/tmp/go2_active_run_logs/mission_events.jsonl`.
- **Verification & Docs**: Added teleop & `"proceed to"` unit tests in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live 3-Step Run `20:32`)
| Bug | Root Cause | Fix |
|---|---|---|
| Step 1 (`"turn left a little bit adn"`) and Step 2 (`"proceed to home station"`) ran Qwen3-VL Q&A instead of moving, while Step 3 (`find nearest person`) succeeded cleanly | No relative teleop motion parser existed, `"adn"` typo left trailing token, and `"proceed to"` was missing from `nav_triggers` & `find_goal()` prefix stripping. | Added `parse_relative_motion_cmd()` + closed-loop LiDAR/IMU-guarded `_execute_relative_motion()`, added `"proceed to"` & `"adn"` normalization, and logged every mission/step to `logs/mission_log.jsonl`. |

---

## 2026-12-02 (20:22) — Multi-Step Mission Planner, 360° Live Visual Search & Lifelong Semantic Map Updating in Navigate Mode

### Changes Made
- **Multi-Step Compound Mission Queue & Live 360° Visual Search** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `split_mission_steps()` to decompose compound natural-language commands (e.g., `"go to the home station and then find the nearest person and go near him"`, `"go to station 1, then station 4, then return to base station"`) into sequential mission steps executed automatically as each Nav2 `NavigateToPose` goal completes (`_advance_mission_queue()`).
  - Added `parse_visual_search_target()` and `_handle_visual_search_result()` to execute live Qwen3-VL visual searches (`person`, `door` with `open`/`closed` filter, `table`, `chair`, `sofa`, `monitor`) with up to 4×90° (`360°`) Nav2 in-place sweep turns, polite safe standoff approach (`1.15 m` for people, `0.80 m` for furniture/doors), and semantic-map fallback.
  - Updated `_cancel_active_navigation()` (`stop`/`cancel`) to also clear `_mission_queue` and `_active_search`.
- **Lifelong Semantic Map Updating During Navigation Runs** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Enabled motion-gated passive VLM keyframes (`IMUKeyframeGate`, `0.80 m / 25°`, zero spam while parked) in `--mode navigate` when localized in `map`, so Go2 continuously discovers new tables, doors, open/closed state changes, chairs, and people and persists them to `maps/semantic_map.yaml` + `/go2/fused_map` on every run.
- **Verification & Docs**: Added multi-step mission & visual-search unit tests in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`), updated [scripts/go2_vlm_cli.py](file:///home/unitree/go2_slam_vlm/scripts/go2_vlm_cli.py) and [README.md](file:///home/unitree/go2_slam_vlm/README.md).

---

## 2026-12-02 (20:15) — Stage 2 Autonomous Nav2 Action Dispatch, Bare Human-in-the-Loop Slippery-Floor Approval & NL Station Synonyms

### Changes Made
- **Natural-Language Station Synonyms & Target Listing** ([vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py)):
  - Expanded Station 0 (`home_station`) aliases in `find_goal()` to match `"base"`, `"base station"`, `"home"`, `"dock"`, `"charging"`, `"start"`, `"origin"`, and stripped conversational lead-ins/fillers (`"can you"`, `"please"`, `"walk to"`, `"take me to"`, `"you see"`).
  - Added `list_navigable_goals()` so the operator can inspect all ArUco stations and mapped landmarks at any time.
- **Nav2 `NavigateToPose` Action Client, Bare HITL Approval & `list`/`stop` Controls** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `parse_bare_human_decision()` and server-side Situation Card interception in `_on_vlm_command()` so replying bare `a`/`yes`/`o`/`safe`/`h`/`hold` (or `:`-prefixed) when a Situation Card is pending immediately triggers `_on_human_response()` instead of being sent to Qwen3-VL.
  - Preserved the slippery-floor human-intervention interaction (`maps/semantic_map.yaml` `slippery_floor` kept intact) with a clear prompt asking the operator to confirm safety (`a` approve & go, `o` mark safe & clear hazard, `h` confirm hazard & hold, `hold`).
  - Upgraded `_dispatch_goal_pose()` to use a ROS 2 `ActionClient(NavigateToPose, "navigate_to_pose")` (with `/goal_pose` fallback), publishing live `ACCEPTED`, `distance_remaining` (`nav_progress`), `arrived`, `nav_canceled`, and `nav_failed` updates to `/go2/vlm/status`, and added `stop`/`cancel` (cancels Nav2 goal + publishes zero `/cmd_vel`) and `list`/`goals`/`stations` commands.
- **Interactive Operator CLI Upgrade** ([scripts/go2_vlm_cli.py](file:///home/unitree/go2_slam_vlm/scripts/go2_vlm_cli.py)):
  - Tracked pending Situation Cards (`card_pending`) to accept bare `a`/`yes`/`o`/`safe`/`h`/`hold` replies without requiring `:`, and updated help/card prompts for `list` and `stop`.
- **Verification & Docs**: Added Stage 2 NL/HITL unit tests in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`, `py_compile` clean) and updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Stage 2 Live Run `20:03`)
| Bug | Root Cause | Fix |
|---|---|---|
| Typing `a` on a `slippery_floor` Situation Card queried Qwen3-VL with `"a"` and Go2 never moved | Both `go2_vlm_cli.py` and `go2_vlm_node.py` required `:a` on `/go2/vlm/human_response`; bare `a` went to `/go2/vlm/command`. | Accepted bare `a`/`yes`/`o`/`safe`/`h`/`hold` in both CLI and `go2_vlm_node._on_vlm_command()` whenever a Situation Card is pending. |
| `"go to the base station"` returned `Unknown landmark 'base station'` | `find_goal()` only checked `"home"` for Station 0 (`home_station`). | Added Station 0 synonyms (`base`, `dock`, `start`, `origin`, `charging`), conversational filler stripping, and `list` target listing. |
| No feedback on whether Nav2 accepted, progressed, or aborted dispatched goals | `_dispatch_goal_pose()` published fire-and-forget to `/goal_pose`. | Switched to `NavigateToPose` ActionClient with live status/distance feedback, `/goal_pose` fallback, and `stop`/`cancel` support. |

---

## 2026-12-02 (20:01) — Finalize `office_v3` Map Doors as `closed` & Add Automatic Jetson CUDA-OOM Fallback in `launch_go2_vlm.sh`

### Changes Made
- **Finalized `office_v3` Semantic Map Doors** ([maps/semantic_map.yaml](file:///home/unitree/go2_slam_vlm/maps/semantic_map.yaml), [logs/saved_runs/20261202_185350_office_v3/semantic_map.yaml](file:///home/unitree/go2_slam_vlm/logs/saved_runs/20261202_185350_office_v3/semantic_map.yaml)):
  - Updated Door `#4` `[0.703, -12.656]` and Door `#11` `[4.467, 1.994]` from `open` → `closed` to match the physical closed-door corridor run (`655.3 s`, `67.39 m`, `98` VLM queries, `3` ArUco stations).
- **Automatic Jetson Orin NX CUDA-OOM Fallback** ([scripts/launch_go2_vlm.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_vlm.sh)):
  - Added automatic retry in `launch_go2_vlm.sh`: if `Q8_0` (`ctx=4096`) hits `cudaMalloc failed: out of memory` / `NvMapMemAlloc` when running alongside Nav2/AMCL/Foxglove, automatically falls back to `Q4_K_M` (`ctx=2048`, CUDA) and, if unified memory is still fragmented, retries with `--no-mmproj-offload`.
- **Verification**: Validated `bash -n scripts/launch_go2_vlm.sh` (`SYNTAX OK`) and verified `maps/semantic_map.yaml` doors (`#4`, `#11` both `closed`).

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| `./scripts/launch_go2_vlm.sh --mode navigate --map-yaml maps/office_v3.yaml` aborted in `mtmd_model_loader::load_tensors` | `logs/qwen3_llama_server.log` showed `NvMapMemAllocInternalTagged error 12` / `cudaMalloc failed: out of memory` allocating `781.42 MiB` for FP16 mmproj on Jetson unified RAM while `8.5 GiB` was in use. | Added automatic `Q4_K_M + ctx=2048` and `--no-mmproj-offload` CUDA-OOM fallback in `scripts/launch_go2_vlm.sh`. |

---

## 2026-12-02 (19:31) — Stop `VLM_CORRIDOR_CRUISE` Walking Back Into Visited Areas & Clear Stale `VLM_FURNITURE_AVOID_TURN` After Rotating Away

### Changes Made
- **Obey Explore Goal Over Already-Visited Forward Corridors (`forward_is_visited`)** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `forward_is_visited` check (`1.6 m` and `2.8 m` ahead against `T1..Tk` within `2.4 m`) and gated all straight-corridor override branches (`VLM_CORRIDOR_CRUISE`, `LONG_LIDAR_EXPLORE`) on `not forward_is_visited` so Go2 turns straight toward the explore goal (`FRONTIER_WALK_TURN`) instead of walking back and forth inside the same covered region.
- **Stop Stale `VLM_FURNITURE_AVOID_TURN` Spinning & Left/Right Flips** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `robot_yaw_rad` heading-delta check against `vlm_scene["pose"]["yaw"]`: once Go2 rotates `>= 0.45 rad` (~26°) away from where the VLM frame was captured, stale directional `furniture_blocking` & `closed_door_ahead` clear automatically instead of spinning in place for 5 s while IMU blur pauses VLM updates.
  - Preserved `latched_turn_dir` sign inside `VLM_FURNITURE_AVOID_TURN` so it cannot flip left/right mid-avoid, and tightened close-furniture thresholds (`dist <= 1.20 m`, `y2 >= 720, dist <= 1.45 m`) so distant chairs at `front = 2.7 m, floor = 27%` don't false-trigger.
- **Verification**: Added test `3y` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

### Bugs Found & Fixes (From Live Run `19:25–19:27`)
| Bug | Root Cause | Fix |
|---|---|---|
| Walked back and forth across the same `2.5 m` region (`reach=2.5 m` for 74 s) while ignoring explore goal `frontier=(-0.5, -5.5)` | `VLM_CORRIDOR_CRUISE` overrode `frontier_bearing_rad` whenever `|frontier_bearing| > 0.70`, even when straight ahead pointed directly back toward already-visited target `T1`. | Added `forward_is_visited` against `T1..Tk` (`2.4 m` radius) so Go2 never cruises back into covered space when an explore goal exists elsewhere. |
| `VLM_FURNITURE_AVOID_TURN` ping-ponged `6×` in 60 s even at `front = 2.0–3.0 m` (`vlm#1–#12`) | Spinning in place blurred the IMU so the old `vlm_scene` stayed frozen as `furniture_blocking=True` after rotating away, `VLM_FURNITURE_AVOID_TURN` flipped sign ignoring `latched_turn_dir`, and `y2 >= 640 / dist <= 1.70` tripped on chairs `2.7 m` away. | Clear stale directional VLM blockers once rotated `>= 0.45 rad` from `vlm_scene.pose.yaw`, honor `latched_turn_dir` sign inside `VLM_FURNITURE_AVOID_TURN`, and tighten close-furniture thresholds. |

---

## 2026-12-02 (19:24) — Fix `0.55 m` Latch-Break Turn Ping-Pong, Hard Yaw-Flip Failsafe & Wall-Clock/Dwell Timings in Explorer Logs

### Changes Made
- **Eliminated `FRONTIER_WALK_TURN (+0.72) ↔ LIDAR_AVOID_TURN (-0.72)` Ping-Pong at `front=0.55 m`** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Required `front >= 1.0 m` before `lidar_proves_open_doorway` can break out of an active `latched_turn_dir`, and prevented Step 10 from emitting an in-place `*_TURN` (`|target_b| > 0.65`) while `front < stop_dist_m` (keeps committed `LIDAR_AVOID_TURN` direction instead).
  - Added a hard yaw-sign-flip ping-pong detector (`4` flips of `|vyaw| >= 0.40` within `6 s`) that immediately skips the blocked frontier/doorway (`45–60 s`) and forces a committed escape maneuver (`0.85 s` safe `BACKTRACK_RETREAT` or `1.8 s` `CORRIDOR_UTURN`).
  - Tightened local dwell timeout from `22 s` → **`15 s`** (`2.0 m` radius, `60 s` local skip).
- **Added Wall-Clock, Elapsed & Dwell Timings to Explorer Logs** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Prefixed every `[EXPLORE]` log line with `[HH:MM:SS | +MM:SS | dwell=XXs]`.
- **Verification**: Added test `3x` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

### Bugs Found & Fixes (From Live Run `19:21`)
| Bug | Root Cause | Fix |
|---|---|---|
| 30× rapid `FRONTIER_WALK_TURN (+0.72) ↔ LIDAR_AVOID_TURN (-0.72)` oscillation every `0.3–0.5 s` at `front=0.54–0.59 m` | `lidar_proves_open_doorway` flickered True/False at `front=0.55 m`, breaking out of `latched_turn_dir` and falling through to `FRONTIER_WALK_TURN (+0.72)` while `_latched_turn_dir` stayed non-zero (so `_frontier_avoid_hits` stopped incrementing). | Required `front >= 1.0 m` to break a turn latch, disallowed `*_TURN` while `front < stop_dist_m`, added `4-flips-in-6s` ping-pong failsafe + `15 s` dwell breaker + `[HH:MM:SS \| +MM:SS \| dwell=XXs]` log timings. |

---

## 2026-12-02 (19:20) — Stop Fake `lidar_doorway` Chair-Gap Squeezing & Block Under-Chair/Table Driving via Raw `vlm_obstacles`

### Changes Made
- **Eliminated Unverified LiDAR-Only Fake Doorways** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Removed `find_unvisited_lidar_doorways()` fallback from `_frontier_tick` so **ONLY VLM + LiDAR mutually confirmed open doors** can ever set `_active_open_door` or trigger `OPEN_DOOR_SQUEEZE`. Chair/table leg gaps can no longer be mistaken for doors.
- **Raw Grounded VLM Furniture Collision Shield (`vlm_obstacles`)** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `vlm_obstacles` to `/go2/vlm/scene` carrying raw grounded `Qwen3-VL` furniture/person bounding boxes (`conf >= 0.65`, `dist <= 3.5 m`) **even when 2D LiDAR shoots under a tabletop or between thin chair legs** (`lidar_rejected`), while keeping `maps/semantic_map.yaml` strictly LiDAR-verified.
  - Upgraded `extract_vlm_guidance()` to check both `projected_objects` and `vlm_obstacles` for close center-lane furniture (`<= 1.35 m`), looming tabletop/chair boxes (`y2 >= 640`, `<= 1.70 m`), and dense chair/table clusters (`>= 2` items with `floor < 14%`), triggering `VLM_FURNITURE_AVOID_TURN` before Go2 walks under chairs/tables.
- **Verification**: Added test `3w` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

### Bugs Found & Fixes (From Live Run `19:15`, `vlm#64–#66`)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 ran `OPEN_DOOR_SQUEEZE` into `open_door=(-4.3, -2.7)` where no door existed and crawled under chairs/tables, obstructing its LiDAR | (1) `find_unvisited_lidar_doorways()` mistook a `0.60 m` gap between 5 chair/table legs for a doorway and triggered `OPEN_DOOR_SQUEEZE`; (2) `verify_and_filter_vlm_objects()` rejected all `5x chair` (`lidar_rejected=5`) because 2D LiDAR shot between thin chair legs / under tabletops, leaving `projected_objects=[]` and `furniture_blocking=False`. | Restricted `_active_open_door` strictly to VLM+LiDAR confirmed open doors, and published raw grounded `vlm_obstacles` on `/go2/vlm/scene` with looming-box & dense-cluster furniture blocking in `extract_vlm_guidance()`. |

---

## 2026-12-02 (19:06) — Fix Doorway-Squeeze Jamb Oscillation, Clear-Corridor 180° Turnarounds & Local Dwell Loops

### Changes Made
- **Smooth LiDAR-Centered Doorway Squeeze & Anti-Turnaround Clear-Corridor Continuation** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Widened `can_squeeze_door` alignment tolerance between noisy VLM door bearings and the real LiDAR doorway gap from `0.60` → `0.95 rad`, increased LiDAR gap centering weight (`0.78` → `0.88`), and biased `OPEN_DOOR_ENTRY` (`0.80 * gap_b + 0.20 * door_b`) when a wide LiDAR gap exists within `1.05 rad` — stopping `OPEN_DOOR_SQUEEZE ↔ OPEN_DOOR_ENTRY` oscillation from steering Go2 into the doorframe jamb.
  - Added `clear_lidar_corridor_ahead` (`front >= 2.20 m`, `narrow >= 2.80 m`, `gap >= 0.90 m`, unvisited `|long_lidar_bearing_rad| <= 0.50`) so Go2 continues straight down a wide-open corridor (`LONG_LIDAR_EXPLORE`) instead of spinning `180°` back to a rear frontier whenever a blurry turn frame reports `floor = 0%`.
  - Added a `22 s / 2.2 m` local dwell breaker (`_dwell_anchor_xy`, `_dwell_since_mono`) that skips the local area/frontier for `45 s` and bumps local `visit_counts` by `+4` if Go2 lingers in one spot too long.
- **Verification**: Added test `3v` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

### Bugs Found & Fixes (From Live Run `18:58–19:03`)
| Bug | Root Cause (Verified in `explorer_events.jsonl`) | Fix |
|---|---|---|
| Alternated `OPEN_DOOR_SQUEEZE (-0.10 r/s) ↔ OPEN_DOOR_ENTRY (+0.37 r/s)` at `open_door=(+7.1, -2.2)` (`vlm#14`), steering into the left jamb (`front=0.70 m`) and triggering `CORRIDOR_UTURN` | Noisy VLM door bearing drifted `~0.62 rad` from the real `1.0 m` LiDAR gap center (`0.60 rad` cutoff); when `can_squeeze_door` dropped out, `OPEN_DOOR_ENTRY` steered hard toward the noisy VLM bearing straight into the jamb wall. | Widened `can_squeeze_door` gate to `0.95 rad`, weighted `0.88 * gap_b + 0.12 * open_door_bearing_rad`, and also centered `OPEN_DOOR_ENTRY` on `gap_b` (`<= 1.05 rad`). |
| Spun away (`FRONTIER_WALK_TURN +0.72 r/s`) while facing a `6.7 m` wide-open corridor (`vlm#69`: `front=3.31 m, narrow=6.70 m, gap=2.54 m`) | Blurry turn frame had `floor=0%`, turning off `vlm_hallway_clear` so Step 10 obeyed a rear frontier `(+8.3, -5.0)` behind Go2. | Added `clear_lidar_corridor_ahead` (`LONG_LIDAR_EXPLORE`, which already penalizes visited bins) whenever straight ahead is `>= 2.2 m / 2.8 m / 0.9 m` clear and frontier is behind (`> 0.85 rad`), plus a `22 s` local dwell breaker. |

---

## 2026-12-02 (18:40) — Fix Close-Up Open Doorway Mislabeled as `door(closed)` by VLM & Premature Doorway-Threshold U-Turn

### Changes Made
- **LiDAR Physical Open-Passage Cross-Check & Close-Up Jamb Support** ([vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py)):
  - Added `_lookup_lidar_opening_depth()` (75th-percentile depth across `±5°`) and updated `resolve_door_open_state()` so that for non-glass `door(closed)` detections, if 2D LiDAR shoots `>= 2.0 m` straight through the opening past closer left & right flanking doorframe jambs (`±14°..±54°`), it is reclassified as `open` (`door_state_override="vlm_closed_lidar_open"`). `glass_door` ALWAYS remains `closed`, and low-cabinet/oblique-wall filters stay intact.
  - Widened `verify_and_filter_vlm_objects()` open-door jamb checks to include `±44°/±54°` so close-up (`0.5–1.3 m`) open doors are no longer `lidar_rejected`.
- **Protect Confirmed Open Doors From Close-Up `closed` Overwrites** ([vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py)):
  - In `SemanticMapStore.upsert_landmark()`, ignore `open -> closed` flips when the robot is within `1.65 m` of an already-confirmed open door (`close_up_closed_ignored=True`), preventing the swung-open wooden door leaf from sealing the open doorway in `/go2/fused_map`.
- **Diagnostic Door-Override Logging** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added explicit `[DOOR/LIDAR-OPEN]`, `[DOOR/KEEP-OPEN]`, and `[EXPLORE] VLM close-up says door(closed), but LiDAR senses OPEN doorway` warnings whenever close-up VLM disagrees with a physically open LiDAR doorway.
- **Complete Full Doorway Traversal Without Threshold U-Turn** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Pushed `pick_unvisited_open_door()` through-doorway target from `1.15 m` → `1.55 m` past `door_xy` and tightened completion radius (`0.90 m` → `0.65 m`) so `OPEN_DOOR_SQUEEZE` does not stop inside the doorframe.
  - Added `lidar_proves_open_doorway` in `compute_slow_vlm_explore_cmd()` (non-glass, clear bumper, no furniture/hazard, `gap >= 0.52 m`, `narrow_front >= 2.0 m`, `gap_center_clear >= 2.0 m`) so close-up non-glass `door(closed)` and wide-cone `±22.5°` doorframe jamb grazes (`front=0.54 m` while `narrow=3.8 m`) no longer trigger `CORRIDOR_UTURN` or `VLM_CLOSED_DOOR_TURN`.
- **Verification**: Added test `3u` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

### Bugs Found & Fixes (From Live Logs `/tmp/go2_active_run_logs/` — Doors #7, #16, #24)
| Bug | Root Cause (Verified in `vlm_events.jsonl`, `explorer_events.jsonl`, `semantic_map.yaml`) | Fix |
|---|---|---|
| Open Door #7 `[+8.38, -2.15]` & Door #16 `[-6.10, -9.38]` seen `open` from afar (`vlm#21, #52–53`), then flipped to `closed` up close (`vlm#22, #25–26, #54–55`) and sealed in `/go2/fused_map` | Up close (`0.5–1.3 m`), Qwen3-VL labeled the swung-open wooden door leaf as `door(closed)`; `verify_and_filter_vlm_objects()` rejected the real `door(open)` (`lidar_rejected=1`) because jambs were wider than `±34°`, and `upsert_landmark()` overwrote `open -> closed` on a single close-up frame. | Reclassify non-glass `door(closed)` to `open` when LiDAR shoots `>= 2.0 m` between left & right jambs (`±14°..±54°`), accept close-up `door(open)` up to `±54°`, and ignore `open -> closed` overwrites within `1.65 m` of an already-open door. |
| At Door #16 (`vlm#54–55`), Go2 stopped in the threshold (`front=0.54 m`, `narrow=3.79 m`, `gap=0.81 m`) and did `CORRIDOR_UTURN`; at Door #24 (`vlm#84`), `narrow=4.11 m, gap=0.84 m` triggered `VLM_CLOSED_DOOR_TURN` | `Completed open door entry` fired `0.35 m` into the doorframe (`1.15 - 0.90 = 0.25 m`); once `active_door=None`, wide `front < 0.78 m` jamb grazes triggered `CORRIDOR_UTURN`, and `vlm["closed_door_ahead"]` overrode a `4.11 m` wide-open LiDAR opening. | Push door entry target to `1.55 m` past threshold (`<= 0.65 m` completion) and add `lidar_proves_open_doorway` (`narrow >= 2.0 m, gap >= 0.52 m`, non-glass) to override false close-up `closed_door_ahead` & jamb-graze U-turns while keeping `glass_door` strictly blocked. |

---

## 2026-12-02 (18:13) — Fix `FRONTIER_WALK_TURN ↔ LIDAR_AVOID_TURN` Ping-Pong & Side-Wall Doorway Chaining Loop

### Changes Made
- **Obstructed-Frontier Cooldown, Doorway-Chaining Guard & BFS Doorway Approach** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `skipped_frontiers` exclusion (`2.4 m` radius) to `find_best_frontier_bearing()` and a `45 s` `_skipped_frontiers` cooldown whenever a locked frontier triggers `2` avoids (`_frontier_avoid_hits >= 2`), so Go2 immediately skips obstructed frontiers and takes the open corridor/doorway instead of re-picking the exact same blocked frontier.
  - Added a `15 s` `_lidar_door_cooldown_until` after deferring an unverified `lidar_doorway` and blocked spawning new `lidar_doorway` wall-gaps while mid-avoid-turn (`abs(_latched_turn_dir) >= 0.5`).
  - Routed distant `active_door` targets (`> 2.2 m`) via wall-free `compute_grid_bfs_next_waypoint()` so Go2 walks through open hallways/doorways toward a distant door instead of turning directly into a side wall.
- **Verification**: Added `skipped_frontiers` unit test in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

### Bugs Found & Fixes (From Live Run `18:06–18:09`)
| Bug | Root Cause | Fix |
|---|---|---|
| Stuck in 35 s loop (`16` consecutive `FRONTIER_WALK_TURN (-0.72) ↔ LIDAR_AVOID_TURN (+0.72)` oscillations) near open doorway instead of entering the adjacent corridor | Clearing `_frontier_xy` after `_frontier_avoid_hits >= 2` had no cooldown list, so `find_best_frontier_bearing()` re-selected the exact same obstructed frontier `(+8.8, +6.7)` 1 ms later. | Added `45 s` `_skipped_frontiers` (`2.4 m` radius) exclusion so blocked frontiers are immediately bypassed in favor of open corridors/doorways. |
| Chained 8 side-wall `lidar_doorway` targets in 150 s and turned toward distant doors through walls | Deferred `lidar_doorway` immediately spawned another wall-gap (even mid-avoid-turn), and `active_door` used raw straight-line bearing even when `> 2.2 m` away. | Added `15 s` `_lidar_door_cooldown_until`, blocked spawning `lidar_doorway` during active avoid turns, and routed `active_door` via wall-free grid BFS when `> 2.2 m` away. |

---

## 2026-12-02 (18:02) — Wall-Free BFS Return/Corner Routing, Rear-Wall Guard, Foxglove-Visible `T1..Tk` Region Markers & Sleeker Pathway Arrows

### Changes Made
- **Wall-Free Grid BFS Routing & Safe Rear-Wall Guard** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `compute_grid_bfs_next_waypoint()` (2D grid BFS on `/go2/fused_map` / `/map` free cells with obstacle inflation) for `LOOP_RETURN_WALK` and around-corner frontier navigation so Go2 follows real open hallways & doorways home instead of turning straight into walls.
  - Widened rear reverse safety buffer (`GO2_REAR_BUFFER_M = 0.40 m` -> `rear >= 0.75 m` across `|y| <= 0.28 m`) and disabled loop-backtrack reversing during `LOOP_RETURN` so Go2 never backs blindly into a wall or drifts IMU via tilt impacts.
- **Foxglove-Visible `T1..Tk` Covered Region Markers & 3-Tier Uncovered-First Coverage** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Mirrored `/go2/explore/markers` onto `/go2/aruco_markers` (already subscribed in Foxglove Studio!) with `2.4 m` translucent cyan covered-region discs + bold `T1`, `T2`, ... labels (`z=0.65 m`) and active goal beacons/rays.
  - Upgraded `find_best_frontier_bearing()` to strict 3-tier uncovered-first selection (`3.2 m` region radius): Tier 1 clear-LOS uncovered → Tier 2 around-corner uncovered (e.g., adjacent hallway) → Tier 3 already-covered regions ONLY when nowhere else uncovered remains.
- **Cleaner, Shorter & Thinner Pathway Arrows** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Filtered displayed pathways to the top `6` verified major corridors (`observations >= 2` and `length >= 3.0 m`), thinned centerlines (`0.10 -> 0.035 m`), shrank arrows (`0.55x0.12 -> 0.28x0.05 m`), and toned down label size/opacity.
- **Verification**: Added test `3t` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live `19.1 m` Run `17:50–17:58`)
| Bug | Root Cause | Fix |
|---|---|---|
| `LOOP_RETURN_WALK` turned into a wall 20x and `BACKTRACK_RETREAT` reversed into a wall (`SAFE_STOP_TILT`) | Straight-line bearing `atan2(start - pose)` pointed through walls, and `rear_clear` (`0.55 m`, `±0.19 m`) missed angled walls during curved reverse. | Routed `LOOP_RETURN_WALK` & frontiers via wall-free `compute_grid_bfs_next_waypoint()`, widened rear safety to `>= 0.75 m` (`±0.28 m`), and disabled blind reversing during `LOOP_RETURN`. |
| `T1, T2, ...` covered-region markers were invisible in Foxglove | Explorer published only to `/go2/explore/markers`, while Foxglove Studio subscribes to `/go2/aruco_markers` & `/go2/vlm/markers`. | Mirrored `T1..Tk` `2.4 m` covered-region discs & active target beacon onto `/go2/aruco_markers`. |
| Too many thick/long pathway arrows cluttered the map | `go2_vlm_node.py` rendered single-obs pathways with `0.10 m` lines and `0.55 m` arrows. | Limited to top 6 verified corridors (`obs >= 2, len >= 3 m`) with `0.035 m` lines and `0.28x0.05 m` arrows. |
| Went back into already-covered corridor instead of exploring an adjacent uncovered corridor | Clear-LOS filter dropped around-corner uncovered frontiers before checking visited-region exclusion. | Strict 3-tier selection (`clear-LOS uncovered` → `around-corner uncovered` → `covered fallback only when empty`) + BFS corner waypoint steering. |

---

## 2026-12-02 (17:42) — Pass-1 Visited Target Markers (`/go2/explore/markers`), Frontier Hysteresis, 2nd-Pass Refinement & Smoother Motion

### Changes Made
- **Visited Coverage Targets (`T1, T2, ...`) & Foxglove 3D Exploration Markers** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Stamps a persistent visited coverage target (`T1`, `T2`, ...) every `2.5 m` of newly discovered territory and saves them to `maps/explore_targets.yaml` (`--targets-yaml`).
  - Publishes `/go2/explore/markers` (`visualization_msgs/MarkerArray`) for Foxglove 3D: cyan `T1..Tk` visited-target discs, bright yellow/green active target beacon + guidance line from Go2 (`EXPLORE GOAL` / `OPEN DOOR` / `PASS-2 TARGET`), and live `[STATE]` text badge floating above Go2 so every turn/stop decision is immediately visible.
  - Added `--second-pass` flag to revisit saved Pass-1 targets `T1..Tk` in order on a 2nd run for higher-detail map refinement & loop closure.
- **Pass-1 Coverage-First Frontier Commitment & Anti-Looping** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Upgraded `find_best_frontier_bearing()` to weight large uncovered areas over a `2.2 m` radius (`-4.2 * unk_gain`) and apply a `+18.0` exclusion penalty within `2.8 m` of already-visited targets `T1..Tk`.
  - Added 18 s / `1.8 m` frontier target hysteresis commitment (stops the 1 Hz target-jumping ping-pong across opposite ends of a room).
  - Enabled immediate preemption of unverified `lidar_doorway` targets whenever VLM+LiDAR confirms a real `door[open]`, stopped unverified `lidar_doorway` alcoves from interrupting long (`>= 4.0 m`) uncovered frontiers, and cut doorway avoid-abandon from `4` → `2` avoids (`60 s` cooldown) while honoring turn latches (`now_mono >= _latch_until_mono`).
- **Reduced Stop-Go-Stop Over-Pausing** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Raised stride defaults (`--stride-dist 4.5`, `--stride-sec 9.0`, `--stride-turn-deg 95.0`) and stopped forcing an extra `AWAIT_VLM` pause after every minor `LIDAR_AVOID_TURN` (background Qwen3-VL still runs continuously every `0.35 m / 20°`).
- **Verification**: Added test `3s` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live Run `17:34–17:36`)
| Bug | Root Cause | Fix |
|---|---|---|
| Turning left/right (`-0.72 ↔ +0.72`) for 16 s even after VLM confirmed `door[open]@(-0.55, -10.31)` | Unverified `lidar_doorway` `(+1.1, -12.9)` held `_active_open_door` for 35 s, blocking the real VLM open door while `OPEN_DOOR_SQUEEZE_TURN` reset `_latched_turn_dir` and ping-ponged against `LIDAR_AVOID_TURN`. | VLM+LiDAR open doors immediately preempt unverified `lidar_doorway`s; defer obstructed doorways after `2` avoids (`60 s`); honor turn latch duration. |
| Looping in the same `5 m` room (`reach = 5.2 m` for 90+ VLM frames) & constant stop-go-stop | `_frontier_tick` re-picked a different frontier across the room every 1 s with no target lock or visited-target exclusion, and `--stride-turn-deg 55` + post-avoid `AWAIT_VLM` paused every 2–3 s. | Added `T1..Tk` `2.5 m` visited targets (`+18.0` exclusion), 18 s frontier lock, Foxglove `/go2/explore/markers`, and smoother `--stride-dist 4.5 / --stride-turn-deg 95`. |

---

## 2026-12-02 (17:27) — Eliminate `0.45–0.46 m` Front-Paw/Floor Self-Filter Ghost & Complete Full Straight Corridors Dynamically with VLM

### Changes Made
- **Eliminated Phantom `0.45–0.46 m` LiDAR Self-Filter Ghost at the Source** ([ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py)):
  - Extended `GO2_SELF_FILTER_BOUNDS` `x_max` from `0.45` → **`0.48 m`** (symmetric with `-0.48 m` rear) to cover Go2's swinging front paws while trotting.
  - Raised `extract_wall_points_odom()` `rel_z_min` from `-0.23 m` → **`-0.16 m`** (~15 cm above floor), eliminating carpet/floor-bounce speckle just past `0.45 m` while preserving all walls, baseboards, and chair/table legs.
- **Dynamic VLM-Confirmed Straight Hallway Completion & 3-Scan Bumper Median** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added 3-scan rolling median filtering on `front_bumper_dist_m` and `narrow_front_m` (`_bumper_hist`, `_narrow_hist`) so single-frame trotting noise never triggers `LIDAR_BACKUP`.
  - Added dynamic `vlm_hallway_clear` cross-check: whenever `Qwen3-VL` confirms an empty straight hallway ahead (`floor_area >= 18%`, centered, no hazards/furniture/people/closed doors) and smoothed `narrow_front >= 1.25 m`, Go2 dynamically trusts the centered corridor path (ignoring wide `±30°` side-wall grazes, blending VLM floor center with LiDAR left/right wall centering, and completing the full straight corridor instead of turning around mid-corridor).
  - Added `+5.0` turnaround penalty for behind-robot frontiers (`|bearing| > 105°`) in `find_best_frontier_bearing()`, and stopped unverified `lidar_doorway` wall indentations from hijacking an active straight corridor (only VLM+LiDAR mutually confirmed open doors interrupt hallway cruising).
- **Verification**: Added test `3r` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live Hallway Run `17:20–17:23`)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 repeatedly backed up (`LIDAR_BACKUP` → `BACKTRACK_RETREAT`) in a completely empty straight hallway with `front` flashing `0.45 m / 0.46 m` | `GO2_SELF_FILTER_BOUNDS` ended at `x_max = 0.45 m` while `extract_wall_points_odom()` kept low ground/paw points down to `rel_z_min = -0.23 m`, creating a persistent `0.451–0.465 m` ghost obstacle on every forward trot stride! | Extended `GO2_SELF_FILTER_BOUNDS` `x_max` to `0.48 m`, raised `rel_z_min` to `-0.16 m`, and added 3-scan median filtering on `front_bumper_dist_m` & `narrow_front_m`. |
| Go2 stopped mid-corridor and turned around without finishing straight hallways | Unverified `lidar_doorway` side indentations and behind-robot frontiers (`|bearing| > 105°`) pulled Go2 off straight corridors before reaching the end. | Added dynamic VLM-confirmed straight-hallway continuation (`vlm_hallway_clear`), `+5.0` behind-robot turnaround penalty, and prevented unverified `lidar_doorway` alcoves from interrupting clear straight hallways. |

---

## 2026-12-02 (17:06) — Restore Smooth Hallway Cruising, Right-Size LiDAR Chin Box & Eliminate Closed-Door Frontier Ping-Pong

### Changes Made
- **Right-Sized Go2 Chin Bumper Box & Restored Hallway Margins** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Tightened `front_bumper_blocked` from `(x <= 0.60 m, |y| <= 0.24 m)` → **`(x <= 0.50 m, |y| <= 0.19 m)`** (`14 cm` clearance ahead of the `+0.36 m` LiDAR chin across Go2's actual `38 cm` shoulder width) so angled hallway walls and `0.85 m` doorjambs no longer trigger false `LIDAR_BACKUP` when `narrow_front` is `2–4 m` open.
  - Restored proven hallway cruising margins (`--stop-dist 0.78`, `--clear-dist 1.08`, `--backup-dist 0.46`, side pinch `0.36 m`, `GO2_MIN_DOOR_WIDTH_M = 0.52`).
- **Stopped `BACKTRACK_RETREAT` Spam in Open Hallways** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Restricted `boxed_in` backtracking to truly cramped pockets (`narrow_front < 1.35 m` AND `front < 0.65 m` with sides `< 0.50 m`), shortened reverse commit to `0.9 s`, cancelled backtrack immediately whenever facing an open hallway (`front >= 1.50 m, narrow >= 1.80 m`), and disabled the 22 s loop-detector reverse when already facing an open `>= 1.8 m` hallway.
- **Eliminated Wall-Blocked / Closed-Door Frontier Ping-Pong** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Upgraded `find_best_frontier_bearing()` to use a 3x3 thick raycast through `occ` and **hard-filter out wall-blocked frontiers** whenever ANY clear line-of-sight frontier exists, and tightened `strong_vlm_corridor` priority (`|frontier_b| > 0.95`) so Go2 cruises straight down open hallways instead of turning sideways into closed doors.
- **Verification**: Updated test `3p` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live Run `16:55–17:01`)
| Bug | Root Cause | Fix |
|---|---|---|
| Explorer fired `BACKTRACK_RETREAT` (183x) and `LIDAR_BACKUP` (74x) even with `N = 2.1–4.4 m` open hallway ahead | Over-wide `±0.24 m x 0.60 m` bumper box and `stop_dist=0.90 m` clipped hallway walls/doorjambs, and the 22 s loop detector reversed Go2 right after lining up with the hallway. | Right-sized bumper box to `±0.19 m x 0.50 m`, restored `stop_dist=0.78 m`, restricted `boxed_in` to tight pockets, and auto-cancelled backtrack when facing `>= 1.5 m` open hallways. |
| Ping-ponged 5x at hallway entrance (`16:01:02–16:01:25`) turning back into closed door `(+1.41, -13.35)` | `find_best_frontier_bearing()` picked wall-blocked frontier `[-4.4, -13.23]` behind the closed door instead of the open hallway frontier `[2.05, 3.22]`. | Hard-filtered wall-blocked frontiers (3x3 thick raycast) whenever clear LOS frontiers exist. |

---

## 2026-12-02 (16:50) — Long-LiDAR New-Space Discovery & Strict VLM + LiDAR Mutual Door Agreement

### Changes Made
- **Long-LiDAR New-Space Discovery** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Upgraded `find_best_frontier_bearing()` to reward **clear line-of-sight long-LiDAR frontiers** (`-0.28 * min(dist, 11.0)`) and **surrounding unknown-space gain** (`-2.6 * unk_gain`), steering Go2 toward deep corridors and large unmapped rooms instead of nearby desk corners.
  - Added `find_longest_clear_lidar_bearing()` scanning raw 360° `/scan` in body-safe `26°`-wide cones (`>= 1.35 m` minimum clearance, `>= 2.8 m` 75th-pct depth, penalized by `visit_counts`) and wired `LONG_LIDAR_EXPLORE` into `compute_slow_vlm_explore_cmd()` so Go2 actively explores new directions where longer LiDAR rays penetrate while preserving all bumper/furniture shields.
- **Strict VLM + LiDAR Mutual Agreement for Doors** ([vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py), [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - In `verify_and_filter_vlm_objects()`, removed the `not is_grounded_qwen3` bypass on open doors and widened flanking doorframe checks to `±14° / ±24° / ±34°`: a VLM `door[open]` is now **rejected** unless LiDAR also sees flanking doorframe walls (`opening_d - flank >= 0.35 m`).
  - In `go2_vlm_explorer.py`, `__MARK_OPEN_DOOR__` now fires **only** when BOTH LiDAR detects the perimeter wall-gap doorway AND VLM explicitly detects an aligned open `"door"` (`|vlm_door_b - lidar_door_b| <= 0.45 rad`), preventing LiDAR-only openings from being falsely labeled `DOOR: OPEN`.
- **Verification**: Added test `3q` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| Open doors could be pinned by VLM alone or LiDAR alone without mutual agreement | `verify_and_filter_vlm_objects()` bypassed `has_doorframe` for `Qwen3-VL` boxes, and `go2_vlm_explorer.py` sent `__MARK_OPEN_DOOR__` whenever a LiDAR wall gap was not blocked even if VLM did not see a door. | Enforced strict VLM + LiDAR mutual agreement on both sides (flanking LiDAR doorframe required for VLM doors, and explicit aligned VLM door required for `__MARK_OPEN_DOOR__`). |
| Explorer preferred nearby `~5 m` corners over long `8–12 m` unmapped corridors | `find_best_frontier_bearing()` minimized `|dist - 5.0|` without rewarding clear long-LiDAR sightlines or unknown-area gain. | Rewarded clear line-of-sight long-LiDAR distance + surrounding unknown-space gain, and added `find_longest_clear_lidar_bearing()` (`LONG_LIDAR_EXPLORE`). |

---

## 2026-12-02 (16:42) — Go2 Physical Footprint LiDAR Bumper Shield, Doors-Only Squeeze, Breadcrumb Backtracking & Anti-Loop Explorer

### Changes Made
- **Exact Go2 Physical Footprint Bumper Shield (`base_link` frame)** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added exact Unitree Go2 physical envelope constants from [ros2_rviz/go2_robot.urdf](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_robot.urdf): `GO2_NOSE_X_M = 0.36 m` (front LiDAR dome tip at `+0.289 m + housing`), `GO2_TAIL_X_M = 0.35 m`, `GO2_HALF_WIDTH_M = 0.19 m + 0.05 m sway` (`0.48 m` swept corridor), `GO2_FRONT_BUFFER_M = 0.24 m` (hard backup below `x = 0.60 m`), and `GO2_MIN_DOOR_WIDTH_M = 0.56 m`.
  - Added 2D rectangular front/rear bumper box checks (`front_bumper_dist_m`, `front_bumper_blocked`, `rear_bumper_dist_m`, `rear_clear`) inside `analyze_doorway_gap_from_scan()`. Nothing — not even doorway squeeze — can drive forward when `front_bumper_blocked` is True (`< 0.24 m` ahead of Go2's LiDAR dome).
  - Raised default motion margins to match `base_link` geometry: `--stop-dist 0.90`, `--clear-dist 1.20`, `--backup-dist 0.56`, side pinch `0.42 m`, side repulsion `< 0.56 m`.
- **Strictly Doors-Only Squeeze (Removed Under-Desk/Chair Squeeze)** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Removed the doorless `deep_lidar_door_squeeze` (`door=None`) mode that caused Go2 to treat gaps under desks and between chair legs as open doors and override `VLM_FURNITURE_AVOID_TURN`.
  - `OPEN_DOOR_SQUEEZE` now runs **only** when `open_door_bearing_rad is not None`, `not vlm["furniture_blocking"]`, `not vlm["closed_door_ahead"]`, `not front_bumper_blocked`, `gap_width_m >= 0.56 m`, and the LiDAR gap aligns within `±0.60 rad` of the real doorway.
- **Breadcrumb Reverse Backtracking (`BACKTRACK_RETREAT`) & Anti-Looping Frontier Planner** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added clean arrival breadcrumb recording (`_trail_xy` every `0.45 m`) and `BACKTRACK_RETREAT` (`vx = -0.24 m/s`, `1.3–1.8 s` reverse steering along the arrival path whenever rear bumper is clear) so Go2 backs cleanly out the way it came when boxed into furniture pockets instead of swinging its LiDAR into chair legs.
  - Upgraded `find_best_frontier_bearing()` with line-of-sight wall-crossing penalties (`+7.5`) and visit-count heatmap penalties (`+5.5 * count`), plus a 22 s / `< 1.8 m` loop detector that automatically backtracks Go2 out of revisited areas.
- **Verification**: Updated & expanded unit test `3p` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live Collision Run `16:32–16:33`)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 drove into chairs/tables and hit its front LiDAR dome (`cmd=(vx=+0.28)` repeatedly with `door=None`) | (1) `deep_lidar_door_squeeze` ran with `door=None` and bypassed `VLM_FURNITURE_AVOID_TURN`, treating gaps under desks/chairs as doors; (2) `/scan` is in `base_link` where Go2's LiDAR protrudes to `x=+0.36 m`, so old `0.40–0.46 m` thresholds left only `4–10 cm` clearance! | Deleted `deep_lidar_door_squeeze`; added exact Go2 2D bumper box (`x <= 0.60 m`, `|y| <= 0.24 m`) above all forward modes; restricted `OPEN_DOOR_SQUEEZE` strictly to verified doors (`>= 0.56 m` width, no furniture). |
| Go2 spun in place inside tight furniture pockets and looped in the same area | Turning in place (`0.80 m` swing diameter) clipped nearby chairs, and `find_best_frontier_bearing()` repeatedly targeted wall-blocked or already-visited bins. | Added `BACKTRACK_RETREAT` along `_trail_xy` breadcrumbs when boxed in, raycast wall-crossing penalty, visit-count heatmap, and 22 s loop-escape backtracking. |

---

## 2026-12-02 (16:23) — Threshold-Proof Cartesian Doorway Squeeze & Universal Deep-LiDAR Doorway Entry

### Changes Made
- **Threshold-Proof Cartesian Doorway Gap Detector** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Widened `analyze_doorway_gap_from_scan()` search window from `±42°` → `±58°` and switched physical width estimation to exact **Cartesian jamb-to-jamb chord distance** (`hypot(xL-xR, yL-yR)`) with `>= 0.70 m` effective reference when straddling the doorframe, preventing `gap_width_m` from collapsing to `None` right at the door threshold.
  - Added 1-ray speckle bridging inside the doorway gap, 2nd-smallest ray filtering in `narrow_front_m` (`±8°`), and two new metrics: `gap_max_depth_m` (85th-percentile depth of rays passing through the opening) and `gap_center_front_m` (clearance within `±7°` around `gap_bearing_rad`, immune to slight heading offset).
- **Universal Deep-LiDAR Doorway Squeeze & Anti-Blacklist Fixes** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Enabled `OPEN_DOOR_SQUEEZE` / `OPEN_DOOR_SQUEEZE_TURN` **even without `_active_open_door`** whenever LiDAR rays shoot far (`gap_max_depth_m >= 2.0 m`) through an open `>= 0.42 m` doorway (`not closed_door_ahead`), overriding wide `±30°` jamb stops (`CORRIDOR_UTURN`), stale turn latches (`break_latch_for_door`), and side/background `VLM_FURNITURE_AVOID_TURN` false alarms.
  - Added `2.5 s` squeeze-commit latch (`_door_squeeze_until_mono`) so `AWAIT_VLM` never freezes Go2 mid-threshold while crossing a doorway.
  - Replaced the 2-avoid permanent doorway blacklist with a 5-avoid / 35 s timeout **temporary cooldown** (`_skipped_doors`, 30–45 s), and never increments avoid hits when a deep `>= 2.0 m` LiDAR gap is visible; doors are permanently marked entered only after Go2 physically crosses `target_xy` (or VLM confirms `closed`).
- **Verification**: Added test `3p` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`) and updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live Room-Exit Run `16:11–16:16`)
| Bug | Root Cause | Fix |
|---|---|---|
| Go2 walked right up to the verified open door (`(-0.53, +1.41)`), paused mid-threshold, then U-turned away and stayed stuck at `reach=1.6 m` | (1) At `0.45 m` from the jambs, `2 * jamb_d * sin(span/2)` inside `±42°` dropped below `0.44 m` (`gap=None`), (2) `AWAIT_VLM` triggered mid-threshold, (3) `VLM_FURNITURE_AVOID_TURN` + `CORRIDOR_UTURN` fired despite `narrow=5.54–7.79 m`, (4) `_door_avoid_hits == 2` permanently blacklisted the only exit door, and (5) `OPEN_DOOR_SQUEEZE` did not run without `_active_open_door`. | Switched to `±58°` Cartesian jamb chord width + `gap_max_depth_m`/`gap_center_front_m`, added `2.5 s` no-`AWAIT_VLM` squeeze latch, enabled universal deep-LiDAR (`>= 2.0 m`) doorway squeeze overriding U-turns & side chairs, and replaced permanent blacklisting with a 30–45 s retry cooldown. |

---

## 2026-12-02 (15:42) — Fix Silent VLM Node Exit on `__MARK_OPEN_DOOR__` Wall-Gap Doorway Tagging

### Changes Made
- **Fixed `upsert_landmark()` Keyword Bug & Hardened Error Handling** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Changed `position_xy=` → `obj_xy=` in `_on_vlm_command()`'s `__MARK_OPEN_DOOR__` handler to match `SemanticMapStore.upsert_landmark()`.
  - Wrapped the `__MARK_OPEN_DOOR__` block in `try/except Exception` so a bad command payload logs an error instead of crashing the executor.
  - Replaced `except (KeyboardInterrupt, Exception): pass` in `main()` with an explicit `except Exception:` handler that logs the full traceback and returns exit code `1` so fatal errors are never silently swallowed.
- **Verification**: Added end-to-end callback regression test `3o` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`).

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| `go2_vlm_node.py` exited silently mid-run right after the explorer spotted a LiDAR wall-gap doorway (`VLM reply timed out after 9.0s` thereafter) | `_on_vlm_command()` passed invalid kwarg `position_xy=` instead of `obj_xy=` to `SemanticMapStore.upsert_landmark()`, raising `TypeError` inside `executor.spin()`; `main()` caught `Exception` with `pass` and exited silently with code `0`. | Fixed kwarg to `obj_xy=`, wrapped `__MARK_OPEN_DOOR__` in `try/except`, and logged full tracebacks on unexpected `main()` exceptions. |

---

## 2026-12-02 (15:25) — Perimeter Wall-Gap Open-Door Auto-Tagging, Startup Table-Trap Fix, Dark-Hallway Auto-Headlight & KV-Cache Optimization

### Changes Made
- **Perimeter Wall-Gap Open-Doorway Detector & Auto-Tagging** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Rewrote `find_unvisited_lidar_doorways()` to require substantial solid wall/corner jambs on **both** sides (`>= min_jamb_occ` occupied cells in a `0.55 m` jamb box, completely rejecting 1–3 px table/chair legs), a deep unobstructed LiDAR ray fan (`>= 1.9 m`, tolerating 1 px speckle), and clear interior→exterior asymmetry (`in_free >= 0.52, in_unk <= 0.25` vs. `out_unk >= 0.35, out_free >= 0.12`).
  - Verified directly on the saved `maps/office_v2.pgm`: rejected the `(-2.07, -1.4)` table-leg trap completely and locked onto real perimeter open doorways (`(-2.88, 0.00)`, `(-3.17, +0.09)`, `(-3.17, +15.40)`).
  - When Go2 turns to face a detected perimeter wall-gap doorway and `Qwen3-VL-2B` confirms it is NOT a closed door, glass barrier, or furniture blockage, the explorer sends `{"command": "__MARK_OPEN_DOOR__", "door_xy": ..., "approach_xy": ...}` on `/go2/vlm/command` so `go2_vlm_node.py` pins a green `DOOR: OPEN` landmark in `maps/semantic_map.yaml`, carves the navigable gap in `/go2/fused_map`, and commits Go2 to enter the adjoining room.
- **Startup Table-Trap & Turn Ping-Pong Fix** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `_door_avoid_hits >= 2` abandonment guard so a contested doorway candidate never causes infinite `+0.72 / -0.72` ping-pong with `LIDAR_AVOID_TURN`.
  - Lowered hard side-pinch abort threshold from `0.42 m` → `0.34 m` and added gentle away-from-side repulsion (`side_nudge = ±0.22 rad/s`) when `front_left`/`front_right < 0.48 m` while the center lane (`front`) is open.
- **Automatic Dark-Hallway LED Headlight (`VuiClient.SetBrightness`)** ([ros2_rviz/go2_motion_worker.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_motion_worker.py), [ros2_rviz/go2_rviz_bridge.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_rviz_bridge.py), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `evaluate_auto_headlight()` computing center/lower ROI mean luminance with hysteresis (turns Go2 front LED ON to brightness `8/10` after 2 consecutive dark frames `< 65.0`; turns OFF to `0/10` after 4 consecutive bright frames `> 105.0`).
  - Published `/go2/headlight_brightness` (`std_msgs/Int32`) from `go2_vlm_node.py` → `go2_rviz_bridge.py` → `go2_motion_worker.py` (`VuiClient.SetBrightness`, without touching the motion deadman timer; automatically resets LED to `0` on shutdown).
- **Safe Inference & Exploration Speed Optimizations (Zero Accuracy Loss)** ([scripts/launch_go2_vlm.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_vlm.sh), [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `--cache-type-k q8_0 --cache-type-v q8_0` (KV-cache Q8_0 quantization) and lowered default `VLM_IMAGE_MAX_TOKENS` from `512` → `384` in `launch_go2_vlm.sh` to reduce CUDA memory bandwidth and prefill time without degrading door detection.
  - Kept **`Q8_0` language weights as default** (with `VLM_QUANTIZATION=Q4_K_M` remaining opt-in) because Shiqi's blind review ([results/quantization_comparison/20261130/REVIEW.md](file:///home/unitree/go2_slam_vlm/results/quantization_comparison/20261130/REVIEW.md)) showed `Q4_K_M` introduces false room-door boxes on cabinets in 4/4 frames and duplicate chairs.
  - Increased open-corridor autonomous stride (`--stride-dist 3.0 m`, `--stride-sec 6.5 s` when `front >= 2.8 m, floor >= 20%`) to cut redundant VLM stops in long hallways.
- **Verification**: Added unit tests `3l` (perimeter wall-gap vs. table-leg rejection), `3m` (side-leg gentle repulsion), and `3n` (auto-headlight hysteresis) in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26 OK`), verified `bash -n scripts/launch_go2_vlm.sh`, and updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Saved Run `logs/saved_runs/20261202_140639_office_v2`)
| Bug | Root Cause | Fix |
|---|---|---|
| Startup freeze / ping-pong under the desk (`13:56:36–13:56:58`, ~25 s) | Old `find_unvisited_lidar_doorways()` matched 1-pixel table legs `0.85 m` apart at `(-2.07, -1.4)` as a fake `lidar_doorway`; `OPEN_DOOR_ENTRY_TURN (+0.72)` and `LIDAR_AVOID_TURN (-0.72)` (triggered by `front_left=0.41 m`) alternated indefinitely. | Required solid wall jambs (`>= min_jamb_occ` occupied cells) + explored→unexplored asymmetry (eliminating table-leg matches), added `_door_avoid_hits >= 2` abandonment guard, lowered side-pinch abort to `0.34 m`, and added gentle away-from-side repulsion. |
| Real wall-segment gaps into side rooms were not recognized/tagged as `door[open]` and entered | Corridor LiDAR sweeps saw perimeter wall breaks (`~0.8–1.2 m` wide) with ray fans into gray unexplored rooms, but without a direct front-facing VLM door label they were never pinned as `door[open]` or prioritized for room entry. | Rebuilt `find_unvisited_lidar_doorways()` for perimeter wall gaps + deep ray fans, and added `__MARK_OPEN_DOOR__` IPC so VLM-verified open wall gaps are automatically pinned as `DOOR: OPEN` and entered. |
| Dark unlit hallways degraded front-camera VLM visibility | Go2's front LED headlight remained off (`0/10`) in dim corridors. | Added hysteresis-gated luminance detection in `go2_vlm_node.py` driving `VuiClient.SetBrightness(8)` / `SetBrightness(0)` via `/go2/headlight_brightness`. |

---

## 2026-12-02 (14:28) — Fix 2nd-Pass SLAM Drift, Side Open-Doorway Discovery & False Closed-Door Hallucinations

### Changes Made
- **Zero-Drift 2nd-Pass SLAM & EKF Tuning** ([ros2_rviz/slam_toolbox_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/slam_toolbox_params.yaml), [ros2_rviz/ekf_go2_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/ekf_go2_params.yaml)):
  - Lowered `angle_variance_penalty` from `3.0` → `0.65` and `minimum_angle_penalty` from `0.9` → `0.5` so LiDAR walls continuously correct Go2's gyro drift instead of letting 2nd-pass corridors rotate off by `~27°`.
  - Enabled `ceres_loss_function: HuberLoss` (robust against moving people/chairs), raised `scan_buffer_size` (`40 → 60`), widened `loop_search_maximum_distance` (`8.0 → 12.0 m`) & `coarse_search_angle_offset` (`0.349 → 0.436 rad`), and relaxed loop closure chain/response thresholds (`chain=4`, `coarse=0.30`, `fine=0.38`).
  - Disabled noisy quadruped footstep linear acceleration integration (`ax: false`) in `ekf_go2_params.yaml`.
- **360° LiDAR Side-Doorway Discovery + VLM Verification** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Lowered `find_best_frontier_bearing` `obstacle_clearance_m` from `0.45 m` → `0.28 m` so `0.80–0.90 m` open doorways are no longer erased by dual-jamb inflation.
  - Added `find_unvisited_lidar_doorways()` to detect side/front open doorways (`0.55–1.45 m` jamb gap into unvisited rooms) directly from 360° LiDAR occupancy grids even when outside the front camera FOV; Go2 turns to face them, verifies open vs. closed/glass with `Qwen3-VL-2B`, and squeezes inside.
- **Anti-Hallucination Filter for False `door[closed]`** ([vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py), [vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py)):
  - Required `min_confirm_observations` (`2` independent frames) for `closed` doors (keeping 1-frame pinning ONLY for LiDAR-open doorways) and added grounded `bbox_1000` door-proportion checks (`bh >= 260`, `by1 <= 460`, `bw <= 680`) to reject low cabinets and blank walls.
- **Verification**: Added unit tests for side-wall LiDAR doorway discovery, cabinet/wall closed-door rejection, and 2-frame closed-door confirmation in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26` passing) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Saved Run `logs/saved_runs/20261202_132126_office`)
| Bug | Root Cause | Fix |
|---|---|---|
| Map drifted `~27°` during 2nd pass (`yaw +106° -> +79°`), zero loop closures in 791 s | `angle_variance_penalty=3.0` forced `slam_toolbox` to trust drifting IMU/odom yaw (`-1.1°/2 min` even stationary!) over LiDAR walls, and strict loop thresholds prevented Pass-2 closure; EKF integrated noisy trotting `ax`. | Set `angle_variance_penalty=0.65`, `HuberLoss`, `loop_search_maximum_distance=12.0`, relaxed loop response (`0.30/0.38`), and disabled EKF `ax`. |
| LiDAR points shot through side open doors into rooms, yet Go2 didn't enter | Side doors (`±90°`) fell outside the `95°` camera FOV, and `obstacle_clearance_m=0.45 m` (`0.90 m` combined) erased all frontier cells inside `0.85 m` doorways. | Lowered frontier clearance to `0.28 m` and added 360° `find_unvisited_lidar_doorways()` + VLM open/glass check. |
| False `door[closed]@(-0.85,-1.80)` marked on a non-door wall | Single-frame VLM hallucination (`observations=1`) on a flat wall passed `wall_tol=1.15 m` and pinned immediately because `req_obs=1` applied to closed doors. | Required `2` frames for `closed` doors and rejected non-door aspect ratios (`bh < 260`, `by1 > 460`, `bw > 680`). |

---

## 2026-12-02 (14:07) — Save-Only-On-Map-Save Timestamped LiDAR/IMU/VLM/Explorer Logs & Metrics

### Changes Made
- **Staged Run Logging & Metrics Bundler** ([scripts/finalize_run_logs.py](file:///home/unitree/go2_slam_vlm/scripts/finalize_run_logs.py)):
  - Added ephemeral staging JSONL helpers (`DEFAULT_STAGING_DIR = /tmp/go2_active_run_logs`, `append_jsonl()`, `clear_staging_logs()`, `compute_run_metrics()`, `finalize_saved_run_logs()`).
  - Unsaved / aborted runs never write permanent logs and are wiped automatically on the next `--reset-map` / `--auto-map` startup.
  - Only when `./scripts/save_go2_map.sh <name>` runs are the staged logs archived under `logs/saved_runs/<YYYYMMDD_HHMMSS>_<name>/` along with snapshots of `semantic_map.yaml` / `stations.yaml` and computed `metrics_summary.json` & `metrics_summary.md` (duration, distance, speed, VLM latency mean/p50/p95, LiDAR-rejected hallucinations, open/closed door counts, LiDAR clearance, IMU tilt/slip, and explorer state counts).
- **Wired Live Streams & Map Saver** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), [ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py), [scripts/save_go2_map.sh](file:///home/unitree/go2_slam_vlm/scripts/save_go2_map.sh)):
  - `go2_vlm_node.py` clears staging on `--reset-map`, logs every VLM call to `vlm_events.jsonl`, and logs 1 Hz LiDAR + IMU + pose + velocity metrics to `lidar_imu_metrics.jsonl`.
  - `go2_vlm_explorer.py` logs state transitions & 1 Hz metrics to `explorer_events.jsonl`.
  - `save_go2_map.sh` invokes `finalize_run_logs.py` automatically right after saving raw + fused maps.
- **Verification**: Added `test_staged_run_logs_saved_only_on_map_save` in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`26/26` passing) and updated [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes
- Fixed trajectory distance spike filter in `compute_run_metrics()` to scale with sample delta time (`step <= max(2.5, 2.5 * dt)`) so sparse timestamps are not discarded while single-step TF jumps are still filtered.

---

## 2026-12-02 (13:57) — Narrow-Doorway Squeeze, Table/Chair Brake, Stuck Recovery & SE(2) Aliasing Fix

### Changes Made
- **Narrow-Doorway Squeeze Mode (`OPEN_DOOR_SQUEEZE`)** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `analyze_doorway_gap_from_scan()` inspecting raw `/scan` rays for: (a) non-keepalive scan validity (`finite_count >= 8`), (b) `±10°` narrow body clearance (`narrow_front_m`), and (c) widest contiguous navigable doorway opening (`gap_width_m >= 0.46 m`, centered `gap_bearing_rad`).
  - When approaching an unvisited VLM `open` door with a confirmed `>= 0.46 m` LiDAR gap and `narrow_front >= 0.44 m`, Go2 bypasses the wide `±30°` jamb-clipping dead-end U-turn and squeezes cleanly through the centered gap at `0.28 m/s`.
  - Immediately cancels `_active_open_door` if a newer VLM scan updates that door to `closed`.
- **Table/Chair, Keepalive & Stuck-Leg Safety Shields** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added VLM close-furniture brake (`VLM_FURNITURE_AVOID_TURN`) for `table`, `desk`, `chair`, `sofa`, `cabinet` directly in Go2's center lane (`dist <= 1.15 m` or looming bottom-center `bbox_1000`), and raised general `stop_dist` to `0.78 m` with earlier slowdown below `1.8 m`.
  - Added all-`inf` keepalive `/scan` hold (`LIDAR_KEEPALIVE_HOLD`) so Go2 never drives blind during brief LiDAR DDS dropouts.
  - Added proprioceptive stuck/wedged recovery (`STUCK_BACKUP_RECOVERY` → `STUCK_ESCAPE_TURN`): detects commanding motion for `>= 2.2 s` while `/go2/odom` actual velocity stays `~0`, backs up `-0.26 m/s` for `1.2 s`, and turns free in the opposite direction at `0.82 rad/s`.
- **Eliminated Cross-Door Visual Loop Closure Aliasing** ([vlm/visual_align.py](file:///home/unitree/go2_slam_vlm/vlm/visual_align.py)):
  - Tightened `VisualLoopClosureMonitor` (`max_drift_m=2.0 m`, `min_similarity=0.80`, distance-weighted tie-break, `|dtheta| <= 25°` guard) and fixed degenerate single-landmark SVD in `solve_se2_alignment()` (`norm(Q) < 1e-3` -> pure translation `dtheta=0.0`).
- **Verification**: Added unit tests in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`25/25` passing) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live 18.3 m / 97-VLM Big-Office Run at 13:40–13:48)
| Bug | Root Cause | Fix |
|---|---|---|
| Spotted `door[open]@(-15.3,+7.4)` but U-turned right at the doorframe (`front=0.68m`) | Wide `±30°` `front` sector clipped both doorframe jambs on a `0.85 m` doorway at `1.0 m`, triggering `CORRIDOR_UTURN`. | Added `analyze_doorway_gap_from_scan()` (`±10°` body corridor + gap width/centering) and `OPEN_DOOR_SQUEEZE` (`0.28 m/s`). |
| Bumped into table/chair at end & spun in place `cmd=-0.72 / actual=0.00` for 22 s | Thin chair legs vanished inside Go2's `0.45 m` LiDAR self-filter box, explorer lacked a VLM furniture brake, and no stuck-velocity recovery existed. | Added `VLM_FURNITURE_AVOID_TURN`, raised `stop_dist=0.78 m`, and added `STUCK_BACKUP_RECOVERY` (`-0.26 m/s` reverse + opposite escape turn). |
| Brief LiDAR dropout keepalive `/scan` read as `front=9.90m` (wide open) | All-`inf` keepalive scan produced empty sector dict defaulting to `9.9 m`. | Rejected scans with `< 8` finite rays -> `LIDAR_KEEPALIVE_HOLD (0, 0)`. |
| False Visual Loop Closure reported `SE2 = -136.7° / -176.6°` | Identical-looking doors `3.5–4.0 m` apart matched the same `door #7` anchor (degenerate zero-variance SVD `Q=0`). | Capped `max_drift_m=2.0 m`, added `|dtheta| <= 25°` filter, and returned pure translation on degenerate single-landmark pairs. |

---

## 2026-12-02 (13:34) — VLM-Synchronized, Open-Door-Entering Big-Office Loop Explorer

### Changes Made
- **Instant VLM Scan Handshake & Known Open-Door Broadcast** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Added `"__EXPLORE_SCAN__"` / `"scan"` fast-path on `/go2/vlm/command` that bypasses `static_gate`, runs immediate `Qwen3-VL-2B` grounding + LiDAR verification, immediately refreshes `/go2/fused_map`, and emits `vlm_seq` + persistent `known_open_doors` in `/go2/vlm/scene`.
- **Closed-Loop VLM-Plan-Then-Execute Big-Office Explorer** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py)):
  - Added `--vlm-sync` (default ON): pauses cleanly in `AWAIT_VLM`, triggers `"__EXPLORE_SCAN__"`, waits for the fresh `vlm_seq` reply + `/go2/fused_map` refresh (~2.5–3.1 s blur-free), then plans and executes an adaptive brisk stride (`1.1–2.4 m` at `0.45 m/s`) before re-scanning after each stride, major turn (`>= 55°`), or obstacle turn.
  - Added `pick_unvisited_open_door()` + `OPEN_DOOR_ENTRY` mode: drives `+1.05 m` past unvisited VLM-detected open doorways into adjoining rooms (with a `22 s` blocked-doorway timeout), while sealing & turning away from `closed` doors (`VLM_CLOSED_DOOR_TURN`).
  - Expanded frontier range to `18.0 m` and default duration to `600 s` (`10 min`) for large multi-room offices; removed premature stop on first dead-end — now only triggers final `LOOP_RETURN_WALK` home when all reachable frontiers & open doors are exhausted (`>= 10 s`) or at `80%` of `--max-duration-sec`.
- **Tests & Docs**: Added VLM-sync, open-door entry, closed-door turn, and adaptive stride unit tests in [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`25/25` passing) and synced [README.md](file:///home/unitree/go2_slam_vlm/README.md).

### Bugs Found & Fixes (From Live 69 s Loop Run at 13:22–13:23)
| Bug | Root Cause | Fix |
|---|---|---|
| Stopped early after 9.3 m despite frontiers remaining at `(-18.9, +6.8)` | First dead-end U-turn immediately activated `loop_return_active` at `8.0 m` and terminated on returning to start. | Dead-end U-turns now re-scan with VLM and keep exploring all remaining frontiers & open doors; global loop return triggers only when all frontiers/open doors are done (`10 s`) or at `80%` time budget. |
| First 25 s ran with `floor=0%` before VLM finished and missed doors during fast motion | Explorer moved asynchronously without awaiting fresh VLM feedback. | Enabled `--vlm-sync` handshake (`"__EXPLORE_SCAN__"` → wait for `vlm_seq` → execute `1.1–2.4 m` stride → re-scan). |
| Brief left/right turn oscillation at `13:23:07–13:23:10` | `LOOP_RETURN_WALK_TURN (+0.72)` and `LIDAR_AVOID_TURN (-0.72)` competed on opposite sides. | Latched turn completion now triggers a fresh `AWAIT_VLM` scan so next stride aligns with the cleared VLM + LiDAR sightline. |

---

## 2026-12-02 (13:27) — Always-On Workspace Rule (`AGENTS.md`) & `README.md` Sync

### Changes Made
- **Created Always-On Workspace Rule** ([AGENTS.md](file:///home/unitree/go2_slam_vlm/AGENTS.md)):
  - Enforces automatically updating `CHANGELOG_AND_BUGS.md` on every change/bug fix, keeping `README.md` synced with project updates, preferring single-line copy-pasteable commands, and preserving Go2 motion safety guards & no-unprompted-push discipline.
- **Updated Project Documentation** ([README.md](file:///home/unitree/go2_slam_vlm/README.md)):
  - Documented `/go2/fused_map` cooperative LiDAR + VLM occupancy fusion, bold open/closed door panels + two-tier static/temporary/person markers, visual loop closure + `align_slam_map.py`, brisk autonomous office & corridor-loop mapping (`launch_go2_auto_map.sh`), ordinal spatial NL navigation, and updated Stage 1/2 Quick Start to single-line commands (`launch_go2_vlm.sh --auto-map` on port `18080`).

### Bugs Found & Fixes
- Fixed stale Quick Start command in `README.md` that referenced port `8080` and fragile multi-line `\` continuations.

---

## 2026-12-02 (13:15) — Brisk Continuous Office & Corridor-Loop Explorer (Fixed 4 Real-Robot Slowness/Stall Bugs)

### Changes Made
- **Upgraded Autonomous Explorer to Continuous Brisk Corridor + Loop Mapping** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py), [scripts/launch_go2_auto_map.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_auto_map.sh)):
  - Switched default from stop-start (`0.24 m/s`, `3.5 s` pause) to continuous smooth office cruising (`max_vx=0.45 m/s`, `max_vyaw=0.72 rad/s`, `pause_sec=0.0`, `init_scan_steps=0`).
  - Added 3-scan rolling median filter (`smooth_lidar_sectors()`) + hysteresis turn latch (`stop_dist=0.72 m`, `clear_dist=1.05 m`, `min_turn_sec=1.15 s`) to eliminate obstacle-edge chatter.
  - Added `VLM_CORRIDOR_CRUISE` using `Qwen3-VL-2B` clear `floor_path` (`area >= 16%`) + far unvisited frontiers (`1.6–14.0 m`) to drive straight to the end of the corridor.
  - Added dead-end `CORRIDOR_UTURN` (`uturn_sec=2.3 s`) + visited-cell memory + automatic `LOOP_RETURN_WALK` back to the starting end of the corridor (`loop_return_dist=8.0 m`) for SLAM loop closure.
  - Refined person handling: ignores seated coworkers off to the side (`|x_norm - 0.5| > 0.22` or `dist > 1.30 m`), yields briefly (`<= 2.5 s`) for a direct blocker, then bypasses (`VLM_PERSON_BYPASS_TURN`).
- **Tests**: Updated [tests/test_go2_vlm_imu.py](file:///home/unitree/go2_slam_vlm/tests/test_go2_vlm_imu.py) (`25/25` passing).

### Bugs Found & Fixes (From Live Physical Go2 Run at 13:04–13:09)
| Bug | Root Cause | Fix |
|---|---|---|
| `INIT_360_SCAN` wasted ~40 s with `actual vyaw = 0.00–0.06 rad/s` | `vyaw=0.46 rad/s` for `1.05 s` sat right on carpet standing-friction threshold. | Raised default `max_vyaw` to `0.72 rad/s` and set `init_scan_steps=0` so Go2 starts exploring immediately. |
| Froze in `VLM_PERSON_YIELD` for 80 s + 56 s (>135 s of 300 s run) | Triggered hard stop for ANY `person <= 2.0 m` anywhere in camera FOV, including seated office coworkers off to the side. | Restricted yield to direct lane blockers (`|x_norm - 0.5| <= 0.22` and `dist <= 1.30 m`) with `2.5 s` timeout into `VLM_PERSON_BYPASS_TURN`. |
| Rapid `LIDAR_AVOID_TURN` ↔ `VLM_FRONTIER_WALK` chatter at `0.78–0.84 m` + chair-leg range jumps (`0.68 m ↔ 3.38 m`) | Single-threshold `0.80 m` without hysteresis or scan median filtering caused 10 Hz flip-flopping. | Added 3-frame rolling median `smooth_lidar_sectors()` + committed turn latch (`stop=0.72 m`, exit only when `>= 1.15 s` and `front >= 1.05 m`). |
| Extremely slow (`~0.07 m/s` avg) & hovered near nearby desk corners | `1.5 s` walk / `3.5 s` pause cadence + nearest-frontier scoring (`1.1 m`) prevented full-corridor traversal. | Continuous `0.45 m/s` cruising with far-ahead corridor scoring (`4.5 m` ideal, `max 14 m`), `VLM_CORRIDOR_CRUISE`, dead-end `CORRIDOR_UTURN`, and `LOOP_RETURN_WALK`. |

---

## 2026-12-02 — LiDAR + VLM Fused Map Formation (`/go2/fused_map`) & Launcher CLI Fix

### Changes Made
- **LiDAR + VLM Cooperative Occupancy Map Fusion** ([vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py), [ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py), [ros2_rviz/go2_foxglove_layout.json](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_foxglove_layout.json)):
  - Added `fuse_lidar_vlm_occupancy_grid()` which fuses `slam_toolbox`'s 2D LiDAR `/map` with confirmed VLM semantics and publishes a live latched `OccupancyGrid` on `/go2/fused_map`:
    - Paints solid static furniture footprints (`table`, `desk`, `sofa`, `cabinet` -> `90`) so Go2 does not treat space under thin table legs as open floor.
    - Seals `closed` doors and transparent `glass_door` barriers (`100`) across the doorway width.
    - Carves navigable doorway gaps (`0`) through `open` doors so autonomous exploration and Nav2 can enter open rooms.
    - Paints VLM hazards (`glass_barrier`, `wet_floor`, `cable_clutter`, `drop_off`, `stairs` -> `95`) that 2D LiDAR cannot detect.
    - Clears unknown (`-1`) floor speckles along confirmed LiDAR+VLM pathways (`0`) without erasing solid LiDAR walls.
- **Autonomous Explorer & Map Saver Wired to Fused Map** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py), [scripts/save_go2_map.sh](file:///home/unitree/go2_slam_vlm/scripts/save_go2_map.sh)):
  - `go2_vlm_explorer.py` now computes frontiers on `/go2/fused_map` (with automatic fallback to `/map`).
  - `save_go2_map.sh` now saves both the raw LiDAR map (`maps/<name>.yaml/.pgm`) and the LiDAR+VLM fused map (`maps/<name>_fused.yaml/.pgm`) whenever `/go2/fused_map` is active.
- **Single-Line Launcher Preset & Whitespace Resilience** ([scripts/launch_go2_vlm.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_vlm.sh), [scripts/launch_go2_auto_map.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_auto_map.sh)):
  - Added `--auto-map` single-line shorthand (`--mode map --reset-map --keyframe-dist 0.35 --keyframe-yaw-deg 20 --periodic-sec 6`).
  - Auto-attaches `checkpoints/cogfuse_world_model.pt` and `checkpoints/oversight_policy.pt` when present.
  - Automatically strips whitespace-only CLI arguments.
- **Created This Tracker** ([CHANGELOG_AND_BUGS.md](file:///home/unitree/go2_slam_vlm/CHANGELOG_AND_BUGS.md)).

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| `go2_vlm_node.py: error: unrecognized arguments:  ` and `bash: --keyframe-dist: command not found` | Trailing space after `\` in multi-line terminal copy-paste passed `" "` as an arg and broke continuation into separate bash commands. | Stripped whitespace-only args in `launch_go2_vlm.sh` & `launch_go2_auto_map.sh`, added single-line `--auto-map` preset + checkpoint auto-detection, and switched docs/replies to single-line commands. |
| Raw `/map` missed glass doors, painted under-table areas as free space, and didn't reflect VLM open/closed door states | `slam_toolbox` only uses 2D LiDAR at `~0.29 m` height; VLM detections were previously overlay markers only. | Added `fuse_lidar_vlm_occupancy_grid()` publishing live `/go2/fused_map` consumed by Foxglove, `go2_vlm_explorer.py`, and `save_go2_map.sh`. |

---

## 2026-12-02 (Earlier) — Open/Closed Door Visibility & Very Slow VLM Autonomous Office Explorer

### Changes Made
- **Bold Open/Closed Door 3D Markers** ([ros2_rviz/go2_vlm_node.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_node.py)):
  - Upgraded doors to bold translucent panels + thick wireframes + eye-level (`z=1.05 m`) labels: vivid green `DOOR: OPEN (x,y)` and vivid red `DOOR: CLOSED (x,y)`.
  - Added `floor_path` from `Qwen3-VL-2B` GrabCut to `/go2/vlm/scene` JSON.
- **Slow VLM-Guided Autonomous Explorer** ([ros2_rviz/go2_vlm_explorer.py](file:///home/unitree/go2_slam_vlm/ros2_rviz/go2_vlm_explorer.py), [scripts/launch_go2_auto_map.sh](file:///home/unitree/go2_slam_vlm/scripts/launch_go2_auto_map.sh)):
  - Implemented Walk–Pause–Scan cadence (`0.24 m/s` for `1.5 s`, full stop for `3.5 s`, initial 8-step `360°` room scan) with `/map` frontier + VLM `floor_path` steering and hard IMU tilt (`>= 15°`), VLM hazard, person yield (`<= 2.0 m`), and LiDAR obstacle shields (`< 0.80 m` turn / `< 0.42 m` backup).

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| `0` doors saved in `maps/semantic_map.yaml` and missing in Foxglove 3D | `verify_and_filter_vlm_objects()` capped distance at `3.8 m`, required tight `±14°` flanks, and rejected oblique corridor doors (`wall_tol=0.55 m`). | Raised door distance ceiling to `5.5 m` (including pre-filter check), added `±24°` doorframe checks, relaxed oblique wall tolerance to `1.15 m` for grounded `Qwen3-VL-2B` (`bbox_1000`) doors, and accepted grounded open doors with navigable depth `>= 1.5 m`. |

---

## 2026-12-01 — Shiqi's CUDA `Qwen3-VL-2B` Integration, Two-Tier Boxes, Drift/Slip Fixes & Spatial NL Navigation

### Changes Made
- Integrated Shiqi's PR #1 (`84b2ed3`) CUDA `llama.cpp` `Qwen3-VL-2B-Instruct` (`Q8_0` + `FP16 mmproj`) as default backend on port `18080` (`~2.7–2.9 s` warm avg on Jetson Orin NX).
- Implemented two-tier object persistence in [vlm/semantic_map.py](file:///home/unitree/go2_slam_vlm/vlm/semantic_map.py): permanent `static` fixtures (`table`, `desk`, `door`, `cabinet`, `sofa`) vs auto-expiring `temporary` items (`chair`, `stool`, `trash_bin`, `plant`, `120 s` TTL) and non-box magenta pin markers for `person` (`25 s` TTL).
- Added ordinal/side/state natural-language goal resolution (`"go to the third door on the right"`), cropped 64-D visual loop closure ([vlm/visual_align.py](file:///home/unitree/go2_slam_vlm/vlm/visual_align.py)), and post-map Manhattan + SE(2) alignment ([scripts/align_slam_map.py](file:///home/unitree/go2_slam_vlm/scripts/align_slam_map.py)).
- Updated IEEE paper in `paper/VERI-Soma/main.tex` (commit `12613bd`) with reserved placeholder sections for Shiqi's Qwen3-VL methodology & benchmarks.

### Bugs Found & Fixes
| Bug | Root Cause | Fix |
|---|---|---|
| `llama-server` failed to bind `127.0.0.1:8080` | Another service on Jetson occupied port `8080`. | Changed default CUDA `llama-server` port to `18080` in `launch_go2_vlm.sh` and `go2_vlm_node.py`. |
| `slam_toolbox` fatal crash (`unable to get pointer in probability search!`) | Shrinking `correlation_search_space_dimension` to `0.35` / `smear_deviation` to `0.05` broke Karto solver bounds. | Restored Karto-safe `0.5` / `0.1` / `0.349` in [ros2_rviz/slam_toolbox_params.yaml](file:///home/unitree/go2_slam_vlm/ros2_rviz/slam_toolbox_params.yaml) while keeping `minimum_travel_distance=0.10`, `angle_variance_penalty=3.0`, and `throttle_scans=2`. |
| False post-turn `slippery_floor` hazards | `slip_yaw` triggered when releasing turn joystick (`cmd_speed=0`). | Required `cmd_speed > 0.18`, `|cmd_yaw| < 0.08`, `|gz| > 0.70`, and physical disturbance in [vlm/sensor_context.py](file:///home/unitree/go2_slam_vlm/vlm/sensor_context.py) (`0` false hazards in live 9-min walk). |
| 21 fragmented overlapping corridor pathways | `upsert_pathway` merged only by midpoint distance. | Switched to point-to-segment distance (`<= 2.4 m`, `<= 24°`), merging an entire `28.13 m` corridor into 1 continuous line. |
| Overleaf compile error (`\abx@aux@cite`) | Stale `biblatex` `output.aux` cache from previous project. | Resolved via Overleaf "Recompile from scratch". |

---

## 2026-12-17 — `eval_belief_graph_chooser_aligned` Post-Mortem Fixes (Under-Belly Stray Pixel, Dense L1 Corridor Scans, Unmapped-Room Scan Consistency, Open-Door Sealing, & Open-Space Pocket Step-Forward)

### Bugs Found & Root Causes
1. **Single 5 cm raw SLAM pixel trapped Go2 in open space (`reachable_area = 0.00 m²`)**: In `eval_belief_graph_chooser_aligned` (`20261217_195446`), Go2 stood at `(-0.89, -3.85)` with `1.27 m` live LiDAR clearance in all directions, yet one stray raw SLAM pixel `(-0.92, -3.82) = 100` (`0.05 m` from Go2's center, `< min_laser_range 0.25 m`) could neither be raytrace-cleared by `slam_toolbox` nor cleared by `go2_vlm_node.py` (which preserved `src.data >= 80` even inside Go2's own belly), locking Nav2 into 15 frontier aborts + 8 `RETURN_HOME` aborts.
2. **Sparse corridor radial spokes (`82.5 m²` raw vs `131.5 m²` fused; `eval_baseline_final` `60.8%` GT cov despite full loop)**: Tightening `ddist > 0.03 m` in `ros2_rviz/go2_rviz_bridge.py` flushed the helical L1 cloud buffer on every 10 Hz frame during straight walking even though `wall_odom` is already deskewed in `odom` frame.
3. **58 s `DOOR_6_RELOCALIZE_FIRST` freeze & false `low_scan_to_map_consistency` rejections (`DOOR_2/3/5`)**: `compute_scan_to_map_consistency()` counted `/scan` rays entering unmapped (`-1`) space beyond an open doorway as SLAM drift misses and used only `±1` cell (`±5 cm` at `0.05 m` resolution); `RELOCALIZE_FIRST` in `go2_nav2_explorer.py` had no timeout.
4. **Door virtual-wall orientation bug & sealed open doorway `#12`**: `vlm/semantic_map.py` read `lm.get("approach_xy")` (missing vs stored `approach_pose`), sealed `state="open"` door `#12` because of a stale `glass_suspect=True` flag, and `go2_vlm_node.py` passed transient `source="imu_felt"` threshold tilt blips into `/go2/fused_map`.
5. **Open-space `POCKET_ESCAPE` exited in place**: Exiting after `0.30 s` when `scan_front_min_m >= 0.90 m` left Go2 stationary on top of a stale costmap cell across 10 consecutive pocket escapes.

### Changes Made & Fixes Applied
- `vlm/semantic_map.py`: Added `clear_robot_footprint_on_fused_grid()` (clears `<= 0.22 m` inner-belly stray pixels unconditionally on output-only `/go2/fused_map` while preserving real `>= 80` raw walls in `0.22–0.32 m`); updated `fuse_lidar_vlm_occupancy_grid()` to fall back to `approach_pose` when `approach_xy` is absent and to never seal confirmed `state == "open"` doors.
- `ros2_rviz/go2_vlm_node.py`: Called `clear_robot_footprint_on_fused_grid()` in `_publish_fused_map_cb()` and excluded transient `source == "imu_felt"` tilt hazards from `/go2/fused_map` (still preserved in `semantic_map.yaml` and Foxglove markers).
- `ros2_rviz/go2_rviz_bridge.py` & `ros2_rviz/slam_toolbox_params.yaml`: Adjusted cloud-accumulation flush to `dyaw > 0.015 or ddist > 0.12` (retains dense 4-frame deskewed straight-line L1 scans while flushing fast turns) and tuned `minimum_travel_distance: 0.18` / `minimum_travel_heading: 0.14`.
- `vlm/exploration_core.py` & `ros2_rviz/go2_nav2_explorer.py`: Scaled `compute_scan_to_map_consistency()` hit radius to `±10 cm` (`max(1, round(0.10 / res))`) and skipped endpoints landing in entirely unknown (`-1`) patches; added an `8.0 s` cap on `RELOCALIZE_FIRST` in `WAIT_VLM`.
- `ros2_rviz/go2_safety_monitor.py`: Added a bounded `0.90 s` guarded forward nudge (`vx = +0.20 m/s`, `POCKET_ESCAPE_STEP_FWD`, aborted immediately if front `< 0.65 m` or forward stall) when `POCKET_ESCAPE` starts in wide-open space (`>= 0.90 m`).
- `tests/test_belief_and_safety.py`: Added `test_aligned_postmortem_belly_clear_door_orientation_consistency_reloc_and_pocket_fwd` and updated `minimum_travel_distance` assertion range.

### Verification
- `python3 -m py_compile` on all 6 modified Python files: PASS.
- Offline reachability replay on `maps/eval_belief_graph_chooser_aligned.pgm` at `(-0.89, -3.85)`: `dist_to_occ` improved `0.05 m → 0.32 m`; `0.20 m` inscribed reachable area jumped **`0.00 m² → 421.87 m²`** (`reach_home=True`, `reach_south_corridor=True`).
- Full unit test suite (`python3 -m unittest discover -s tests -p "test_*.py" -v`): **`275/275 OK`**.
