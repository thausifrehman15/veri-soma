"""Unit tests for Phases 1-4: Exploration Core, Fused Map Cleanup, Standalone Safety Monitor,
Bayesian Belief State, Cross-Modal Disagreement Reasoner, and Goals-Only Belief Explorer.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_corridor_grid(unknown_right: bool = True, unknown_left: bool = False):
    w, h, res = 80, 40, 0.1
    orig = (0.0, 0.0)
    grid = np.zeros((h, w), dtype=np.int8)
    grid[0:2, :] = 100
    grid[h - 2 : h, :] = 100
    if unknown_right:
        grid[2 : h - 2, 48:w] = -1
    if unknown_left:
        grid[2 : h - 2, 0:18] = -1
    return grid.ravel().tolist(), w, h, res, orig


class TestPhase1ArchiveAndFusedMap(unittest.TestCase):
    def test_legacy_archived_and_exploration_core_exports(self) -> None:
        self.assertFalse((REPO_ROOT / "ros2_rviz" / "go2_vlm_explorer.py").exists())
        self.assertTrue((REPO_ROOT / "legacy" / "go2_vlm_explorer.py").exists())
        self.assertTrue((REPO_ROOT / "vlm" / "exploration_core.py").exists())
        from vlm.exploration_core import (
            DeferredDoorQueue,
            DoorVerifyController,
            FrontierBlacklist,
            LidarOpeningTracker,
            find_candidate_frontiers,
        )
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True, unknown_left=True)
        cands = find_candidate_frontiers(grid, w, h, res, orig, (3.2, 2.0, 0.0), max_candidates=5)
        self.assertGreaterEqual(len(cands), 2)
        self.assertIn("geometric_score", cands[0])
        self.assertIn("info_gain", cands[0])
        self.assertIsNotNone(DeferredDoorQueue())
        self.assertIsNotNone(DoorVerifyController())
        self.assertIsNotNone(FrontierBlacklist())
        self.assertIsNotNone(LidarOpeningTracker())

    def test_fused_map_skips_furniture_by_default_while_semantic_store_resolves_table(self) -> None:
        from vlm.semantic_map import SemanticMapStore, fuse_lidar_vlm_occupancy_grid

        with tempfile.TemporaryDirectory() as td:
            sem = SemanticMapStore(
                semantic_yaml_path=Path(td) / "semantic.yaml",
                stations_yaml_path=Path(td) / "stations.yaml",
                map_yaml_path=Path(td) / "room.yaml",
                min_confirm_observations=1,
            )
            sem.upsert_landmark(
                label="table",
                obj_xy=(0.0, 1.5),
                robot_xy=(0.0, 0.0),
                confidence=0.92,
                dist_source="lidar_fused",
                stationary_confirm=True,
            )
            sem.upsert_landmark(
                label="glass_door",
                obj_xy=(-1.5, 0.0),
                robot_xy=(0.0, 0.0),
                confidence=0.90,
                state="closed",
                glass_suspect=True,
                dist_source="lidar_fused",
                stationary_confirm=True,
            )

            # Confirm "go to the table" reads directly from SemanticMapStore
            goal = sem.find_goal("go to the table", robot_pose=(0.0, 0.0, 0.0))
            self.assertIsNotNone(goal)
            self.assertEqual(goal.get("label"), "table")

            # Confirm /go2/fused_map does NOT paint the table by default, but DOES seal the glass door
            w, h, res, ox, oy = 60, 60, 0.1, -3.0, -3.0
            grid = np.zeros((h, w), dtype=np.int8)
            fused_flat, stats = fuse_lidar_vlm_occupancy_grid(
                grid.ravel().tolist(), w, h, res, (ox, oy), sem.landmarks, sem.hazard_zones
            )
            fused = np.asarray(fused_flat, dtype=np.int8).reshape((h, w))
            self.assertEqual(stats["furniture_painted"], 0)
            self.assertEqual(int(fused[45, 30]), 0)  # table cell stays free (0)
            self.assertEqual(stats["closed_doors_sealed"], 1)
            self.assertEqual(int(fused[30, 15]), 100)  # glass door cell is lethal (100)


class TestPhase2StandaloneSafetyMonitor(unittest.TestCase):
    def test_deadman_timeout_tilt_stale_and_front_clamp(self) -> None:
        from ros2_rviz.go2_safety_monitor import SafetyMonitorCore

        mon = SafetyMonitorCore(cmd_vel_nav_deadman_sec=0.50, scan_stale_sec=1.0, odom_stale_sec=1.0)

        # Fresh nav command passes through
        r_ok = mon.step(
            now_mono=10.0,
            cmd_vel_nav=(0.35, 0.0, 0.2),
            cmd_vel_nav_stamp_mono=9.8,
            scan_front_min_m=1.5,
            scan_stamp_mono=9.9,
            odom_stamp_mono=9.9,
            imu_tilt_deg=2.0,
        )
        self.assertTrue(r_ok["safe"])
        self.assertEqual(r_ok["cmd_vel"], (0.35, 0.0, 0.2))

        # Deadman timeout (> 0.50s since last /cmd_vel_nav) -> zero /cmd_vel
        r_dead = mon.step(
            now_mono=10.6,
            cmd_vel_nav=(0.35, 0.0, 0.2),
            cmd_vel_nav_stamp_mono=9.8,
            scan_front_min_m=1.5,
            scan_stamp_mono=10.5,
            odom_stamp_mono=10.5,
            imu_tilt_deg=2.0,
        )
        self.assertEqual(r_dead["cmd_vel"], (0.0, 0.0, 0.0))
        self.assertEqual(r_dead["reason"], "CMD_VEL_NAV_DEADMAN")

        # IMU tilt >= 15 deg -> hard zero
        r_tilt = mon.step(
            now_mono=11.0,
            cmd_vel_nav=(0.35, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=10.95,
            scan_front_min_m=2.0,
            scan_stamp_mono=10.95,
            odom_stamp_mono=10.95,
            imu_tilt_deg=16.5,
        )
        self.assertFalse(r_tilt["safe"])
        self.assertEqual(r_tilt["cmd_vel"], (0.0, 0.0, 0.0))
        self.assertIn("IMU_TILT_STOP", r_tilt["reason"])

        # Stale /scan -> hard zero
        r_stale = mon.step(
            now_mono=12.5,
            cmd_vel_nav=(0.30, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=12.45,
            scan_front_min_m=2.0,
            scan_stamp_mono=11.0,
            odom_stamp_mono=12.45,
            imu_tilt_deg=1.0,
        )
        self.assertFalse(r_stale["safe"])
        self.assertEqual(r_stale["cmd_vel"], (0.0, 0.0, 0.0))
        self.assertEqual(r_stale["reason"], "STALE_SCAN_WATCHDOG")

        # Close front obstacle clamps forward vx to 0.0 while allowing yaw
        r_clamp = mon.step(
            now_mono=13.0,
            cmd_vel_nav=(0.30, 0.0, 0.45),
            cmd_vel_nav_stamp_mono=12.95,
            scan_front_min_m=0.22,
            scan_stamp_mono=12.95,
            odom_stamp_mono=12.95,
            imu_tilt_deg=1.0,
        )
        self.assertFalse(r_clamp["safe"])
        self.assertEqual(r_clamp["cmd_vel"], (0.0, 0.0, 0.45))

    def test_guarded_escapes_and_sole_cmd_vel_publisher_architecture(self) -> None:
        from ros2_rviz.go2_safety_monitor import SafetyMonitorCore

        mon = SafetyMonitorCore()
        r_ovh = mon.step(
            now_mono=20.0,
            cmd_vel_nav=(0.3, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=19.95,
            scan_front_min_m=2.0,
            scan_stamp_mono=19.95,
            odom_stamp_mono=19.95,
            overhead_obstacle=True,
        )
        self.assertTrue(r_ovh["escape_active"])
        self.assertLess(r_ovh["cmd_vel"][0], 0.0)

        # Static architectural check: explorer has ZERO /cmd_vel publisher, safety monitor has zero VLM imports
        import ast
        explorer_src = (REPO_ROOT / "ros2_rviz" / "go2_nav2_explorer.py").read_text()
        self.assertNotIn("pub_cmd_vel", explorer_src)
        safety_src = (REPO_ROOT / "ros2_rviz" / "go2_safety_monitor.py").read_text()
        tree = ast.parse(safety_src)
        imported = [
            (n.module or "") for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        ] + [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        self.assertFalse(any("vlm" in m.lower() for m in imported))
        nav2_launch_src = (REPO_ROOT / "ros2_rviz" / "launch_nav2_gated.py").read_text()
        self.assertIn("('cmd_vel_smoothed', 'cmd_vel_nav')", nav2_launch_src.replace('"', "'"))
        self.assertIn("('cmd_vel', 'cmd_vel_nav')", nav2_launch_src.replace('"', "'"))


class TestPhase3BayesianBeliefState(unittest.TestCase):
    def test_single_noisy_frame_cannot_flip_door_belief(self) -> None:
        from vlm.belief_state import DoorBelief

        b = DoorBelief(door_id="door_1", xy=(3.0, 2.0))
        self.assertAlmostEqual(b.p_open, 0.50, places=2)
        self.assertAlmostEqual(b.p_glass, 0.20, places=2)

        # 1 single VLM "open" frame (conf=0.8) moves belief, but NOT past 0.80
        b.update(vlm_state="open", vlm_conf=0.80, lidar_sees_gap=None, loc_conf=1.0)
        self.assertGreater(b.p_open, 0.50)
        self.assertLess(b.p_open, 0.80)
        self.assertEqual(b.n_obs, 1)

        # 2nd consistent VLM "open" + LiDAR gap pushes p_open > 0.80
        b.update(vlm_state="open", vlm_conf=0.80, lidar_sees_gap=True, loc_conf=1.0)
        self.assertGreater(b.p_open, 0.80)
        self.assertEqual(b.n_obs, 2)

    def test_lidar_gap_never_erases_glass_belief_and_blur_dampens_update(self) -> None:
        from vlm.belief_state import BeliefStore

        store = BeliefStore()
        # Blurred VLM glass frame moves p_glass very little
        b1 = store.update_door(
            xy=(4.0, 2.0), vlm_state="glass", vlm_conf=0.8, lidar_sees_gap=True, loc_conf=1.0, blur_blocked=True
        )
        self.assertLess(b1.p_glass, 0.35)

        # Two crisp VLM glass frames + LiDAR free gap push p_glass > 0.65
        store.update_door(
            xy=(4.1, 2.0), vlm_state="glass", vlm_conf=0.8, lidar_sees_gap=True, loc_conf=0.95, robot_xy=(2.5, 2.0)
        )
        b2 = store.update_door(
            xy=(4.0, 2.1), vlm_state="glass", vlm_conf=0.8, lidar_sees_gap=True, loc_conf=0.95, robot_xy=(3.0, 2.0)
        )
        self.assertEqual(b1.door_id, b2.door_id)
        self.assertGreater(b2.p_glass, 0.65)
        self.assertEqual(b2.distinct_viewpoints, 2)

        # Subsequent LiDAR-only gap observation NEVER reduces p_glass
        p_before = b2.p_glass
        store.update_door(xy=(4.0, 2.0), vlm_state=None, lidar_sees_gap=True, loc_conf=1.0)
        self.assertGreaterEqual(b2.p_glass, p_before)


class TestPhase4DisagreementAndBeliefExplorer(unittest.TestCase):
    def test_disagreement_engine_all_six_door_actions(self) -> None:
        from vlm.belief_state import DoorBelief
        from vlm.sensor_context import CrossModalDisagreementEngine

        eng = CrossModalDisagreementEngine()

        # 1. Low loc_conf -> RELOCALIZE_FIRST
        b_open = DoorBelief(door_id="d1", xy=(3.0, 2.0), log_odds_open=2.5, n_obs=3, n_vlm_obs=2)
        self.assertEqual(eng.evaluate_door_belief(b_open, loc_conf=0.35).action, "RELOCALIZE_FIRST")

        # 2. High p_glass + LiDAR gap -> TREAT_AS_WALL (lidar_fooled_by_glass)
        b_glass = DoorBelief(door_id="d2", xy=(3.0, 2.0), log_odds_glass=1.0, n_obs=2, n_vlm_obs=2)
        dec_g = eng.evaluate_door_belief(b_glass, loc_conf=0.9, lidar_sees_gap=True)
        self.assertEqual(dec_g.action, "TREAT_AS_WALL")
        self.assertEqual(dec_g.conflict_type, "lidar_fooled_by_glass")

        # 3. LiDAR wall + VLM "open" conflict -> GET_ANOTHER_VIEW
        dec_conf = eng.evaluate_door_belief(b_open, loc_conf=0.9, lidar_sees_gap=False, vlm_state="open")
        self.assertEqual(dec_conf.action, "GET_ANOTHER_VIEW")
        self.assertEqual(dec_conf.conflict_type, "wall_vs_open_vlm")

        # 4. Confident open + >= 2 obs -> ENTER
        self.assertEqual(eng.evaluate_door_belief(b_open, loc_conf=0.9, lidar_sees_gap=True).action, "ENTER")

        # 5. Confident closed + >= 2 obs -> SKIP
        b_closed = DoorBelief(door_id="d3", xy=(3.0, 2.0), log_odds_open=-2.5, n_obs=2, n_vlm_obs=2)
        self.assertEqual(eng.evaluate_door_belief(b_closed, loc_conf=0.9, lidar_sees_gap=False).action, "SKIP")

        # 6. LiDAR gap + VLM silent -> APPROACH_SLOWLY
        b_lidar_only = DoorBelief(door_id="d4", xy=(3.0, 2.0), log_odds_open=0.4, n_obs=1, n_vlm_obs=0)
        self.assertEqual(
            eng.evaluate_door_belief(b_lidar_only, loc_conf=0.9, lidar_sees_gap=True).action, "APPROACH_SLOWLY"
        )

    def test_mid_drive_glass_cancel_hysteresis_and_no_default_dwell(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore

        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="belief")
        self.assertFalse(core.enable_periodic_vlm_dwell)

        # Dispatch frontier to the right (+X)
        out0 = core.step(
            pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out0["action"], "NAV_TO_POSE")

        # Single noisy glass observation (n_vlm_obs=1) MUST NOT cancel Nav2 mid-drive!
        core.ingest_vlm_beliefs(
            {
                "loc_conf": 0.92,
                "beliefs": {
                    "doors": [
                        {"door_id": "door_1", "xy": [3.0, 2.0], "p_open": 0.35, "p_glass": 0.68, "n_obs": 1, "n_vlm_obs": 1}
                    ]
                },
            }
        )
        out1 = core.step(
            pose=(1.8, 2.0, 0.0), now_mono=11.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out1["action"], "WAIT_NAV")

        # 2nd consistent glass observation (p_glass >= 0.65, n_vlm_obs >= 2) triggers GLASS_BARRIER_STOP!
        core.ingest_vlm_beliefs(
            {
                "loc_conf": 0.92,
                "beliefs": {
                    "doors": [
                        {"door_id": "door_1", "xy": [3.0, 2.0], "p_open": 0.15, "p_glass": 0.82, "n_obs": 2, "n_vlm_obs": 2}
                    ]
                },
            }
        )
        out2 = core.step(
            pose=(2.0, 2.0, 0.0), now_mono=12.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out2["action"], "GLASS_BARRIER_STOP")
        self.assertIn("BELIEF_GLASS_HYSTERESIS_CANCEL", out2["reason"])
        self.assertIn("door_1", core._glass_cancel_latched_doors)

        # Hysteresis clear: p_glass=0.50 stays latched; p_glass=0.35 unlatches
        core.ingest_vlm_beliefs({"beliefs": {"doors": [{"door_id": "door_1", "xy": [3.0, 2.0], "p_glass": 0.50, "n_vlm_obs": 2}]}})
        self.assertIn("door_1", core._glass_cancel_latched_doors)
        core.ingest_vlm_beliefs({"beliefs": {"doors": [{"door_id": "door_1", "xy": [3.0, 2.0], "p_glass": 0.35, "n_vlm_obs": 2}]}})
        self.assertNotIn("door_1", core._glass_cancel_latched_doors)

    def test_belief_frontier_scoring_avoids_glass_wall_and_baseline_ignores_vlm(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore

        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True, unknown_left=True)
        core = Nav2ExplorerCore(mode="belief")
        # Place a confirmed glass door blocking the +X right corridor at (4.2, 2.0)
        core.ingest_vlm_beliefs(
            {
                "loc_conf": 0.95,
                "beliefs": {
                    "doors": [
                        {"door_id": "door_right", "xy": [4.2, 2.0], "p_open": 0.10, "p_glass": 0.88, "n_obs": 3, "n_vlm_obs": 3}
                    ]
                },
            }
        )
        # Robot at (3.2, 2.0) facing +X -> belief scorer should prefer the unblocked -X left frontier!
        out = core.step(
            pose=(3.2, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out["action"], "NAV_TO_POSE")
        self.assertLess(out["xy"][0], 3.0)

        # Baseline mode ignores VLM hazard_stop completely
        base = Nav2ExplorerCore(mode="baseline")
        out_b = base.step(
            pose=(3.2, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_guidance={"hazard_stop": True, "glass_door_ahead": True},
        )
        self.assertEqual(out_b["action"], "NAV_TO_POSE")


class TestNav2BaselineFixes(unittest.TestCase):
    def test_real_nav2_yaml_inflation_exceeds_inscribed_and_circumscribed_and_launch_unchanged(self) -> None:
        import ast
        import yaml

        cfg = yaml.safe_load((REPO_ROOT / "ros2_rviz" / "nav2_go2_slam_params.yaml").read_text(encoding="utf-8"))
        gc = cfg["global_costmap"]["global_costmap"]["ros__parameters"]
        lc = cfg["local_costmap"]["local_costmap"]["ros__parameters"]

        # Identical footprint on global and local costmaps
        self.assertEqual(gc["footprint"], lc["footprint"])
        self.assertEqual(gc.get("footprint_padding", 0.0), lc.get("footprint_padding", 0.0))

        pts = ast.literal_eval(gc["footprint"])
        pad = float(gc.get("footprint_padding", 0.0))
        # Compute exact inscribed (min edge distance from origin) & circumscribed (max vertex dist) + padding
        xs = [abs(float(p[0])) for p in pts]
        ys = [abs(float(p[1])) for p in pts]
        inscribed_r = min(min(xs), min(ys)) + pad
        circumscribed_r = max(math.hypot(float(p[0]), float(p[1])) for p in pts) + pad

        for name, cm in (("global_costmap", gc), ("local_costmap", lc)):
            inf_r = float(cm["inflation_layer"]["inflation_radius"])
            self.assertGreater(inf_r, inscribed_r, f"{name} inflation_radius ({inf_r}) <= inscribed ({inscribed_r})")
            self.assertGreater(
                inf_r, circumscribed_r, f"{name} inflation_radius ({inf_r}) <= circumscribed ({circumscribed_r})"
            )

        # NavfnPlanner with tolerance <= 0.75
        planner = cfg["planner_server"]["ros__parameters"]["GridBased"]
        self.assertEqual(planner["plugin"], "nav2_navfn_planner/NavfnPlanner")
        self.assertLessEqual(float(planner["tolerance"]), 0.75)
        self.assertTrue(planner["allow_unknown"])

        # Verify launch_nav2_gated.py loads nav2_go2_slam_params.yaml without rewriting inflation or footprint
        launch_src = (REPO_ROOT / "ros2_rviz" / "launch_nav2_gated.py").read_text(encoding="utf-8")
        self.assertIn("nav2_go2_slam_params.yaml", launch_src)
        self.assertNotIn("inflation_radius", launch_src)
        self.assertNotIn("footprint", launch_src)

    def test_explorer_never_dispatches_goal_without_map_tf_and_times_out_cleanly(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore

        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="baseline", readiness_timeout_sec=10.0)

        # Even with a valid map and in-bounds pose, tf_map_ok=False MUST block goal dispatch!
        out1 = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            tf_map_ok=False,
        )
        self.assertEqual(out1["action"], "WAIT_READY")
        self.assertIsNone(core.start_xy)

        # Out-of-bounds pose with tf_map_ok=True also blocks goal dispatch
        out2 = core.step(
            pose=(9.75, 0.29, 0.0),
            now_mono=12.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            tf_map_ok=True,
        )
        self.assertEqual(out2["action"], "WAIT_READY")
        self.assertIsNone(core.start_xy)

        # Front-LiDAR startup edge pose (base_link right on map edge, e.g. x=8.00 on [0,8]) MUST become ready!
        core_edge = Nav2ExplorerCore(mode="baseline", readiness_timeout_sec=10.0)
        grid_edge, we, he, rese, orige = _make_corridor_grid(unknown_right=False, unknown_left=True)
        out_edge = core_edge.step(
            pose=(8.02, 2.0, math.pi),
            now_mono=10.0,
            grid_data=grid_edge,
            grid_width=we,
            grid_height=he,
            grid_resolution=rese,
            grid_origin_xy=orige,
            tf_map_ok=True,
        )
        self.assertTrue(core_edge._ready)
        self.assertEqual(out_edge["action"], "NAV_TO_POSE")

        # Exceeding readiness_timeout_sec exits cleanly with completed_cleanly=False
        out3 = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=21.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            tf_map_ok=False,
        )
        self.assertEqual(out3["action"], "DONE")
        self.assertIn("readiness_timeout", out3["reason"])
        self.assertFalse(core.completed_cleanly)

    def test_honest_done_return_home_recovery_abort_cap_and_coverage(self) -> None:
        from ros2_rviz.go2_nav2_explorer import FRONTIER_PULLBACK_M, HOME_ARRIVE_TOL_M, Nav2ExplorerCore

        # Home arrival tolerance must exceed Nav2 xy_goal_tolerance (0.35) + FRONTIER_PULLBACK_M
        self.assertGreaterEqual(HOME_ARRIVE_TOL_M, 0.35 + FRONTIER_PULLBACK_M)

        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="baseline", max_return_home_aborts=8)
        out0 = core.step(
            pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out0["action"], "NAV_TO_POSE")
        self.assertGreater(core.last_coverage["known_free_m2"], 5.0)
        self.assertGreater(core.last_coverage["frontier_cells"], 0)

        # Force RETURN_HOME while robot is far from home (4.5, 2.0) -> 3.0m away
        core.return_reason = "frontiers_exhausted_by_nav_aborts"
        core._enter_return_home()
        core.step(pose=(4.5, 2.0, 0.0), now_mono=20.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)

        # False Nav2 SUCCEEDED while still 3.0m from home MUST NOT declare DONE!
        ev_far = core.on_nav_result("SUCCEEDED", now_mono=22.0, pose_xy=(4.5, 2.0))
        self.assertEqual(ev_far["event"], "RETURN_HOME_NOT_AT_HOME")
        self.assertNotEqual(core.state, "DONE")

        # 4 aborts trigger one-time CLEAR_COSTMAPS_AND_RETRY_HOME recovery
        for i in range(4):
            core.active_goal_kind = "return_home"
            core.on_nav_result("ABORTED", now_mono=25.0 + i, pose_xy=(4.5, 2.0))
        out_rec = core.step(
            pose=(4.5, 2.0, 0.0), now_mono=30.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out_rec["action"], "CLEAR_COSTMAPS_AND_RETRY_HOME")

        # 4 more aborts (total 8) -> honest incomplete_return_home_failed with dist_to_home
        for i in range(4):
            core.active_goal_kind = "return_home"
            core.on_nav_result("ABORTED", now_mono=35.0 + i, pose_xy=(4.5, 2.0))
        out_fail = core.step(
            pose=(4.5, 2.0, 0.0), now_mono=40.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out_fail["action"], "DONE")
        self.assertIn("incomplete_return_home_failed", out_fail["reason"])
        self.assertIn("dist_to_home=3.00m", out_fail["reason"])
        self.assertFalse(core.completed_cleanly)
        summ = core.get_summary(40.0)
        self.assertFalse(summ["completed_cleanly"])
        self.assertEqual(summ["final_dist_to_home_m"], 3.0)
        self.assertGreater(summ["known_free_m2"], 5.0)

    def test_safety_monitor_no_escape_livelock_and_single_pulse_bounded(self) -> None:
        from ros2_rviz.go2_safety_monitor import SafetyMonitorCore

        mon = SafetyMonitorCore(escape_step_sec=0.55)

        # 1. Persistent forward_stall=True must run ONLY ONE bounded escape (0.55s), NEVER 8s straight!
        r0 = mon.step(
            now_mono=10.0,
            cmd_vel_nav=(0.30, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=9.95,
            scan_front_min_m=2.0,
            scan_stamp_mono=9.95,
            odom_stamp_mono=9.95,
            forward_stall=True,
        )
        self.assertTrue(r0["escape_active"])
        self.assertLess(r0["cmd_vel"][0], 0.0)

        # After 0.60s (> 0.55s), even if forward_stall is still True, escape MUST have finished!
        r1 = mon.step(
            now_mono=10.60,
            cmd_vel_nav=(0.30, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=10.55,
            scan_front_min_m=2.0,
            scan_stamp_mono=10.55,
            odom_stamp_mono=10.55,
            forward_stall=True,
        )
        self.assertFalse(r1["escape_active"])
        self.assertEqual(r1["reason"], "OK")

        # 2. Simultaneous forward_stall=True AND rear_blocked=True MUST hold (0,0,0) with escape_active=False (zero oscillation!)
        for k in range(10):
            rk = mon.step(
                now_mono=15.0 + 0.1 * k,
                cmd_vel_nav=(0.30, 0.0, 0.0),
                cmd_vel_nav_stamp_mono=14.95 + 0.1 * k,
                scan_front_min_m=2.0,
                scan_stamp_mono=14.95 + 0.1 * k,
                odom_stamp_mono=14.95 + 0.1 * k,
                forward_stall=True,
                rear_blocked=True,
            )
            self.assertFalse(rk["escape_active"])
            self.assertEqual(rk["cmd_vel"], (0.0, 0.0, 0.0))
            self.assertEqual(rk["reason"], "BOTH_ENDS_BLOCKED_HOLD")

        # 3. Once alerts expire (False), normal Nav2 pass-through resumes immediately
        r_clear = mon.step(
            now_mono=16.5,
            cmd_vel_nav=(0.30, 0.0, 0.1),
            cmd_vel_nav_stamp_mono=16.45,
            scan_front_min_m=2.0,
            scan_stamp_mono=16.45,
            odom_stamp_mono=16.45,
            forward_stall=False,
            rear_blocked=False,
        )
        self.assertTrue(r_clear["safe"])
        self.assertFalse(r_clear["escape_active"])
        self.assertEqual(r_clear["cmd_vel"], (0.30, 0.0, 0.1))

    def test_frontier_spin_loop_guard_traversed_path_protection_and_glass_cancel_range(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore
        from vlm.semantic_map import fuse_lidar_vlm_occupancy_grid

        # 1. Immediate no-progress SUCCEEDED (<2s, <0.45m moved) blacklists frontier to stop spin-loops
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="belief")
        out = core.step(
            pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out["action"], "NAV_TO_POSE")
        ev = core.on_nav_result("SUCCEEDED", now_mono=10.4, pose_xy=(1.55, 2.0))
        self.assertEqual(ev["event"], "FRONTIER_ARRIVED_NO_PROGRESS_BLACKLISTED")
        self.assertTrue(core.blacklist.is_blocked(out["xy"], 10.5))

        # 2. Distant glass door (> 3.5 m away) must NOT mid-drive cancel an active frontier
        core2 = Nav2ExplorerCore(mode="belief")
        out2 = core2.step(
            pose=(1.0, 2.0, 0.0), now_mono=20.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out2["action"], "NAV_TO_POSE")
        core2.ingest_vlm_beliefs(
            {
                "loc_conf": 0.95,
                "beliefs": {
                    "doors": [{"door_id": "door_far", "xy": [5.2, 2.0], "p_open": 0.1, "p_glass": 0.95, "n_vlm_obs": 3}]
                },
            }
        )
        out2b = core2.step(
            pose=(1.0, 2.0, 0.0), now_mono=21.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out2b["action"], "WAIT_NAV")

        # 3. Traversed robot path cells are NEVER sealed by a VLM glass virtual wall
        gw, gh, gres, gox, goy = 60, 60, 0.1, -3.0, -3.0
        g = np.zeros((gh, gw), dtype=np.int8)
        v_walls = [{"active": True, "center_xy": [0.0, 0.0], "normal_yaw": 0.0, "width_m": 1.10}]
        fused_flat, _ = fuse_lidar_vlm_occupancy_grid(
            g.ravel().tolist(), gw, gh, gres, (gox, goy), [], [], virtual_walls=v_walls, traversed_xy=[(0.0, 0.0)]
        )
        fused = np.asarray(fused_flat, dtype=np.int8).reshape((gh, gw))
        self.assertEqual(int(fused[30, 30]), 0)  # traversed corridor center stays free (0)

    def test_physical_glass_bump_seals_belief_purges_gap_queue_and_blocks_reentry(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore, is_frontier_blocked_by_beliefs
        from ros2_rviz.go2_rviz_bridge import MotionSafetyGuard
        from vlm.belief_state import BeliefStore
        from vlm.semantic_map import fuse_lidar_vlm_occupancy_grid

        # 1. MotionSafetyGuard triggers glass_bump_stall in 0.45s on IMU resistance + clear LiDAR
        guard = MotionSafetyGuard()
        _, _, _, _, ev0 = guard.evaluate(
            0.25, 0.0, 0.0, 10.0, actual_vx=0.0, pitch_deg=7.5, front_lidar_m=3.2
        )
        self.assertIsNone(ev0)
        vx1, _, _, _, ev1 = guard.evaluate(
            0.25, 0.0, 0.0, 10.50, actual_vx=0.0, pitch_deg=7.5, front_lidar_m=3.2
        )
        self.assertEqual(vx1, 0.0)
        self.assertIsNotNone(ev1)
        self.assertEqual(ev1["reason"], "glass_bump_stall")

        # 2. GLASS_BUMP_PROVEN updates DoorBelief, purges nearby queued GAP #7, refuses re-queue, and hard-blocks frontiers
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True, unknown_left=True)
        core = Nav2ExplorerCore(mode="belief")
        qid = core.enqueue_door_candidate(
            (3.9, 2.0), (2.8, 2.0), gap_width_m=1.10, source="map_wall_break", now_mono=9.0
        )
        self.assertIsNotNone(qid)
        self.assertEqual(core.door_queue.pending_count(), 1)

        out_bump = core.step(
            pose=(3.3, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            forward_stall=True,
            forward_stall_reason="glass_bump_stall",
        )
        self.assertEqual(out_bump["action"], "GLASS_BUMP_PROVEN")
        # Queued GAP at (3.9, 2.0) was within 2.2m of bump wall (3.8, 2.0) -> immediately purged!
        self.assertEqual(core.door_queue.pending_count(), 0)
        # Re-queuing the same glass gap is rejected!
        self.assertIsNone(
            core.enqueue_door_candidate(
                (3.9, 2.0), (2.8, 2.0), gap_width_m=1.10, source="map_wall_break", now_mono=11.0
            )
        )
        # Frontier beyond the bumped glass door (+X at 4.8, 2.0) is hard-blocked, while safe -X escape (1.8, 2.0) is NOT!
        self.assertTrue(
            is_frontier_blocked_by_beliefs(
                {"xy": (4.8, 2.0)},
                (3.3, 2.0),
                core.door_beliefs,
                core.loc_conf,
                core.disagreement_engine,
                known_closed_xys=core.known_closed_xys,
            )
        )
        self.assertFalse(
            is_frontier_blocked_by_beliefs(
                {"xy": (1.8, 2.0)},
                (3.3, 2.0),
                core.door_beliefs,
                core.loc_conf,
                core.disagreement_engine,
                known_closed_xys=core.known_closed_xys,
            )
        )
        # Next explorer step picks the unblocked -X corridor frontier (x < 3.3), NEVER re-entering the glass!
        out_next = core.step(
            pose=(3.3, 2.0, 0.0),
            now_mono=12.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out_next["action"], "NAV_TO_POSE")
        self.assertLess(out_next["xy"][0], 3.3)

        # And if ONLY the glass-blocked +X frontier exists, explorer refuses to dispatch back into the glass!
        grid_r, wr, hr, resr, origr = _make_corridor_grid(unknown_right=True, unknown_left=False)
        core_r = Nav2ExplorerCore(mode="belief")
        core_r.step(
            pose=(3.3, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid_r,
            grid_width=wr,
            grid_height=hr,
            grid_resolution=resr,
            grid_origin_xy=origr,
            forward_stall=True,
            forward_stall_reason="glass_bump_stall",
        )
        out_blocked = core_r.step(
            pose=(3.3, 2.0, 0.0),
            now_mono=11.0,
            grid_data=grid_r,
            grid_width=wr,
            grid_height=hr,
            grid_resolution=resr,
            grid_origin_xy=origr,
        )
        self.assertEqual(out_blocked["action"], "IDLE")
        self.assertIn("NO_FRONTIER_WAIT", out_blocked["reason"])

        # 3. BeliefStore sync on physical GLASS_CLOSED + 2.0m wide virtual wall stamps lethal barrier across double glass door
        store = BeliefStore()
        for _ in range(2):
            store.update_door(
                xy=(0.0, 0.0),
                vlm_state="glass",
                vlm_conf=1.0,
                lidar_sees_gap=True,
                loc_conf=1.0,
                robot_xy=(-1.0, 0.0),
                approach_xy=(-1.0, 0.0),
            )
        confirmed = store.confirmed_glass_doors(p_glass_thresh=0.65, min_vlm_obs=2)
        self.assertEqual(len(confirmed), 1)
        gw, gh, gres, gox, goy = 60, 60, 0.1, -3.0, -3.0
        g = np.zeros((gh, gw), dtype=np.int8)
        v_walls = [{"active": True, "center_xy": [0.0, 0.0], "normal_yaw": 0.0, "width_m": 2.00}]
        fused_flat, stats = fuse_lidar_vlm_occupancy_grid(
            g.ravel().tolist(), gw, gh, gres, (gox, goy), [], [], virtual_walls=v_walls
        )
        fused = np.asarray(fused_flat, dtype=np.int8).reshape((gh, gw))
        self.assertEqual(stats["virtual_walls_stamped"], 1)
        # Full 2.0m width (y in [-0.95, +0.95] at x=0) is stamped lethal (100)
        self.assertEqual(int(fused[30, 30]), 100)
        self.assertEqual(int(fused[39, 30]), 100)
        self.assertEqual(int(fused[21, 30]), 100)

    def test_turn_guard_flips_direction_backs_up_when_boxed_and_door_shift_enters(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore
        from ros2_rviz.go2_safety_monitor import SafetyMonitorCore

        # 1. Swept-corner turn guard in SafetyMonitorCore:
        #    Left blocked + right clear -> flip right; right blocked + left clear -> flip left;
        #    both sides & front blocked -> back up; rear also blocked -> zero hold.
        sm = SafetyMonitorCore(front_stop_dist_m=0.46, turn_stop_dist_m=0.46)
        r_flip_r = sm.step(
            now_mono=10.0,
            cmd_vel_nav=(0.0, 0.0, 0.65),
            cmd_vel_nav_stamp_mono=9.95,
            scan_front_min_m=0.70,
            scan_left_min_m=0.35,
            scan_right_min_m=1.40,
            scan_stamp_mono=9.95,
            odom_stamp_mono=9.95,
        )
        self.assertIn("TURN_LEFT_BLOCKED_FLIP_RIGHT", r_flip_r["reason"])
        self.assertLess(r_flip_r["cmd_vel"][2], 0.0)
        self.assertEqual(r_flip_r["cmd_vel"][0], 0.0)

        sm2 = SafetyMonitorCore(front_stop_dist_m=0.46, turn_stop_dist_m=0.46)
        r_flip_l = sm2.step(
            now_mono=10.0,
            cmd_vel_nav=(0.0, 0.0, -0.65),
            cmd_vel_nav_stamp_mono=9.95,
            scan_front_min_m=0.70,
            scan_left_min_m=1.40,
            scan_right_min_m=0.35,
            scan_stamp_mono=9.95,
            odom_stamp_mono=9.95,
        )
        self.assertIn("TURN_RIGHT_BLOCKED_FLIP_LEFT", r_flip_l["reason"])
        self.assertGreater(r_flip_l["cmd_vel"][2], 0.0)

        # Both turn sides blocked and front blocked -> move backward slowly
        r_back = sm2.step(
            now_mono=11.0,
            cmd_vel_nav=(0.20, 0.0, 0.60),
            cmd_vel_nav_stamp_mono=10.95,
            scan_front_min_m=0.38,
            scan_left_min_m=0.32,
            scan_right_min_m=0.34,
            scan_stamp_mono=10.95,
            odom_stamp_mono=10.95,
            rear_blocked=False,
        )
        self.assertEqual(r_back["reason"], "TURN_BOTH_SIDES_BLOCKED_BACKUP")
        self.assertLess(r_back["cmd_vel"][0], 0.0)
        self.assertEqual(r_back["cmd_vel"][2], 0.0)

        # Rear ALSO blocked -> hold zero (never reverse into obstacle or step forward into front wall!)
        r_hold = sm2.step(
            now_mono=11.1,
            cmd_vel_nav=(0.20, 0.0, 0.60),
            cmd_vel_nav_stamp_mono=11.05,
            scan_front_min_m=0.38,
            scan_left_min_m=0.32,
            scan_right_min_m=0.34,
            scan_stamp_mono=11.05,
            odom_stamp_mono=11.05,
            rear_blocked=True,
        )
        self.assertEqual(r_hold["cmd_vel"], (0.0, 0.0, 0.0))
        r_hold2 = sm2.step(
            now_mono=11.2,
            cmd_vel_nav=(0.20, 0.0, 0.60),
            cmd_vel_nav_stamp_mono=11.15,
            scan_front_min_m=0.38,
            scan_left_min_m=0.32,
            scan_right_min_m=0.34,
            scan_stamp_mono=11.15,
            odom_stamp_mono=11.15,
            rear_blocked=True,
        )
        self.assertEqual(r_hold2["reason"], "ALL_SIDES_BLOCKED_HOLD")
        self.assertEqual(r_hold2["cmd_vel"], (0.0, 0.0, 0.0))

        # POCKET_ESCAPE skips blocked Turn 1 immediately to Turn 2, and skips to backup if both blocked
        sm3 = SafetyMonitorCore(front_stop_dist_m=0.46, turn_stop_dist_m=0.46)
        r_p1 = sm3.step(
            now_mono=20.0,
            cmd_vel_nav=(0.0, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=19.95,
            scan_front_min_m=0.40,
            scan_left_min_m=0.30,   # prefer_dir=+1 (left) is blocked!
            scan_right_min_m=1.20,  # right is clear!
            scan_stamp_mono=19.95,
            odom_stamp_mono=19.95,
            pocket_escape_req=(1, 1),
        )
        self.assertEqual(r_p1["reason"], "POCKET_ESCAPE_TURN_2")
        self.assertLess(r_p1["cmd_vel"][2], 0.0)

        # 2. Open door DOOR_VERIFY_SHIFT_2 sends a distinct target_pose, advances cleanly to View #2, and enters!
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="belief")
        core.step(pose=(2.0, 2.0, 0.0), now_mono=1.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.ingest_vlm_scene_doors(
            {"known_open_doors": [{"id": 12, "position_xy": [4.0, 2.0], "approach_xy": [2.8, 2.0], "width_m": 1.0}]},
            (2.8, 2.0),
            2.0,
        )
        self.assertEqual(core.door_queue.pending_count(), 1)
        # Moderate noisy glass read (p_glass=0.72) must NOT purge known-open door #12 from the queue
        core.ingest_vlm_beliefs(
            {"beliefs": {"doors": [{"door_id": "door_12", "xy": [4.0, 2.0], "p_open": 0.45, "p_glass": 0.72, "n_vlm_obs": 2}]}}
        )
        self.assertEqual(core.door_queue.pending_count(), 1)
        # Restore open-door belief (uncertain 1st sighting, not glass) to exercise DOOR_VERIFY_SHIFT_2 -> ENTER
        core.ingest_vlm_beliefs(
            {"beliefs": {"doors": [{"door_id": "door_12", "xy": [4.0, 2.0], "p_open": 0.65, "p_glass": 0.10, "n_vlm_obs": 1}]}}
        )

        # Force VERIFY_AND_ENTER_DOOR at staging facing door (4.0, 2.0)
        core.state = "VERIFY_AND_ENTER_DOOR"
        core.door_substate = ""
        core.nav_busy = False
        core.step(pose=(2.8, 2.0, 0.0), now_mono=3.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.on_nav_result("SUCCEEDED", now_mono=4.0, pose_xy=(2.8, 2.0))
        # View #1 request
        out_r1 = core.step(
            pose=(2.8, 2.0, 0.0), now_mono=5.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=10
        )
        self.assertEqual(out_r1["action"], "REQUEST_VLM")
        # View #1 returns open (unknown material -> triggers SHIFT_VIEW_2)
        gap_open = {"gap_found": True, "has_gap": True, "gap_width_m": 0.95, "narrow_front_m": 2.5, "front_bumper_blocked": False}
        out_sh = core.step(
            pose=(2.8, 2.0, 0.0),
            now_mono=6.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_seq=11,
            vlm_guidance={"front_door_state": "open", "front_door_material": "unknown", "front_door_conf": 0.90},
            doorway_gap=gap_open,
        )
        self.assertEqual(out_sh["action"], "CMD_VEL")
        self.assertIn("target_pose", out_sh)
        # Target pose must genuinely differ from staging (2.8, 2.0, 0.0)!
        tp = out_sh["target_pose"]
        self.assertGreater(abs(tp[2] - 0.0), 0.35)
        # Completing door_view_shift advances cleanly to View #2 REQUEST_VLM (not fake FRONTIER_ARRIVED!)
        ev_sh = core.on_nav_result("SUCCEEDED", now_mono=7.0, pose_xy=(tp[0], tp[1]))
        self.assertEqual(ev_sh["event"], "DOOR_VIEW_SHIFT_ARRIVED")
        out_r2 = core.step(
            pose=(tp[0], tp[1], tp[2]), now_mono=8.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=11
        )
        self.assertEqual(out_r2["action"], "REQUEST_VLM")
        # View #2 confirms open -> PASS -> NAV_TO_POSE(door_through)!
        out_go = core.step(
            pose=(tp[0], tp[1], tp[2]),
            now_mono=9.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_seq=12,
            vlm_guidance={"front_door_state": "open", "front_door_material": "solid", "front_door_conf": 0.92},
            doorway_gap=gap_open,
        )
        self.assertEqual(out_go["action"], "NAV_TO_POSE")
        self.assertEqual(out_go["kind"], "door_through")

    def test_stiction_floor_and_open_door_local_clearance_and_gap_found_key(self) -> None:
        from ros2_rviz.go2_nav2_explorer import DOOR_STAGING_DIST_M, Nav2ExplorerCore
        from ros2_rviz.go2_rviz_bridge import apply_go2_stiction_floor
        from vlm.exploration_core import DoorVerifyController

        # 1. Pure in-place turn stiction floor boosts 0.25 -> 0.48, preserves zero/noise/forward-curve
        self.assertEqual(apply_go2_stiction_floor(0.0, 0.0, 0.25), (0.0, 0.0, 0.48))
        self.assertEqual(apply_go2_stiction_floor(0.0, 0.0, -0.25), (0.0, 0.0, -0.48))
        self.assertEqual(apply_go2_stiction_floor(0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertEqual(apply_go2_stiction_floor(0.0, 0.0, 0.03), (0.0, 0.0, 0.03))
        self.assertEqual(apply_go2_stiction_floor(0.25, 0.0, 0.20), (0.25, 0.0, 0.20))

        # 2. Staging distance stands back cleanly (>= 1.30 m) so robot doesn't clip doorway jambs
        self.assertGreaterEqual(DOOR_STAGING_DIST_M, 1.30)

        # 3. DoorVerifyController passes open doorway with clear narrow_front_m >= 1.50m even if gap_found=False
        #    while still rejecting when front_bumper_blocked=True or narrow_front_m < 1.50m!
        dvc = DoorVerifyController()
        door = {"door_xy": (4.0, 2.0), "approach_xy": (2.65, 2.0), "material": "solid", "crossed_before": True}
        dvc.step(door, (2.65, 2.0, 0.0), 1.0, vlm_seq=1, vlm_guidance={}, doorway_gap=None)
        res_pass = dvc.step(
            door,
            (2.65, 2.0, 0.0),
            2.0,
            vlm_seq=2,
            vlm_guidance={"front_door_state": "open", "front_door_material": "solid", "front_door_conf": 0.90},
            doorway_gap={"valid_scan": True, "gap_found": False, "gap_width_m": 0.0, "narrow_front_m": 2.4, "front_bumper_blocked": False},
        )
        self.assertEqual(res_pass["status"], "PASS")

        dvc_blk = DoorVerifyController()
        dvc_blk.step(door, (2.65, 2.0, 0.0), 1.0, vlm_seq=1, vlm_guidance={}, doorway_gap=None)
        res_blk = dvc_blk.step(
            door,
            (2.65, 2.0, 0.0),
            2.0,
            vlm_seq=2,
            vlm_guidance={"front_door_state": "open", "front_door_material": "solid", "front_door_conf": 0.90},
            doorway_gap={"valid_scan": True, "gap_found": False, "gap_width_m": 0.0, "narrow_front_m": 0.6, "front_bumper_blocked": True},
        )
        self.assertEqual(res_blk["status"], "REJECT")
        self.assertEqual(res_blk["reason"], "insufficient_local_lidar_clearance")

        # 4. Belief ENTER uses real analyze_doorway_gap_from_scan key 'gap_found' (not only legacy 'has_gap')
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="belief")
        core.step(pose=(2.0, 2.0, 0.0), now_mono=1.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.ingest_vlm_scene_doors(
            {"known_open_doors": [{"id": 7, "position_xy": [4.0, 2.0], "approach_xy": [2.65, 2.0], "width_m": 1.0}]},
            (2.65, 2.0),
            2.0,
        )
        core.ingest_vlm_beliefs(
            {"loc_conf": 0.95, "beliefs": {"doors": [{"door_id": "door_7", "xy": [4.0, 2.0], "p_open": 0.90, "p_glass": 0.08, "n_obs": 3, "n_vlm_obs": 3}]}}
        )
        core.state = "VERIFY_AND_ENTER_DOOR"
        core.door_substate = ""
        core.nav_busy = False
        core.step(pose=(2.65, 2.0, 0.0), now_mono=3.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.on_nav_result("SUCCEEDED", now_mono=4.0, pose_xy=(2.65, 2.0))
        out_enter = core.step(
            pose=(2.65, 2.0, 0.0),
            now_mono=5.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            doorway_gap={"valid_scan": True, "gap_found": True, "gap_width_m": 0.95, "narrow_front_m": 2.8, "front_bumper_blocked": False},
        )
        self.assertEqual(out_enter["action"], "NAV_TO_POSE")
        self.assertEqual(out_enter["kind"], "door_through")

    def test_doorway_forward_pass_retry_timer_reset_single_frame_glass_and_max_depth(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore
        from ros2_rviz.go2_safety_monitor import SafetyMonitorCore
        from vlm.belief_state import DoorBelief
        from vlm.exploration_core import DoorVerifyController
        from vlm.sensor_context import CrossModalDisagreementEngine

        # 1. Forward driving through an 0.85 m doorway (jamb at 0.42 m, front clear) MUST NOT flip-turn out!
        sm = SafetyMonitorCore()
        self.assertLessEqual(sm.turn_stop_dist_m, 0.38)
        r_door = sm.step(
            now_mono=10.0,
            cmd_vel_nav=(0.25, 0.0, 0.40),
            cmd_vel_nav_stamp_mono=9.95,
            scan_front_min_m=2.50,
            scan_left_min_m=0.42,
            scan_right_min_m=0.42,
            scan_stamp_mono=9.95,
            odom_stamp_mono=9.95,
        )
        self.assertEqual(r_door["reason"], "OK")
        self.assertGreater(r_door["cmd_vel"][0], 0.20)

        # Forward driving with very close left jamb (< 0.36 m) straightens vyaw=0 without zeroing vx!
        r_str = sm.step(
            now_mono=10.1,
            cmd_vel_nav=(0.25, 0.0, 0.40),
            cmd_vel_nav_stamp_mono=10.05,
            scan_front_min_m=2.50,
            scan_left_min_m=0.32,
            scan_right_min_m=0.50,
            scan_stamp_mono=10.05,
            odom_stamp_mono=10.05,
        )
        self.assertEqual(r_str["reason"], "FORWARD_SIDE_CLEAR_STRAIGHT")
        self.assertGreater(r_str["cmd_vel"][0], 0.15)
        self.assertEqual(r_str["cmd_vel"][2], 0.0)

        # 2. DOOR_RETRY resets active_door_staging_since so retry #1 gets a full staging budget
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="belief")
        core.step(pose=(2.0, 2.0, 0.0), now_mono=1.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.enqueue_door_candidate((4.0, 2.0), (2.6, 2.0), now_mono=2.0)
        core.state = "VERIFY_AND_ENTER_DOOR"
        core.door_substate = ""
        core.nav_busy = False
        core.step(pose=(2.6, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(core.active_door_staging_since, 10.0)
        core.active_goal_kind = "door_through"
        ev = core.on_nav_result("ABORTED", now_mono=32.0, pose_xy=(3.5, 2.0))
        self.assertEqual(ev["event"], "DOOR_RETRY")
        self.assertEqual(core.active_door_staging_since, 32.0)

        # 3. Single-frame p_glass=0.63 asks for GET_ANOTHER_VIEW instead of immediately sealing TREAT_AS_WALL
        eng = CrossModalDisagreementEngine()
        b_one = DoorBelief(door_id="d_one", xy=(4.0, 2.0), log_odds_glass=0.55, n_obs=1, n_vlm_obs=1)
        self.assertEqual(eng.evaluate_door_belief(b_one, loc_conf=0.95, lidar_sees_gap=True).action, "GET_ANOTHER_VIEW")
        b_two = DoorBelief(door_id="d_two", xy=(4.0, 2.0), log_odds_glass=0.55, n_obs=2, n_vlm_obs=2)
        self.assertEqual(eng.evaluate_door_belief(b_two, loc_conf=0.95, lidar_sees_gap=True).action, "TREAT_AS_WALL")

        # 4. DoorVerifyController uses gap_max_depth_m so slightly angled staging still sees room depth beyond door
        dvc = DoorVerifyController()
        door = {"door_xy": (4.0, 2.0), "approach_xy": (2.65, 2.0), "material": "solid", "crossed_before": True}
        dvc.step(door, (2.65, 2.0, 0.0), 1.0, vlm_seq=1, vlm_guidance={}, doorway_gap=None)
        res_d = dvc.step(
            door,
            (2.65, 2.0, 0.0),
            2.0,
            vlm_seq=2,
            vlm_guidance={"front_door_state": "open", "front_door_material": "solid", "front_door_conf": 0.90},
            doorway_gap={
                "valid_scan": True,
                "gap_found": True,
                "gap_width_m": 0.85,
                "narrow_front_m": 1.20,
                "gap_center_front_m": 1.40,
                "gap_max_depth_m": 3.50,
                "front_bumper_blocked": False,
            },
        )
        self.assertEqual(res_d["status"], "PASS")

    def test_slam_alignment_tilt_gate_params_and_return_home_loop_close_dwell(self) -> None:
        import yaml
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore
        from ros2_rviz.go2_rviz_bridge import should_gate_scan_for_slam

        # 1. Tilt gate drops >10 deg pitch/roll scans and passes normal gait (<10 deg)
        self.assertFalse(should_gate_scan_for_slam(math.radians(3.0), math.radians(-4.5)))
        self.assertTrue(should_gate_scan_for_slam(math.radians(0.0), math.radians(15.0)))
        self.assertTrue(should_gate_scan_for_slam(math.radians(-12.5), math.radians(1.0)))

        # 2. slam_toolbox_params.yaml has crisp node spacing & front-only L1 loop-closure tuning
        cfg = yaml.safe_load((REPO_ROOT / "ros2_rviz" / "slam_toolbox_params.yaml").read_text())["slam_toolbox"]["ros__parameters"]
        self.assertGreaterEqual(float(cfg["minimum_travel_distance"]), 0.15)
        self.assertLessEqual(float(cfg["minimum_travel_distance"]), 0.25)
        self.assertLessEqual(float(cfg["angle_variance_penalty"]), 0.40)
        self.assertLessEqual(int(cfg["loop_match_minimum_chain_size"]), 3)
        self.assertLessEqual(float(cfg["loop_match_minimum_response_fine"]), 0.35)

        # 3. RETURN_HOME aligns to start_yaw and dwells 2.5s before DONE so slam_toolbox closes loop
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="belief", loop_close_dwell_sec=2.5)
        core.step(
            pose=(1.5, 2.0, math.pi),
            now_mono=1.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertAlmostEqual(core.start_yaw, math.pi, places=3)
        core.return_reason = "coverage_plateau_mapped"
        core._enter_return_home()

        # Arrive at start_xy facing 120 deg away -> aligns to start_yaw first!
        out_align = core.step(
            pose=(1.6, 2.0, 1.0),
            now_mono=20.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out_align["action"], "NAV_TO_POSE")
        self.assertAlmostEqual(out_align["yaw"], math.pi, places=3)
        ev_arr = core.on_nav_result("SUCCEEDED", now_mono=22.0, pose_xy=(1.6, 2.0))
        self.assertEqual(ev_arr["event"], "RETURN_HOME_ARRIVED_WAIT_LOOP_CLOSE")
        self.assertNotEqual(core.state, "DONE")

        # Now aligned to start_yaw -> enters 2.5s stationary dwell before DONE
        out_dw0 = core.step(
            pose=(1.6, 2.0, math.pi),
            now_mono=22.5,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out_dw0["action"], "CANCEL_NAV")
        out_dw1 = core.step(
            pose=(1.6, 2.0, math.pi),
            now_mono=24.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out_dw1["action"], "IDLE")
        out_done = core.step(
            pose=(1.6, 2.0, math.pi),
            now_mono=25.5,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out_done["action"], "DONE")
        self.assertTrue(core.completed_cleanly)

    def test_aligned_postmortem_belly_clear_door_orientation_consistency_reloc_and_pocket_fwd(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore
        from ros2_rviz.go2_safety_monitor import SafetyMonitorCore
        from vlm.exploration_core import compute_scan_to_map_consistency
        from vlm.semantic_map import clear_robot_footprint_on_fused_grid, fuse_lidar_vlm_occupancy_grid

        # 1. Inner-belly (<= 0.22 m) clears stray raw 100 pixel, while real raw wall at 0.28 m stays intact!
        w, h, res = 40, 40, 0.05
        orig = (-1.0, -1.0)
        src = [0] * (w * h)
        fused = [0] * (w * h)
        # Robot at (0.0, 0.0) -> cell (20, 20)
        # Stray raw pixel at (0.05, 0.0) -> cell (21, 20), dist = 0.075 m <= 0.22 m
        src[20 * w + 21] = 100
        fused[20 * w + 21] = 100
        # Real raw wall at (0.28, 0.0) -> cell (25, 20), dist = 0.275 m in (0.22, 0.32]
        src[20 * w + 25] = 100
        fused[20 * w + 25] = 100
        # VLM-only stamp at (-0.27, 0.0) -> cell (14, 20), src=0, fused=100, dist=0.275 m
        fused[20 * w + 14] = 100
        cleared = clear_robot_footprint_on_fused_grid(fused, src, w, h, res, orig, (0.0, 0.0))
        self.assertGreaterEqual(cleared, 2)
        self.assertEqual(fused[20 * w + 21], 0)   # stray under-belly speckle cleared!
        self.assertEqual(fused[20 * w + 14], 0)   # VLM stamp within 0.32 m cleared!
        self.assertEqual(fused[20 * w + 25], 100) # real raw wall beside shoulder preserved!

        # 2. fuse_lidar_vlm_occupancy_grid uses approach_pose fallback & never seals state='open' doors
        raw_g = np.zeros((60, 60), dtype=np.int8)
        raw_g[:, 30] = 100  # vertical wall at x=0.0
        lms = [
            # Closed door approached from South (approach_pose only, no approach_xy) -> wall must run East-West!
            {
                "label": "door", "category": "door", "state": "closed",
                "position_xy": [0.0, 1.0], "approach_pose": {"x": 0.0, "y": 0.0, "yaw": 1.57},
            },
            # Open door with stale glass_suspect=True -> must be CARVED open, NOT sealed!
            {
                "label": "door", "category": "door", "state": "open", "glass_suspect": True,
                "position_xy": [0.0, -1.0], "approach_pose": {"x": -1.0, "y": -1.0, "yaw": 0.0},
            },
        ]
        f_out, f_stats = fuse_lidar_vlm_occupancy_grid(
            raw_g.ravel().tolist(), 60, 60, 0.1, (-3.0, -3.0), landmarks=lms, hazard_zones=[]
        )
        fg = np.asarray(f_out, dtype=np.int8).reshape((60, 60))
        self.assertEqual(f_stats["open_doors_carved"], 1)
        self.assertEqual(f_stats["closed_doors_sealed"], 1)
        # Closed door at (0.0, 1.0) -> row 40, col 30: East-West bar marks (x=+0.4, y=1.0) -> col 34
        self.assertEqual(int(fg[40, 34]), 100)
        # Open door at (0.0, -1.0) -> row 20, col 30: carved free!
        self.assertEqual(int(fg[20, 30]), 0)

        # 3. compute_scan_to_map_consistency ignores rays into unmapped (-1) space beyond open doorway
        gw, gh, gres = 120, 120, 0.05
        g_map = np.full((gh, gw), -1, dtype=np.int16)  # mostly unmapped
        g_map[40:80, 20:60] = 0       # mapped room on left (x in [-2, 0])
        g_map[40:80, 20] = 100        # mapped back wall at x=-2.0
        # Robot at (-1.0, 0.0), yaw=0: left rays hit mapped wall at x=-2.0, front rays shoot into unmapped (-1) room!
        ang_min, ang_inc = -math.pi, math.radians(10.0)
        ranges = []
        for i in range(36):
            a = ang_min + i * ang_inc
            if abs(a) > 2.6:       # behind -> hits mapped wall at x=-2.0 (dist ~1.0m)
                ranges.append(1.0 / max(0.5, abs(math.cos(a))))
            elif abs(a) < 0.5:     # forward through doorway -> hits unmapped room at 3.5m (grid == -1)
                ranges.append(3.5)
            else:
                ranges.append(float("inf"))
        cons_open_door = compute_scan_to_map_consistency(
            ranges, ang_min, ang_inc, (-1.0, 0.0, 0.0), g_map.ravel().tolist(), gw, gh, gres, (-3.0, -3.0)
        )
        self.assertGreaterEqual(cons_open_door, 0.80)

        # 4. RELOCALIZE_FIRST has bounded 8.0s timeout in Nav2ExplorerCore
        grid_c, wc, hc, resc, origc = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(mode="belief")
        core.step(pose=(2.0, 2.0, 0.0), now_mono=1.0, grid_data=grid_c, grid_width=wc, grid_height=hc, grid_resolution=resc, grid_origin_xy=origc)
        core.ingest_vlm_beliefs({"loc_conf": 0.20, "beliefs": {"doors": [{"door_id": "d1", "xy": [4.0, 2.0], "approach_xy": [2.65, 2.0], "p_open": 0.85, "p_glass": 0.05, "n_vlm_obs": 2}]}})
        core.enqueue_door_candidate(door_xy=(4.0, 2.0), approach_xy=(2.65, 2.0), source="vlm_open_door", now_mono=2.0)
        core.state = "VERIFY_AND_ENTER_DOOR"
        core.active_door, _ = core.door_queue.pop_next((2.65, 2.0), 3.0)
        core.active_door_staging = (2.65, 2.0, 0.0)
        core.active_door_through = (4.85, 2.0, 0.0)
        core.door_substate = "WAIT_VLM"
        o_wait = core.step(pose=(2.65, 2.0, 0.0), now_mono=10.0, grid_data=grid_c, grid_width=wc, grid_height=hc, grid_resolution=resc, grid_origin_xy=origc, scan_consistency=0.25)
        self.assertIn("RELOCALIZE_FIRST", o_wait["reason"])
        o_after = core.step(pose=(2.65, 2.0, 0.0), now_mono=19.0, grid_data=grid_c, grid_width=wc, grid_height=hc, grid_resolution=resc, grid_origin_xy=origc, scan_consistency=0.25)
        self.assertNotIn("RELOCALIZE_FIRST", o_after["reason"])

        # 5. Open-space POCKET_ESCAPE executes guarded forward nudge (POCKET_ESCAPE_STEP_FWD) and aborts if front closes
        mon = SafetyMonitorCore()
        r0 = mon.step(now_mono=10.0, cmd_vel_nav=(0.0, 0.0, 0.0), cmd_vel_nav_stamp_mono=9.9, scan_front_min_m=1.40, scan_stamp_mono=9.9, odom_stamp_mono=9.9, pocket_escape_req=(1, 1))
        self.assertEqual(r0["reason"], "POCKET_ESCAPE_TURN_1")
        r1 = mon.step(now_mono=10.4, cmd_vel_nav=(0.0, 0.0, 0.0), cmd_vel_nav_stamp_mono=10.3, scan_front_min_m=1.40, scan_stamp_mono=10.3, odom_stamp_mono=10.3, pocket_escape_req=(1, 1))
        self.assertEqual(r1["reason"], "POCKET_ESCAPE_STEP_FWD")
        self.assertGreater(r1["cmd_vel"][0], 0.15)
        # If front suddenly drops below 0.65 m during step forward -> aborts immediately!
        r2 = mon.step(now_mono=10.6, cmd_vel_nav=(0.0, 0.0, 0.0), cmd_vel_nav_stamp_mono=10.5, scan_front_min_m=0.55, scan_stamp_mono=10.5, odom_stamp_mono=10.5, pocket_escape_req=(1, 1))
        self.assertEqual(r2["reason"], "POCKET_ESCAPE_FWD_ABORTED_OBSTACLE")
        self.assertEqual(r2["cmd_vel"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
