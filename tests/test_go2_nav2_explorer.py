#!/usr/bin/env python3
"""Unit tests for the 3-State Live SLAM + Nav2 Autonomous Explorer."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "ros2_rviz") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "ros2_rviz"))

from ros2_rviz.go2_nav2_explorer import (
    Nav2ExplorerCore,
    build_arg_parser,
    compute_door_staging_and_through,
    find_far_lidar_unknown_bearing,
    fuse_vlm_lidar_preferred_bearing,
    pull_goal_into_free_space,
)
from ros2_rviz.go2_rviz_bridge import MotionSafetyGuard


def _make_corridor_grid(width: int = 80, height: int = 40, res: float = 0.1, unknown_right: bool = True):
    """Create an 8m x 4m corridor grid: free in left half, unknown in right half (when unknown_right=True)."""
    grid = np.full((height, width), 100, dtype=np.int16)  # walls
    # Free corridor from y=1.0..3.0m (rows 10..30), x=0.5..4.5m (cols 5..45)
    grid[10:30, 5:45] = 0
    if unknown_right:
        # Unknown space beyond x=4.5m (cols 45..75)
        grid[10:30, 45:75] = -1
    return grid.flatten().tolist(), width, height, res, (0.0, 0.0)


class TestNav2SlamParams(unittest.TestCase):
    def test_yaml_valid_and_configured_for_live_slam(self) -> None:
        cfg_path = REPO_ROOT / "ros2_rviz" / "nav2_go2_slam_params.yaml"
        self.assertTrue(cfg_path.exists())
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertNotIn("amcl", cfg)
        self.assertNotIn("map_server", cfg)
        static_layer = cfg["global_costmap"]["global_costmap"]["ros__parameters"]["static_layer"]
        self.assertEqual(static_layer["map_topic"], "/go2/fused_map")
        self.assertTrue(static_layer["map_subscribe_transient_local"])
        self.assertEqual(static_layer["combination_method"], 1)
        plugins = cfg["global_costmap"]["global_costmap"]["ros__parameters"]["plugins"]
        self.assertLess(plugins.index("obstacle_layer"), plugins.index("static_layer"))
        # Live-SLAM exploration BT must NEVER contain blind BackUp; clearing both costmaps is allowed
        # because /go2/fused_map static_layer (TRANSIENT_LOCAL) preserves VLM virtual walls.
        import xml.etree.ElementTree as ET
        bt_path = Path(cfg["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"])
        self.assertTrue(bt_path.exists())
        bt_root = ET.parse(bt_path).getroot()
        tags = {elem.tag for elem in bt_root.iter()}
        self.assertNotIn("BackUp", tags)
        clear_svcs = [elem.attrib.get("service_name", "") for elem in bt_root.iter("ClearEntireCostmap")]
        self.assertTrue(any("local_costmap" in s for s in clear_svcs))
        self.assertTrue(any("global_costmap" in s for s in clear_svcs))
        planner = cfg["planner_server"]["ros__parameters"]["GridBased"]
        self.assertEqual(planner["plugin"], "nav2_navfn_planner/NavfnPlanner")
        self.assertLessEqual(float(planner["tolerance"]), 0.75)
        self.assertTrue(planner["allow_unknown"])
        prog = cfg["controller_server"]["ros__parameters"]["progress_checker"]
        self.assertGreaterEqual(prog["movement_time_allowance"], 5.0)
        self.assertLessEqual(prog["movement_time_allowance"], 8.0)


class TestNav2ExplorerHelpers(unittest.TestCase):
    def test_arg_parser_defaults_unlimited_duration_and_5pct_battery(self) -> None:
        args = build_arg_parser().parse_args([])
        self.assertEqual(args.max_duration_sec, 0.0)
        self.assertEqual(args.min_battery_soc, 5.0)
        self.assertFalse(args.dry_run)

    def test_door_staging_and_through_geometry(self) -> None:
        staging, through = compute_door_staging_and_through(
            door_xy=(5.0, 2.0),
            approach_xy=(3.0, 2.0),
            robot_xy=(3.0, 2.0),
            staging_dist_m=0.95,
            through_dist_m=1.50,
        )
        self.assertAlmostEqual(staging[0], 4.05, places=3)
        self.assertAlmostEqual(staging[1], 2.0, places=3)
        self.assertAlmostEqual(staging[2], 0.0, places=3)
        self.assertAlmostEqual(through[0], 6.50, places=3)
        self.assertAlmostEqual(through[1], 2.0, places=3)
        self.assertAlmostEqual(through[2], 0.0, places=3)

    def test_fuse_vlm_lidar_floor_path_bearing(self) -> None:
        # 1. Both agree within 65 deg -> weighted circular fusion between LiDAR (0.0) and VLM (0.40)
        b = fuse_vlm_lidar_preferred_bearing(
            0.0,
            robot_yaw=0.10,
            vlm_guidance={"floor_area_frac": 0.25, "floor_path_bearing_rad": 0.30},
        )
        self.assertIsNotNone(b)
        self.assertGreater(b, 0.15)
        self.assertLess(b, 0.35)
        # 2. Strong VLM open floor aisle (>= 0.26) overrides conflicting LiDAR ray
        b2 = fuse_vlm_lidar_preferred_bearing(
            math.pi,
            robot_yaw=0.0,
            vlm_guidance={"floor_area_frac": 0.32, "floor_path_bearing_rad": 0.05},
        )
        self.assertAlmostEqual(b2, 0.05, places=3)
        # 3. Low floor_area (< 0.18) falls back cleanly to LiDAR bearing
        b3 = fuse_vlm_lidar_preferred_bearing(
            0.80,
            robot_yaw=0.0,
            vlm_guidance={"floor_area_frac": 0.05, "floor_path_bearing_rad": -0.5},
        )
        self.assertAlmostEqual(b3, 0.80, places=3)

    def test_far_lidar_unknown_bearing(self) -> None:
        # 5 rays from -1.0 to +1.0 rad; index 3 (+0.5 rad) is 6.5m clear
        ranges = [1.2, 1.5, 2.0, 6.5, 1.8]
        b = find_far_lidar_unknown_bearing(ranges, angle_min=-1.0, angle_inc=0.5, robot_yaw=0.2)
        self.assertIsNotNone(b)
        self.assertAlmostEqual(b, 0.7, places=3)
        # Enclosed -> None
        self.assertIsNone(find_far_lidar_unknown_bearing([1.0, 1.2, 1.5], -0.5, 0.5, 0.0))


class TestNav2ExplorerCore(unittest.TestCase):
    def test_frontier_dispatch_and_unlimited_duration(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(max_duration_sec=0.0, min_battery_soc=5.0)

        out = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out["action"], "NAV_TO_POSE")
        self.assertEqual(out["kind"], "frontier")
        self.assertGreater(out["xy"][0], 3.5)

        # Even 1 hour later (3610s), unlimited duration stays in EXPLORE_FRONTIER
        out_later = core.step(
            pose=(1.6, 2.0, 0.0),
            now_mono=3610.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(core.state, "EXPLORE_FRONTIER")
        self.assertNotEqual(out_later["action"], "DONE")

    def test_optional_max_duration_triggers_return_home(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(max_duration_sec=120.0)
        core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=100.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        # Move away from start_xy so RETURN_HOME dispatches a Nav2 goal
        out = core.step(
            pose=(4.0, 2.0, 0.0),
            now_mono=225.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(core.state, "RETURN_HOME")
        self.assertEqual(out["action"], "NAV_TO_POSE")
        self.assertEqual(out["kind"], "return_home")
        self.assertEqual(out["xy"], (1.5, 2.0))

    def test_low_battery_below_5pct_triggers_return_home(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(max_duration_sec=0.0, min_battery_soc=5.0)
        core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            battery_soc=80.0,
        )
        out = core.step(
            pose=(4.0, 2.0, 0.0),
            now_mono=50.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            battery_soc=4.5,
        )
        self.assertEqual(core.state, "RETURN_HOME")
        self.assertEqual(out["action"], "NAV_TO_POSE")
        self.assertEqual(out["kind"], "return_home")
        self.assertIn("low_battery", out["reason"])

    def test_hard_imu_tilt_and_overhead_guards_outrank_nav2(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore()
        core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertTrue(core.nav_busy)

        out_tilt = core.step(
            pose=(2.0, 2.0, 0.0),
            now_mono=11.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            tilt_deg=17.5,
        )
        self.assertEqual(out_tilt["action"], "EMERGENCY_STOP")
        self.assertFalse(core.nav_busy)

        # Resume and trigger overhead canopy guard
        core.step(
            pose=(2.0, 2.0, 0.0),
            now_mono=12.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        prev_goal = core.active_goal_xy
        out_oh = core.step(
            pose=(2.1, 2.0, 0.0),
            now_mono=13.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            overhead_alert=True,
        )
        self.assertEqual(out_oh["action"], "OVERHEAD_ABORT")
        self.assertFalse(core.nav_busy)
        self.assertTrue(core.blacklist.is_blocked(prev_goal, 13.5))

    def test_nav_abort_blacklists_frontier(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore()
        out = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        goal_xy = out["xy"]
        ev = core.on_nav_result("ABORTED", now_mono=15.0)
        self.assertEqual(ev["event"], "FRONTIER_BLACKLISTED")
        self.assertTrue(core.blacklist.is_blocked(goal_xy, 16.0))

    def test_door_queue_verify_open_and_enter_then_resume_explore(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=False)
        core = Nav2ExplorerCore(no_frontier_sec_threshold=2.0)
        core.enqueue_door_candidate(
            door_xy=(4.0, 2.0),
            approach_xy=(2.5, 2.0),
            gap_width_m=1.0,
            now_mono=10.0,
        )

        # No frontiers for 2.5s -> switches to VERIFY_AND_ENTER_DOOR
        core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        out_sw = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=12.5,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(core.state, "VERIFY_AND_ENTER_DOOR")
        self.assertEqual(out_sw["action"], "CANCEL_NAV")

        # Next tick dispatches Nav2 staging goal at (2.65, 2.0, yaw=0.0) (DOOR_STAGING_DIST_M = 1.35m)
        out_stg = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=13.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out_stg["action"], "NAV_TO_POSE")
        self.assertEqual(out_stg["kind"], "door_staging")
        self.assertAlmostEqual(out_stg["xy"][0], 2.65, places=2)

        # Staging succeeds -> WAIT_VLM -> REQUEST_VLM
        ev = core.on_nav_result("SUCCEEDED", now_mono=16.0)
        self.assertEqual(ev["event"], "DOOR_STAGING_ARRIVED")
        out_req = core.step(
            pose=(2.65, 2.0, 0.0),
            now_mono=16.5,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_seq=5,
        )
        self.assertEqual(out_req["action"], "REQUEST_VLM")

        # Fresh VLM frame #6 (View 1) sees OPEN -> DoorVerifyController requests View 2 (12 deg shift)
        vlm_open = {
            "front_door_state": "open",
            "front_door_material": "solid",
            "front_door_conf": 0.92,
            "glass_door_ahead": False,
            "closed_door_ahead": False,
        }
        gap_ok = {
            "gap_found": True,
            "gap_width_m": 1.0,
            "narrow_front_m": 2.5,
            "front_bumper_blocked": False,
        }
        out_v1 = core.step(
            pose=(2.65, 2.0, 0.0),
            now_mono=18.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_seq=6,
            vlm_guidance=vlm_open,
            doorway_gap=gap_ok,
        )
        # Either immediate PASS (1-view solid) or SHIFTING_VIEW_2 (2-view verification)
        if out_v1["action"] == "CMD_VEL":
            # Complete shift -> REQUEST_VLM -> View 2 confirms OPEN -> NAV_TO_POSE
            target_yaw = core.door_verifier.view2_target_yaw
            core.on_nav_result("SUCCEEDED", now_mono=18.5, pose_xy=(2.65, 2.0))
            out_req2 = core.step(
                pose=(2.65, 2.0, target_yaw),
                now_mono=19.0,
                grid_data=grid,
                grid_width=w,
                grid_height=h,
                grid_resolution=res,
                grid_origin_xy=orig,
                vlm_seq=6,
                vlm_guidance=vlm_open,
                doorway_gap=gap_ok,
            )
            self.assertEqual(out_req2["action"], "REQUEST_VLM")
            out_pass = core.step(
                pose=(2.65, 2.0, target_yaw),
                now_mono=20.0,
                grid_data=grid,
                grid_width=w,
                grid_height=h,
                grid_resolution=res,
                grid_origin_xy=orig,
                vlm_seq=7,
                vlm_guidance=vlm_open,
                doorway_gap=gap_ok,
            )
        else:
            out_pass = out_v1

        self.assertEqual(out_pass["action"], "NAV_TO_POSE")
        self.assertEqual(out_pass["kind"], "door_through")
        self.assertAlmostEqual(out_pass["xy"][0], 5.50, places=2)
        self.assertIn("mark_open_door", out_pass)

        # Nav2 finishes driving through doorway -> marks entered and resumes EXPLORE_FRONTIER!
        ev_ent = core.on_nav_result("SUCCEEDED", now_mono=22.0)
        self.assertEqual(ev_ent["event"], "DOOR_ENTERED")
        self.assertEqual(core.state, "EXPLORE_FRONTIER")

    def test_door_verify_closed_glass_stamps_virtual_wall_and_skips(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=False)
        core = Nav2ExplorerCore(no_frontier_sec_threshold=1.0)
        core.enqueue_door_candidate(door_xy=(4.0, 2.0), approach_xy=(2.5, 2.0), now_mono=10.0)
        core.step(pose=(3.05, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(3.05, 2.0, 0.0), now_mono=11.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        # Already at staging -> cancels nav -> WAIT_VLM -> REQUEST_VLM
        core.step(pose=(3.05, 2.0, 0.0), now_mono=12.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(3.05, 2.0, 0.0), now_mono=12.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=10)

        vlm_glass = {
            "front_door_state": "closed",
            "front_door_material": "glass",
            "front_door_conf": 0.90,
            "glass_door_ahead": True,
            "closed_door_ahead": True,
        }
        gap_ok = {
            "gap_found": True,
            "gap_width_m": 1.0,
            "narrow_front_m": 2.5,
            "front_bumper_blocked": False,
        }
        out_rej = core.step(
            pose=(3.05, 2.0, 0.0),
            now_mono=14.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_seq=11,
            vlm_guidance=vlm_glass,
            doorway_gap=gap_ok,
        )
        self.assertEqual(out_rej["action"], "DOOR_REJECTED")
        self.assertIn("mark_closed_door", out_rej)
        self.assertEqual(core.door_queue.pending_count(), 0)

    def test_committed_frontier_never_ping_pongs_until_mapped_or_arrived(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(max_duration_sec=0.0)
        out1 = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out1["action"], "NAV_TO_POSE")
        committed_xy = out1["xy"]

        # Even if a completely different preferred LiDAR bearing points backwards, active Nav2 goal is NEVER preempted!
        out2 = core.step(
            pose=(1.7, 2.0, 0.0),
            now_mono=14.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            preferred_lidar_bearing_rad=math.pi,
        )
        self.assertEqual(out2["action"], "WAIT_NAV")
        self.assertEqual(core.active_goal_xy, committed_xy)

        # Once Go2 arrives within 0.90m (or goal's unknown cells are mapped), it cleanly picks a new goal!
        grid_mapped, _, _, _, _ = _make_corridor_grid(unknown_right=False)
        out3 = core.step(
            pose=(2.0, 2.0, 0.0),
            now_mono=18.0,
            grid_data=grid_mapped,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertIsNone(core.active_goal_xy)
        self.assertNotEqual(out3["action"], "NAV_TO_POSE")

    def test_vlm_hazard_stop_and_person_yield_pause_nav2(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore()
        out = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out["action"], "NAV_TO_POSE")
        prev_goal = out["xy"]

        # Direct person in front -> VLM_PERSON_YIELD pauses Nav2 cleanly
        out_p = core.step(
            pose=(1.8, 2.0, 0.0),
            now_mono=11.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_guidance={"person_blocking": True},
        )
        self.assertEqual(out_p["action"], "VLM_PERSON_YIELD")
        self.assertFalse(core.nav_busy)

        # Hazard directly ahead -> VLM_HAZARD_HOLD cancels & blacklists active frontier
        core.step(
            pose=(1.8, 2.0, 0.0),
            now_mono=12.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        out_h = core.step(
            pose=(1.8, 2.0, 0.0),
            now_mono=13.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_guidance={"hazard_stop": True},
        )
        self.assertEqual(out_h["action"], "VLM_HAZARD_HOLD")
        self.assertTrue(core.blacklist.is_blocked(prev_goal, 13.5))

    def test_vlm_known_doors_ingest_revalidation_and_summary(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=False)
        core = Nav2ExplorerCore(no_frontier_sec_threshold=1.0)
        scene = {
            "known_open_doors": [{"id": 7, "position_xy": [4.0, 2.0], "approach_xy": [2.5, 2.0]}],
            "known_closed_doors": [{"id": 7, "position_xy": [4.0, 2.0]}],
        }
        added = core.ingest_vlm_scene_doors(scene, (1.5, 2.0), now_mono=10.0)
        self.assertEqual(len(added), 1)

        # Switch to door queue -> pop_next re-validates against known_closed_xys and skips it!
        core.step(pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(1.5, 2.0, 0.0), now_mono=11.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(core.state, "VERIFY_AND_ENTER_DOOR")

        out_pop = core.step(pose=(1.5, 2.0, 0.0), now_mono=12.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(out_pop["reason"], "DOOR_QUEUE_EMPTY")
        summary = core.get_summary(15.0)
        self.assertEqual(summary["doors_total"], 1)
        self.assertEqual(summary["doors_failed"], 1)
        self.assertEqual(summary["visited_targets_count"], 1)

    def test_low_scan_consistency_blocks_door_crossing(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=False)
        core = Nav2ExplorerCore(no_frontier_sec_threshold=1.0)
        core.enqueue_door_candidate(door_xy=(4.0, 2.0), approach_xy=(2.5, 2.0), now_mono=10.0)
        core.step(pose=(3.05, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(3.05, 2.0, 0.0), now_mono=11.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(3.05, 2.0, 0.0), now_mono=12.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(3.05, 2.0, 0.0), now_mono=12.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=1)

        # Even if VLM says OPEN, low scan_consistency=0.20 (<0.45) refuses door crossing!
        out = core.step(
            pose=(3.05, 2.0, 0.0),
            now_mono=13.5,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_seq=2,
            vlm_guidance={"front_door_state": "open", "front_door_material": "solid", "front_door_conf": 0.95},
            doorway_gap={"gap_found": True, "gap_width_m": 1.0, "narrow_front_m": 2.5, "front_bumper_blocked": False},
            scan_consistency=0.20,
        )
        self.assertEqual(out["action"], "DOOR_REJECTED")
        self.assertIn("scan_to_map", out["reason"].lower())

    def test_proprioceptive_rear_contact_and_forward_glass_bump_guards(self) -> None:
        g = MotionSafetyGuard()
        # 1. Rear movement stall (>= 0.75s with actual_vx ~ 0) clamps reverse vx -> 0
        vx, _, _, rev, _ = g.evaluate(-0.20, 0.0, 0.0, 10.0, actual_vx=-0.01)
        self.assertAlmostEqual(vx, -0.20)
        self.assertIsNone(rev)
        vx, _, _, rev, _ = g.evaluate(-0.20, 0.0, 0.0, 10.8, actual_vx=-0.01)
        self.assertEqual(vx, 0.0)
        self.assertIsNotNone(rev)
        self.assertEqual(rev["reason"], "rear_movement_stall")
        # Reverse lockout blocks immediate further reversing
        vx_lock, _, _, _, _ = g.evaluate(-0.20, 0.0, 0.0, 11.5, actual_vx=0.0)
        self.assertEqual(vx_lock, 0.0)

        # 2. Rear foot-force imbalance contact (>= 0.30s) triggers faster than movement stall
        g2 = MotionSafetyGuard()
        g2.evaluate(-0.20, 0.0, 0.0, 20.0, actual_vx=-0.02, foot_forces=[20.0, 20.0, 95.0, 95.0])
        vx2, _, _, rev2, _ = g2.evaluate(-0.20, 0.0, 0.0, 20.35, actual_vx=-0.02, foot_forces=[20.0, 20.0, 95.0, 95.0])
        self.assertEqual(vx2, 0.0)
        self.assertIsNotNone(rev2)
        self.assertEqual(rev2["reason"], "rear_force_contact")

        # 3. Forward stall vs clear front LiDAR (>= 1.35s straight) proves glass door barrier
        g3 = MotionSafetyGuard()
        g3.evaluate(0.30, 0.0, 0.0, 30.0, actual_vx=0.01, actual_vyaw=0.0, front_lidar_m=3.5)
        vx3, _, _, _, fwd3 = g3.evaluate(0.30, 0.0, 0.0, 31.40, actual_vx=0.01, actual_vyaw=0.0, front_lidar_m=3.5)
        self.assertEqual(vx3, 0.0)
        self.assertIsNotNone(fwd3)
        self.assertEqual(fwd3["reason"], "glass_bump_stall")

        # 3b. Curved turn (vx=0.23, vyaw=-0.50, actual_vyaw=-0.46) must NEVER false-trigger glass stall!
        g_turn = MotionSafetyGuard()
        g_turn.evaluate(0.23, 0.0, -0.50, 35.0, actual_vx=0.0, actual_vyaw=-0.46, front_lidar_m=3.5)
        vx_t, _, _, _, fwd_t = g_turn.evaluate(0.23, 0.0, -0.50, 37.0, actual_vx=0.0, actual_vyaw=-0.46, front_lidar_m=3.5)
        self.assertAlmostEqual(vx_t, 0.23)
        self.assertIsNone(fwd_t)

        # 4. Forward legs snag against close obstacle / locked door (< 0.85m) -> front_legs_stall
        g4 = MotionSafetyGuard()
        g4.evaluate(0.30, 0.0, 0.0, 40.0, actual_vx=0.01, actual_vyaw=0.0, front_lidar_m=0.45)
        vx4, _, _, _, fwd4 = g4.evaluate(0.30, 0.0, 0.0, 41.05, actual_vx=0.01, actual_vyaw=0.0, front_lidar_m=0.45)
        self.assertEqual(vx4, 0.0)
        self.assertIsNotNone(fwd4)
        self.assertEqual(fwd4["reason"], "front_legs_stall")

    def test_symmetric_escape_and_locked_door_does_not_retry_forever(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=False)
        core = Nav2ExplorerCore(no_frontier_sec_threshold=1.0)
        core.enqueue_door_candidate(door_xy=(4.0, 2.0), approach_xy=(2.5, 2.0), now_mono=10.0)
        core.enqueue_door_candidate(door_xy=(4.0, 5.0), approach_xy=(2.5, 5.0), now_mono=10.0)
        core.enqueue_door_candidate(door_xy=(4.0, -1.5), approach_xy=(2.5, -1.5), now_mono=10.0)

        # Enter VERIFY_AND_ENTER_DOOR and pop door #1
        core.step(pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(1.5, 2.0, 0.0), now_mono=11.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        out_stg1 = core.step(pose=(1.5, 2.0, 0.0), now_mono=12.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(out_stg1["kind"], "door_staging")

        # Rear contact while staging door #1 -> step FORWARD (+escape_vx) AND fail active_door immediately!
        out_rear = core.step(pose=(1.5, 2.0, 0.0), now_mono=13.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, rear_blocked=True)
        self.assertEqual(out_rear["action"], "REAR_BLOCKED_REPLAN")
        self.assertGreater(out_rear["escape_vx"], 0.0)
        self.assertIsNone(core.active_door)

        # Pop door #2 -> front_legs_stall -> step BACKWARD (-escape_vx) AND fail active_door immediately!
        core.step(pose=(1.5, 2.0, 0.0), now_mono=14.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertIsNotNone(core.active_door)
        out_front = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=15.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            forward_stall=True,
            forward_stall_reason="front_legs_stall",
        )
        self.assertEqual(out_front["action"], "FRONT_STALL_ESCAPE")
        self.assertLess(out_front["escape_vx"], 0.0)
        self.assertIsNone(core.active_door)

        # Pop door #3 -> distance-scaled staging timeout fails door #3 cleanly instead of stalling forever!
        core.step(pose=(1.5, 2.0, 0.0), now_mono=16.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertIsNotNone(core.active_door)
        out_to = core.step(pose=(1.5, 2.0, 0.0), now_mono=45.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(out_to["action"], "CANCEL_NAV")
        self.assertIn("STAGING_TIMEOUT", out_to["reason"])
        self.assertIsNone(core.active_door)

    def test_vlm_glass_shield_physical_bump_and_rear_blocked_replan(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore()
        out = core.step(
            pose=(1.5, 2.0, 0.0),
            now_mono=10.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertEqual(out["action"], "NAV_TO_POSE")
        goal1 = out["xy"]

        # VLM sees closed glass door ahead in direction of active frontier -> stops, blacklists & stamps virtual wall
        out_vlm = core.step(
            pose=(2.0, 2.0, 0.0),
            now_mono=11.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            vlm_guidance={"glass_door_ahead": True, "closed_door_ahead": True},
        )
        self.assertEqual(out_vlm["action"], "GLASS_BARRIER_STOP")
        self.assertIn("mark_closed_door", out_vlm)
        self.assertTrue(core.blacklist.is_blocked(goal1, 11.5))

        # Physical forward glass-bump stall -> GLASS_BUMP_PROVEN + stamps virtual wall 0.50m ahead
        out_bump = core.step(
            pose=(2.0, 2.0, 0.0),
            now_mono=12.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            forward_stall=True,
        )
        self.assertEqual(out_bump["action"], "GLASS_BUMP_PROVEN")
        self.assertAlmostEqual(out_bump["mark_closed_door"]["door_xy"][0], 2.50, places=2)

        # Proprioceptive rear contact/stall -> REAR_BLOCKED_REPLAN
        out_rear = core.step(
            pose=(2.0, 2.0, 0.0),
            now_mono=13.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            rear_blocked=True,
        )
        self.assertEqual(out_rear["action"], "REAR_BLOCKED_REPLAN")

    def test_pull_goal_into_free_space_avoids_edge_and_walls(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        # Edge goal at x=4.45m (right on the -1 unknown boundary at col 45)
        safe_x, safe_y = pull_goal_into_free_space(grid, w, h, res, orig, (4.45, 2.0), (1.5, 2.0), pullback_m=0.55)
        self.assertLess(safe_x, 4.10)
        self.assertGreater(safe_x, 3.30)
        self.assertAlmostEqual(safe_y, 2.0, places=2)
        # Resulting cell must be strictly free (0)
        c = int(math.floor((safe_x - orig[0]) / res))
        r = int(math.floor((safe_y - orig[1]) / res))
        self.assertEqual(grid[r * w + c], 0)

    def test_stuck_pocket_escape_after_two_same_spot_aborts(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore()
        core.step(pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.on_nav_result("ABORTED", now_mono=12.0, pose_xy=(1.5, 2.0))
        # First abort does NOT trigger pocket escape yet
        out1 = core.step(pose=(1.55, 2.0, 0.0), now_mono=13.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertNotEqual(out1["action"], "STUCK_POCKET_ESCAPE")

        # Simulate a second abort from the exact same spot -> triggers STUCK_POCKET_ESCAPE!
        core.active_goal_xy = (3.8, 2.0)
        core.active_goal_kind = "frontier"
        core.nav_busy = True
        core.on_nav_result("ABORTED", now_mono=15.0, pose_xy=(1.60, 2.0))
        out2 = core.step(pose=(1.60, 2.0, 0.0), now_mono=16.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(out2["action"], "STUCK_POCKET_ESCAPE")
        self.assertLess(out2["escape_vx"], 0.0)
        self.assertGreater(out2["turn_sec"], 0.0)

    def test_vlm_keyframe_dwell_single_stationary_frame_and_fast_cap(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore(enable_periodic_vlm_dwell=True)
        # Initial goal at x=1.5 starts immediately (no dwell at t=0)
        out0 = core.step(pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=5)
        self.assertEqual(out0["action"], "NAV_TO_POSE")
        core.on_nav_result("SUCCEEDED", now_mono=20.0, pose_xy=(6.2, 2.0))
        # Moved 4.7m (>= 4.5m) -> triggers crisp vlm_seq-synchronized dwell with cancel_nav=True & request_vlm=True!
        out_dwell = core.step(pose=(6.2, 2.0, 0.0), now_mono=21.0, now_unix=1021.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=5)
        self.assertEqual(out_dwell["action"], "VLM_KEYFRAME_DWELL")
        self.assertTrue(out_dwell["cancel_nav"])
        self.assertTrue(out_dwell["request_vlm"])
        # Stale in-flight moving frame #6 (captured at 1019.0 BEFORE Go2 stopped at 1021.0) MUST be skipped!
        out_skip = core.step(pose=(6.2, 2.0, 0.0), now_mono=22.0, now_unix=1022.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=6, vlm_capture_unix=1019.0)
        self.assertEqual(out_skip["action"], "VLM_KEYFRAME_DWELL")
        self.assertIn("SKIP_MOVING_FRAME", out_skip["reason"])
        self.assertTrue(out_skip["request_vlm"])
        # Still waiting at +3.5s while truly stationary frame #7 is inferring
        out_hold = core.step(pose=(6.2, 2.0, 0.0), now_mono=24.5, now_unix=1024.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=6, vlm_capture_unix=1019.0)
        self.assertEqual(out_hold["action"], "VLM_KEYFRAME_DWELL")
        self.assertFalse(out_hold["request_vlm"])
        # Truly stationary frame #7 arrives -> exits dwell IMMEDIATELY even if pending_hold_count=2 (no 16s double wait!)
        out_done = core.step(pose=(6.2, 2.0, 0.0), now_mono=25.5, now_unix=1025.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig, vlm_seq=7, vlm_capture_unix=1022.1, pending_hold_count=2)
        self.assertNotEqual(out_done["action"], "VLM_KEYFRAME_DWELL")

    def test_door_pos_dedup_wall_break_cap_and_abort_switch_to_doors(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=True)
        core = Nav2ExplorerCore()
        # Position-only dedup rejects duplicate within 1.8m even with flipped normal!
        id1 = core.enqueue_door_candidate((2.0, 2.0), (1.0, 2.0), door_normal_yaw=0.0, source="map_wall_break")
        id_dup = core.enqueue_door_candidate((2.1, 2.1), (3.0, 2.0), door_normal_yaw=math.pi, source="map_wall_break")
        self.assertIsNotNone(id1)
        self.assertIsNone(id_dup)
        # Out-of-range width rejected for map_wall_break
        self.assertIsNone(core.enqueue_door_candidate((8.0, 8.0), (7.0, 8.0), gap_width_m=1.60, source="map_wall_break"))
        # Cap map_wall_break at 4 pending so noisy wall breaks don't clog the door queue
        for i in range(1, 12):
            core.enqueue_door_candidate((2.0 + i * 3.0, 6.0), (1.0 + i * 3.0, 6.0), gap_width_m=0.95, source="map_wall_break")
        self.assertEqual(core.door_queue.pending_count(), 4)

        # After 4 consecutive frontier aborts with queued doors -> switches early to VERIFY_AND_ENTER_DOOR!
        core._consec_frontier_aborts = 4
        out_sw = core.step(pose=(1.5, 2.0, 0.0), now_mono=30.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(core.state, "VERIFY_AND_ENTER_DOOR")
        self.assertEqual(out_sw["reason"], "FRONTIER_ABORTS_SWITCH_TO_DOORS")

    def test_all_mapped_returns_home_and_completes(self) -> None:
        grid, w, h, res, orig = _make_corridor_grid(unknown_right=False)
        core = Nav2ExplorerCore(no_frontier_sec_threshold=2.0)
        # Start at (1.5, 2.0), move to (4.0, 2.0)
        core.step(pose=(1.5, 2.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        core.step(pose=(4.0, 2.0, 0.0), now_mono=12.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(core.state, "RETURN_HOME")

        out_ret = core.step(pose=(4.0, 2.0, 0.0), now_mono=13.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(out_ret["action"], "NAV_TO_POSE")
        self.assertEqual(out_ret["kind"], "return_home")
        self.assertEqual(out_ret["xy"], (1.5, 2.0))

        # Arrive within 1.5m of start_xy -> DONE
        out_done = core.step(pose=(1.8, 2.0, math.pi), now_mono=25.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig)
        self.assertEqual(out_done["action"], "DONE")
        self.assertEqual(core.state, "DONE")

    def test_vlm_floor_path_3d_ray_and_stationary_static_confirmation(self) -> None:
        import tempfile
        from pathlib import Path
        from ros2_rviz.go2_vlm_node import compute_vlm_floor_path_ray
        from vlm.semantic_map import SemanticMapStore

        # Below min_area_frac returns None
        self.assertIsNone(compute_vlm_floor_path_ray((0.0, 0.0, 0.0), {"polygon_area_fraction": 0.08}))
        # Straight-ahead 35% floor_path emits a forward map-frame ray
        ray = compute_vlm_floor_path_ray(
            (1.0, 2.0, 0.0),
            {"polygon_area_fraction": 0.35, "polygon_normalized": [[0.3, 0.9], [0.7, 0.9], [0.5, 0.5]]},
        )
        self.assertIsNotNone(ray)
        self.assertGreater(ray["end_xy"][0], ray["start_xy"][0] + 1.0)
        self.assertAlmostEqual(ray["area_pct"], 35.0, places=1)

        with tempfile.TemporaryDirectory() as td:
            store = SemanticMapStore(Path(td) / "sem.yaml", min_confirm_observations=2)
            # Moving shot still holds 1/2?
            e_move = store.upsert_landmark(
                "table", (3.0, 1.0), (1.0, 1.0), confidence=0.88, dist_source="lidar_fused", stationary_confirm=False
            )
            self.assertTrue(e_move.get("pending_confirmation"))
            # Stationary crisp dwell shot confirms high-confidence LiDAR-grounded table immediately!
            e_stat = store.upsert_landmark(
                "table", (6.0, 1.0), (4.0, 1.0), confidence=0.88, dist_source="lidar_fused", stationary_confirm=True
            )
            self.assertFalse(e_stat.get("pending_confirmation"))
            self.assertEqual(len(store.landmarks), 1)

    def test_nav2_params_bt_and_foxglove_layout_consistency(self) -> None:
        import json
        from pathlib import Path
        import yaml

        root = Path(__file__).resolve().parent.parent
        params = yaml.safe_load((root / "ros2_rviz" / "nav2_go2_slam_params.yaml").read_text(encoding="utf-8"))
        self.assertEqual(params["controller_server"]["ros__parameters"]["progress_checker"]["movement_time_allowance"], 6.0)
        gc = params["global_costmap"]["global_costmap"]["ros__parameters"]
        lc = params["local_costmap"]["local_costmap"]["ros__parameters"]
        self.assertEqual(gc["footprint"], lc["footprint"])
        self.assertGreater(gc["inflation_layer"]["inflation_radius"], 0.42)
        self.assertGreater(lc["inflation_layer"]["inflation_radius"], 0.42)

        import xml.etree.ElementTree as ET
        bt_root = ET.parse(root / "ros2_rviz" / "go2_slam_explore_bt.xml").getroot()
        bt_tags = {elem.tag for elem in bt_root.iter()}
        self.assertNotIn("BackUp", bt_tags)
        rec_nodes = [e for e in bt_root.iter("RecoveryNode") if e.attrib.get("name") == "NavigateRecovery"]
        self.assertEqual(len(rec_nodes), 1)
        self.assertEqual(rec_nodes[0].attrib.get("number_of_retries"), "1")

        layout = json.loads((root / "ros2_rviz" / "go2_foxglove_layout.json").read_text(encoding="utf-8"))
        topics = layout["configById"]["3D!go2_slam"]["topics"]
        self.assertFalse(topics["/map"]["visible"])
        self.assertTrue(topics["/go2/fused_map"]["visible"])
        self.assertTrue(topics["/go2/vlm/markers"]["visible"])
        self.assertTrue(topics["/go2/explore/markers"]["visible"])
        self.assertEqual(
            layout["configById"]["Image!go2_vlm_hud"]["imageMode"]["imageTopic"],
            "/go2/vlm/annotated_image/compressed",
        )


if __name__ == "__main__":
    unittest.main()
