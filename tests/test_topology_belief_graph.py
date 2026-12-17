#!/usr/bin/env python3
"""Unit tests for TopologicalBeliefGraph, multi-hop RETURN_HOME, 4-arm ablation, and LiDAR dome safety."""

from __future__ import annotations

import math
import unittest

from ros2_rviz.go2_nav2_explorer import (
    Nav2ExplorerCore,
    build_arg_parser,
    detect_doorway_frontier_through_pose,
)
from ros2_rviz.go2_safety_monitor import SafetyMonitorCore, _front_min_from_ranges
from scripts.generate_paper_metrics import infer_mode_from_name
from vlm.belief_state import DoorBelief
from vlm.topology_belief_graph import (
    PORTAL_BLOCKED,
    PORTAL_OPEN,
    PORTAL_UNCERTAIN,
    TopologicalBeliefGraph,
    binary_entropy,
)


def _make_grid(w: int = 80, h: int = 80, res: float = 0.25, orig=(-2.0, -2.0), default: int = 0):
    return [default] * (w * h), w, h, res, orig


class TestLidarDomeSafety(unittest.TestCase):
    def test_front_lidar_clamp_protects_036m_dome_and_slows_smoothly(self) -> None:
        mon = SafetyMonitorCore()
        self.assertGreaterEqual(mon.front_stop_dist_m, 0.46)
        self.assertGreater(mon.front_slow_dist_m, mon.front_stop_dist_m)

        # At 0.44 m (8 cm ahead of +0.36 m dome) -> hard clamp vx=0!
        out_stop = mon.step(
            now_mono=10.0,
            cmd_vel_nav=(0.35, 0.0, 0.2),
            cmd_vel_nav_stamp_mono=9.9,
            scan_front_min_m=0.44,
            scan_stamp_mono=9.9,
            odom_stamp_mono=9.9,
        )
        self.assertEqual(out_stop["cmd_vel"][0], 0.0)
        self.assertIn("FRONT_LIDAR_CLAMP", out_stop["reason"])

        # At 0.62 m (inside proportional slow-down zone) -> smoothly reduces vx < 0.35
        out_slow = mon.step(
            now_mono=10.1,
            cmd_vel_nav=(0.35, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=10.0,
            scan_front_min_m=0.62,
            scan_stamp_mono=10.0,
            odom_stamp_mono=10.0,
        )
        self.assertGreater(out_slow["cmd_vel"][0], 0.0)
        self.assertLess(out_slow["cmd_vel"][0], 0.25)
        self.assertIn("FRONT_LIDAR_SLOW", out_slow["reason"])

    def test_wide_30deg_front_cone_catches_corner_obstacles(self) -> None:
        # 360 beams from -pi to +pi; place obstacle at +27 deg (front corner, missed by old +-22 deg cone!)
        n = 360
        ranges = [5.0] * n
        angle_min = -math.pi
        angle_inc = (2.0 * math.pi) / n
        idx_27 = int(round((math.radians(27.0) - angle_min) / angle_inc))
        ranges[idx_27] = 0.45
        dmin = _front_min_from_ranges(ranges, angle_min, angle_inc)
        self.assertIsNotNone(dmin)
        self.assertAlmostEqual(dmin, 0.45, places=2)


class TestTopologicalBeliefGraph(unittest.TestCase):
    def test_waypoint_merging_avoids_duplicates_and_closes_loop(self) -> None:
        g = TopologicalBeliefGraph(node_spacing_m=2.0, merge_radius_m=1.0)
        # Walk a 4-point rectangle back to origin
        for t, xy in enumerate([(0, 0), (2.2, 0), (4.4, 0), (4.4, 2.2), (2.2, 2.2), (0.3, 0.2)]):
            g.record_robot_pose(xy, now_mono=float(t))
        # Final point (0.3, 0.2) is within 1.0 m of wp_0 -> merged back into wp_0!
        self.assertEqual(g.current_node_id, g.home_node_id)
        self.assertEqual(g.summary()["waypoints"], 5)
        self.assertGreaterEqual(g.nodes["wp_0"].visit_count, 2)

    def test_portal_hysteresis_glass_rule_and_reversible_decay(self) -> None:
        g = TopologicalBeliefGraph(blocked_decay_sec=180.0)
        g.record_robot_pose((0.0, 0.0), now_mono=0.0)
        g.record_robot_pose((2.2, 0.0), now_mono=1.0)

        # Single uncertain observation -> UNCERTAIN
        b = DoorBelief(door_id="d1", xy=(3.0, 0.0), approach_xy=(2.0, 0.0))
        b.update(vlm_state="closed", vlm_conf=0.5, now_unix=100.0)
        g.sync_door_beliefs({"d1": b}, (2.0, 0.0), now_mono=10.0)
        self.assertEqual(g.nodes["portal_d1"].portal_state, PORTAL_UNCERTAIN)

        # Second glass observation -> BLOCKED (even if LiDAR sees a gap!)
        b.update(vlm_state="glass", vlm_conf=0.95, lidar_sees_gap=True, now_unix=102.0)
        b.update(vlm_state="glass", vlm_conf=0.95, lidar_sees_gap=True, now_unix=104.0)
        g.sync_door_beliefs({"d1": b}, (2.0, 0.0), now_mono=12.0)
        self.assertEqual(g.nodes["portal_d1"].portal_state, PORTAL_BLOCKED)
        # Blocked edge returns None cost
        for e in g.edges.values():
            if e.portal_node_id == "portal_d1":
                self.assertIsNone(g.edge_cost(e, now_mono=15.0))

        # Hysteresis: does NOT decay while robot is still close (< 3 m) even after 200 s
        g.sync_door_beliefs({"d1": b}, (2.5, 0.0), now_mono=220.0)
        self.assertEqual(g.nodes["portal_d1"].portal_state, PORTAL_BLOCKED)

        # Reversible decay: after >= 180 s AND robot >= 3.0 m away -> returns to UNCERTAIN for re-check!
        g.sync_door_beliefs({"d1": b}, (-2.0, 0.0), now_mono=220.0)
        self.assertEqual(g.nodes["portal_d1"].portal_state, PORTAL_UNCERTAIN)

        # Fresh open evidence on a distinct doorway -> OPEN
        b_open = DoorBelief(door_id="d2", xy=(5.5, 0.0), approach_xy=(2.0, 0.0))
        b_open.update(vlm_state="open", vlm_conf=0.95, lidar_sees_gap=True, now_unix=110.0)
        b_open.update(vlm_state="open", vlm_conf=0.95, lidar_sees_gap=True, now_unix=112.0)
        g.sync_door_beliefs({"d2": b_open}, (2.0, 0.0), now_mono=20.0)
        self.assertEqual(g.nodes["portal_d2"].portal_state, PORTAL_OPEN)

    def test_broken_loop_reroutes_around_closed_door_and_edge_failure(self) -> None:
        g = TopologicalBeliefGraph(node_spacing_m=2.0, merge_radius_m=0.8)
        # Build two branches from home (0,0) to far end (6,0):
        # Upper branch via (3, 2.2) (open), Lower branch via (3, -2.2) (blocked by closed door)
        for xy in [(0.0, 0.0), (2.2, 2.2), (4.4, 2.2), (6.4, 0.0), (4.4, -2.2), (2.2, -2.2), (0.1, 0.0)]:
            g.record_robot_pose(xy, now_mono=1.0)
        # Penalize lower edge twice -> Dijkstra reroutes via upper branch!
        g.record_edge_failure("wp_3", "wp_4", now_mono=5.0)
        g.record_edge_failure("wp_3", "wp_4", now_mono=6.0)
        path = g.shortest_path("wp_3", "wp_0", now_mono=7.0)
        self.assertEqual(path[0], "wp_3")
        self.assertEqual(path[-1], "wp_0")
        self.assertNotIn("wp_4", path)

    def test_entropy_voi_prefers_uncertain_portal_with_unknown_area(self) -> None:
        self.assertAlmostEqual(binary_entropy(0.5), 1.0, places=3)
        self.assertAlmostEqual(binary_entropy(0.0), 0.0, places=3)
        self.assertAlmostEqual(binary_entropy(1.0), 0.0, places=3)

        grid, w, h, res, orig = _make_grid(default=0)
        # Paint unknown (-1) region behind portal at (4.0, 0.0) (x > 4.2)
        for rr in range(h):
            wy = orig[1] + (rr + 0.5) * res
            for cc in range(w):
                wx = orig[0] + (cc + 0.5) * res
                if wx > 4.2 and abs(wy) < 3.0:
                    grid[rr * w + cc] = -1

        g = TopologicalBeliefGraph()
        g.record_robot_pose((0.0, 0.0), now_mono=0.0)
        g.record_robot_pose((2.2, 0.0), now_mono=1.0)
        b_unc = DoorBelief(door_id="d_unc", xy=(4.0, 0.0), approach_xy=(2.2, 0.0))
        b_unc.update(vlm_state="open", vlm_conf=0.1, now_unix=10.0)  # p_open ~ 0.53 (high entropy!)
        g.sync_door_beliefs({"d_unc": b_unc}, (2.2, 0.0), now_mono=2.0)

        cand = g.select_best_voi_portal(
            (2.2, 0.0),
            now_mono=3.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
        )
        self.assertIsNotNone(cand)
        self.assertEqual(cand["door_id"], "d_unc")
        self.assertGreater(cand["voi"], 0.40)

    def test_multi_hop_return_home_and_slam_drift_snap(self) -> None:
        grid, w, h, res, orig = _make_grid(default=0)
        core = Nav2ExplorerCore(mode="belief", enable_topo_graph=True, enable_coverage_plateau=False)
        # Walk 12 m out so home is > 5.0 m away
        for i, x in enumerate([0.0, 2.2, 4.4, 6.6, 8.8, 11.0]):
            core.step(
                pose=(x, 0.0, 0.0),
                now_mono=10.0 + i,
                grid_data=grid,
                grid_width=w,
                grid_height=h,
                grid_resolution=res,
                grid_origin_xy=orig,
                tf_map_ok=True,
            )
            core.nav_busy = False

        # Trigger RETURN_HOME -> should dispatch an intermediate hop ~4.5 m closer to home (NOT 11 m directly!)
        core.return_reason = "all_frontiers_and_doors_mapped"
        core._enter_return_home()
        out_hop = core.step(
            pose=(11.0, 0.0, math.pi),
            now_mono=30.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            tf_map_ok=True,
        )
        self.assertEqual(out_hop["action"], "NAV_TO_POSE")
        self.assertIn("RETURN_HOME_HOP", out_hop["reason"])
        self.assertGreater(out_hop["xy"][0], 2.0)
        self.assertLess(out_hop["xy"][0], 9.5)

        # Hop abort #1 -> triggers CLEAR_COSTMAPS_AND_RETRY_HOME
        core.on_nav_result("ABORTED", now_mono=32.0, pose_xy=(11.0, 0.0))
        out_retry = core.step(
            pose=(11.0, 0.0, math.pi),
            now_mono=33.0,
            grid_data=grid,
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=orig,
            tf_map_ok=True,
        )
        self.assertEqual(out_retry["action"], "CLEAR_COSTMAPS_AND_RETRY_HOME")

    def test_four_arm_cli_flags_and_metrics_mode_inference(self) -> None:
        args_default = build_arg_parser().parse_args([])
        self.assertFalse(args_default.enable_topo_graph)
        args_graph = build_arg_parser().parse_args(["--mode", "belief", "--enable-topo-graph"])
        self.assertTrue(args_graph.enable_topo_graph)

        self.assertEqual(infer_mode_from_name("eval_baseline_t1"), "baseline")
        self.assertEqual(infer_mode_from_name("eval_belief_t1"), "belief")
        self.assertEqual(infer_mode_from_name("eval_belief_graph_t1"), "belief_graph")
        self.assertEqual(infer_mode_from_name("eval_belief_graph_chooser_t1"), "belief_graph_chooser")

    def test_doorway_frontier_through_pose_pushes_into_second_wing(self) -> None:
        # Build a 0.05 m grid with a vertical wall at x=3.0 m and an 0.90 m open doorway at y in [1.55, 2.45]
        w, h, res, orig = 120, 80, 0.05, (0.0, 0.0)
        grid = [0] * (w * h)
        for rr in range(h):
            wy = orig[1] + (rr + 0.5) * res
            for cc in range(w):
                wx = orig[0] + (cc + 0.5) * res
                if wx > 3.2:
                    grid[rr * w + cc] = -1  # unknown second wing beyond doorway
                if 2.95 <= wx <= 3.05 and not (1.55 <= wy <= 2.45):
                    grid[rr * w + cc] = 100  # wall with 0.90 m open doorway!
        through = detect_doorway_frontier_through_pose(
            grid, w, h, res, orig, raw_frontier_xy=(3.10, 2.00), robot_xy=(1.50, 2.00), push_through_m=0.90
        )
        self.assertIsNotNone(through)
        # Goal must be pushed THROUGH the doorway (x > 3.5 m), NOT pulled back into the lab (x < 2.8 m)!
        self.assertGreater(through[0], 3.50)
        self.assertAlmostEqual(through[1], 2.00, delta=0.15)

    def test_three_phase_turn_first_pocket_escape_in_safety_monitor(self) -> None:
        mon = SafetyMonitorCore()
        # Trigger pocket escape preferring left (+1) while front is blocked (0.40 m)
        out1 = mon.step(
            now_mono=10.0,
            cmd_vel_nav=(0.0, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=9.9,
            scan_front_min_m=0.40,
            scan_stamp_mono=9.9,
            odom_stamp_mono=9.9,
            pocket_escape_req=(1, 1),
        )
        self.assertEqual(out1["reason"], "POCKET_ESCAPE_TURN_1")
        self.assertEqual(out1["cmd_vel"][0], 0.0)
        self.assertGreater(out1["cmd_vel"][2], 0.0)  # turns left, zero reverse!

        # If Phase 1 opens front >= 0.90 m after 0.5 s -> exits cleanly with ZERO reverse!
        out_open = mon.step(
            now_mono=10.5,
            cmd_vel_nav=(0.25, 0.0, 0.0),
            cmd_vel_nav_stamp_mono=10.4,
            scan_front_min_m=1.20,
            scan_stamp_mono=10.4,
            odom_stamp_mono=10.4,
            pocket_escape_req=(1, 1),
        )
        self.assertEqual(out_open["reason"], "OK")

        # Now test full 3-phase sequence when both turns stay blocked -> Phase 2 opposite turn, then Phase 3 backup
        mon2 = SafetyMonitorCore()
        mon2.step(now_mono=10.0, cmd_vel_nav=(0.0, 0.0, 0.0), cmd_vel_nav_stamp_mono=9.9, scan_front_min_m=0.40, scan_stamp_mono=9.9, odom_stamp_mono=9.9, pocket_escape_req=(1, 1))
        out_p2 = mon2.step(now_mono=11.8, cmd_vel_nav=(0.0, 0.0, 0.0), cmd_vel_nav_stamp_mono=11.7, scan_front_min_m=0.40, scan_stamp_mono=11.7, odom_stamp_mono=11.7, pocket_escape_req=(1, 1))
        self.assertEqual(out_p2["reason"], "POCKET_ESCAPE_TURN_2")
        self.assertLess(out_p2["cmd_vel"][2], 0.0)  # turns opposite direction
        out_p3 = mon2.step(now_mono=13.8, cmd_vel_nav=(0.0, 0.0, 0.0), cmd_vel_nav_stamp_mono=13.7, scan_front_min_m=0.40, scan_stamp_mono=13.7, odom_stamp_mono=13.7, pocket_escape_req=(1, 1))
        self.assertEqual(out_p3["reason"], "POCKET_ESCAPE_BACKUP_LAST_RESORT")
        self.assertLess(out_p3["cmd_vel"][0], 0.0)
        # Rear contact aborts Phase 3 immediately!
        out_abort = mon2.step(now_mono=13.9, cmd_vel_nav=(0.0, 0.0, 0.0), cmd_vel_nav_stamp_mono=13.8, scan_front_min_m=0.40, scan_stamp_mono=13.8, odom_stamp_mono=13.8, rear_blocked=True, pocket_escape_req=(1, 1))
        self.assertEqual(out_abort["cmd_vel"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
