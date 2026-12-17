"""Unit tests for site-agnostic generalization, time-management/anti-looping,
VLM pose-staleness security, and Phase 5 Safe VLM-as-Chooser (--mode vlm_chooser).
"""

from __future__ import annotations

import json
import unittest

import numpy as np


def _make_t_junction_grid():
    """Synthetic T-junction with two symmetric branches (+Y and -Y) — zero lab_corridor geometry."""
    w, h, res = 80, 80, 0.1
    orig = (0.0, 0.0)
    grid = np.full((h, w), 100, dtype=np.int8)
    # Horizontal stem x in [10..42], y in [34..46]
    grid[34:46, 10:44] = 0
    # Vertical cross-corridor x in [36..48], y in [12..68]
    grid[12:68, 36:48] = 0
    # Unmapped rooms at BOTH ends of the T: top (y in 68..78) and bottom (y in 2..12)
    grid[68:78, 36:48] = -1
    grid[2:12, 36:48] = -1
    return grid.ravel().tolist(), w, h, res, orig


def _make_alcove_and_far_corridor_grid():
    """Synthetic corridor with a nearby dead-end alcove (3m away) and a far corridor end (10m away)."""
    w, h, res = 140, 60, 0.1
    orig = (0.0, 0.0)
    grid = np.full((h, w), 100, dtype=np.int8)
    # Main hallway x in [10..115], y in [24..36]
    grid[24:36, 10:115] = 0
    # Far frontier at x in [115..135]
    grid[24:36, 115:135] = -1
    # Nearby side alcove at x in [32..44], y in [36..52] with unknown back wall at y in [48..58]
    grid[36:48, 32:44] = 0
    grid[48:58, 32:44] = -1
    return grid.ravel().tolist(), w, h, res, orig


class TestGeneralizationTimeAndChooser(unittest.TestCase):
    def test_vlm_staleness_gate_and_min_obs_glass_wall_security(self) -> None:
        from vlm.belief_state import BeliefStore, compute_vlm_staleness_scale

        # Fresh frame -> full confidence weight
        scale_ok, stale_ok = compute_vlm_staleness_scale(capture_age_sec=2.5, disp_m=0.6, dyaw_deg=15.0)
        self.assertEqual(scale_ok, 1.0)
        self.assertFalse(stale_ok)

        # Stale by age, displacement, or yaw -> down-weighted 0.35x and flagged stale
        self.assertEqual(compute_vlm_staleness_scale(6.0, 0.2, 5.0), (0.35, True))
        self.assertEqual(compute_vlm_staleness_scale(2.0, 1.8, 5.0), (0.35, True))
        self.assertEqual(compute_vlm_staleness_scale(2.0, 0.2, 45.0), (0.35, True))

        # Single VLM glass observation cannot stamp a confirmed virtual wall (requires min_vlm_obs=2)
        store = BeliefStore()
        store.update_door(xy=(3.0, 2.0), vlm_state="glass", vlm_conf=0.95, lidar_sees_gap=True, loc_conf=1.0)
        self.assertEqual(len(store.confirmed_glass_doors(p_glass_thresh=0.65, min_vlm_obs=2)), 0)
        store.update_door(xy=(3.0, 2.0), vlm_state="glass", vlm_conf=0.90, lidar_sees_gap=True, loc_conf=1.0)
        self.assertEqual(len(store.confirmed_glass_doors(p_glass_thresh=0.65, min_vlm_obs=2)), 1)

    def test_local_sweep_prefers_nearby_alcove_over_far_corridor(self) -> None:
        from vlm.exploration_core import find_candidate_frontiers

        grid, w, h, res, orig = _make_alcove_and_far_corridor_grid()
        cands = find_candidate_frontiers(grid, w, h, res, orig, (2.2, 3.0, 0.0), max_candidates=5)
        self.assertGreaterEqual(len(cands), 2)
        # Top candidate should be the nearby side alcove (x ~ 3.8, y ~ 4.8) rather than the 10m-far end (x ~ 11.5)
        self.assertLess(cands[0]["xy"][0], 6.0)
        self.assertGreater(cands[0]["xy"][1], 4.0)

    def test_coverage_plateau_auto_finish_and_no_progress_watchdog(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore

        grid, w, h, res, orig = _make_alcove_and_far_corridor_grid()
        core = Nav2ExplorerCore(mode="belief", plateau_window_sec=60.0, plateau_min_gain_m2=2.5)

        # Dispatch initial frontier at t=10s
        out0 = core.step(
            pose=(2.2, 3.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out0["action"], "NAV_TO_POSE")

        # Robot stays stuck at (2.2, 3.0) for 11.5s -> 11s no-progress watchdog cancels & blacklists early!
        out_stall = core.step(
            pose=(2.25, 3.0, 0.0), now_mono=21.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out_stall["action"], "CANCEL_NAV")
        self.assertIn("FRONTIER_NO_PROGRESS_BLACKLIST", out_stall["reason"])

        # Same coverage for 62s -> coverage plateau auto-transitions cleanly to RETURN_HOME!
        out_plat = core.step(
            pose=(3.0, 3.0, 0.0), now_mono=72.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out_plat["action"], "CANCEL_NAV")
        self.assertEqual(core.state, "RETURN_HOME")
        self.assertEqual(core.return_reason, "coverage_plateau_mapped")
        # Arriving home after coverage_plateau_mapped marks completed_cleanly=True!
        out_home = core.step(
            pose=(2.3, 3.0, 0.0), now_mono=80.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out_home["action"], "DONE")
        self.assertTrue(core.completed_cleanly)

    def test_spatial_anti_loop_suppresses_recently_arrived_frontier(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore

        grid, w, h, res, orig = _make_t_junction_grid()
        core = Nav2ExplorerCore(mode="belief", enable_coverage_plateau=False)
        out1 = core.step(
            pose=(4.2, 4.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out1["action"], "NAV_TO_POSE")
        first_y = out1["xy"][1]
        # Mark first frontier genuinely arrived (after 5s and 2m movement)
        core.on_nav_result("SUCCEEDED", now_mono=15.0, pose_xy=(4.2, first_y))

        # Next frontier from junction MUST pick the opposite unvisited branch (anti-loop!)
        out2 = core.step(
            pose=(4.2, 4.0, 0.0), now_mono=18.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out2["action"], "NAV_TO_POSE")
        self.assertGreater(abs(out2["xy"][1] - first_y), 2.5)

    def test_vlm_chooser_tiebreak_safe_fallback_and_glass_override_immunity(self) -> None:
        from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore, score_frontier_with_beliefs
        from vlm.belief_state import DoorBelief
        from vlm.sensor_context import CrossModalDisagreementEngine
        from vlm.vlm_client import BaseVLMClient, VLMConfig, VLMResponse, rank_frontier_candidates

        # 1. rank_frontier_candidates parses valid JSON and degrades cleanly on garbage/error
        class _StubClient(BaseVLMClient):
            def __init__(self, reply: VLMResponse) -> None:
                super().__init__(VLMConfig(backend="mock"))
                self._reply = reply

            def query(self, image, system_prompt, user_prompt, expect_json=True):
                return self._reply

        cands_in = [{"id": 1, "bearing_deg": 45, "dist_m": 3.0}, {"id": 2, "bearing_deg": -45, "dist_m": 3.0}]
        ok_res = rank_frontier_candidates(
            _StubClient(VLMResponse(ok=True, raw_text="{}", parsed={"choice": 2, "reason": "open room", "confidence": 0.85}, latency_ms=10.0, backend="mock", model="m")),
            None,
            cands_in,
        )
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["choice"], 2)
        self.assertAlmostEqual(ok_res["confidence"], 0.85, places=2)

        bad_res = rank_frontier_candidates(
            _StubClient(VLMResponse(ok=False, raw_text="", parsed={}, latency_ms=10.0, backend="mock", model="m", error="timeout")),
            None,
            cands_in,
        )
        self.assertFalse(bad_res["ok"])
        self.assertEqual(bad_res["confidence"], 0.0)

        # 2. VLM choice CANNOT override a TREAT_AS_WALL glass door belief!
        eng = CrossModalDisagreementEngine()
        glass_door = {"d1": DoorBelief(door_id="d1", xy=(4.2, 5.5), log_odds_glass=1.5, n_obs=3, n_vlm_obs=3)}
        c_glass = {"id": 1, "xy": (4.2, 6.5), "geometric_score": 1.0, "info_gain": 0.5}
        c_safe = {"id": 2, "xy": (4.2, 1.5), "geometric_score": 0.95, "info_gain": 0.5}
        s_glass = score_frontier_with_beliefs(c_glass, (4.2, 4.0), glass_door, 0.95, eng, vlm_choice={"ok": True, "choice": 1, "confidence": 1.0})
        s_safe = score_frontier_with_beliefs(c_safe, (4.2, 4.0), glass_door, 0.95, eng, vlm_choice={"ok": True, "choice": 1, "confidence": 1.0})
        self.assertGreater(s_safe, s_glass)

        # 3. In vlm_chooser mode on a symmetric T-junction tie, explorer requests VLM choice & respects bounded timeout
        grid, w, h, res, orig = _make_t_junction_grid()
        core = Nav2ExplorerCore(mode="vlm_chooser", enable_coverage_plateau=False)
        out_req = core.step(
            pose=(4.2, 4.0, 0.0), now_mono=10.0, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out_req["action"], "REQUEST_VLM_CHOICE")
        self.assertGreaterEqual(len(out_req["candidates"]), 2)
        # If VLM times out (> 2.0s), explorer proceeds immediately without blocking!
        out_fb = core.step(
            pose=(4.2, 4.0, 0.0), now_mono=12.5, grid_data=grid, grid_width=w, grid_height=h, grid_resolution=res, grid_origin_xy=orig
        )
        self.assertEqual(out_fb["action"], "NAV_TO_POSE")


if __name__ == "__main__":
    unittest.main()
