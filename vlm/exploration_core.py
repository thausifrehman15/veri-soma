"""Pure-Python, ROS-free exploration helpers extracted from legacy/go2_vlm_explorer.py.

Contains FrontierBlacklist, LidarOpeningTracker, DoorVerifyController, DeferredDoorQueue,
unified inflated-grid Dijkstra frontier search, scan-to-map consistency, doorway gap analysis,
and VLM guidance parsing.
"""
from __future__ import annotations

import argparse
from collections import deque
import heapq
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.finalize_run_logs import DEFAULT_STAGING_DIR, append_jsonl
from scripts.go2_telemetry_logger import summarize_laserscan
from vlm.sensor_context import GO2_CAMERA_HFOV_RAD

FURNITURE_OBSTACLE_LABELS = {"table", "desk", "chair", "sofa", "couch", "cabinet", "stool"}

# Exact Unitree Go2 physical envelope in base_link frame (from ros2_rviz/go2_robot.urdf):
#   utlidar_lidar is at x=+0.289m, z=-0.047m (+~0.07m housing -> front chin tip at x=+0.36m).
#   Total body length ~0.71m (-0.35m..+0.36m), standing width ~0.34m (+-0.17m).
GO2_NOSE_X_M = 0.36
GO2_TAIL_X_M = 0.35
GO2_HALF_WIDTH_M = 0.17
GO2_SWAY_MARGIN_M = 0.02       # tight physical bumper half-width -> +-0.19m (38cm chin/shoulder corridor)
GO2_FRONT_BUFFER_M = 0.14      # hard emergency backup at x < 0.50m (14cm ahead of LiDAR dome; never clips doorjambs!)
GO2_REAR_BUFFER_M = 0.40       # wide safety buffer behind tail (rear >= 0.75m) so Go2 NEVER backs blindly into a wall!
GO2_MIN_DOOR_WIDTH_M = 0.52    # min doorway chord width (0.34m body + 0.09m margin each side)

# Furniture guard thresholds with hysteresis & intentional asymmetric persistence
# (2-frame slow trigger to reject single-scan noise, 1-frame fast release when clear).
# Note: floor_area_frac is a normalized image-area fraction in [0.0, 1.0] (polygon_area_fraction from extract_vlm_guidance).
FURN_BLOCK_NARROW_M = 1.50
FURN_RELEASE_NARROW_M = 1.70
FURN_BLOCK_FRONT_M = 1.10
FURN_RELEASE_FRONT_M = 1.30
FURN_BLOCK_FLOOR_FRAC = 0.20
FURN_RELEASE_FLOOR_FRAC = 0.25
FURN_BLOCK_PERSIST_FRAMES = 2

# Geometric doorway commit box (door local frame: +s_along = corridor -> room along wall normal)
DOOR_COMMIT_BACK_M = -1.00
DOOR_COMMIT_PAST_M = 0.80
DOOR_COMMIT_HALF_WIDTH_MIN_M = 0.55
DOOR_COMMIT_HALF_WIDTH_MAX_M = 1.10
DOOR_COMMIT_STALL_TIMEOUT_SEC = 8.0
DOOR_COMMIT_PROGRESS_M = 0.20
DOOR_COMMIT_MAX_SEC = 20.0
DOOR_SAFETY_COOLDOWN_SEC = 12.0
MAX_SAFETY_ABORTS_PER_DOOR_COUNT = 3

# Two-phase exploration constants (MACRO_EXPLORE -> GAP_EXPLOIT -> LOOP_RETURN)
MACRO_CORRIDOR_MIN_RAY_M = 2.80
MACRO_CORRIDOR_MIN_WIDTH_M = 1.15
MACRO_NO_FRONTIER_SEC = 10.0
MACRO_NO_NEW_TARGET_SEC = 15.0
MACRO_TIME_FRAC_TO_EXPLOIT = 0.55
GAP_NO_FRONTIER_SEC = 8.0
GAP_MIN_DOOR_BUDGET_SEC = 25.0
GAP_PER_DOOR_MAX_SEC = 45.0
LOOP_RETURN_NOMINAL_SPEED_MPS = 0.28
LOOP_RETURN_BUFFER_SEC = 18.0
MAX_DOOR_RETRIES_COUNT = 2
DOOR_DEDUP_RADIUS_M = 2.20
DOOR_DEDUP_NORMAL_DEG = 45.0
MAX_PENDING_UNVERIFIED_GAPS = 8
SIDE_DOOR_MIN_UNKNOWN_FRAC = 0.45
FRONTIER_AVOID_BLACKLIST_HITS = 5
DOOR_AVOID_DEFER_HITS = 5

# Phase-A: Inflated-grid Dijkstra frontier utility, hysteresis & blacklist ladder
GO2_INFLATE_RADIUS_M = 0.28
FRONTIER_MIN_CLUSTER_LEN_M = 0.50
FRONTIER_MIN_UNK_FRAC = 0.12
FRONTIER_HYSTERESIS_RATIO = 1.30
FRONTIER_BLACKLIST_DURATIONS_SEC = (30.0, 90.0)
FRONTIER_BLACKLIST_MAX_SEC = 300.0
VISIT_COST_K = 0.45
VISITED_BIN_CORRIDOR_SUPPRESS_COUNT = 4

# Phase-B: LiDAR opening detector, 2-view verification gate, scan-to-map health & excursion leash
OPENING_MIN_WIDTH_M = 0.60
OPENING_MAX_WIDTH_M = 1.50
OPENING_WALL_LINE_TOL_M = 0.35
OPENING_CONSEC_SCANS = 4
OPENING_MERGE_RADIUS_M = 0.80
DOOR_VERIFY_MIN_SCAN_CONSISTENCY = 0.55
DOOR_VERIFY_FINAL_SPEED_MPS = 0.18
DOOR_VERIFY_MAX_FAILURES = 3
EXCURSION_MAX_PATH_M = 20.0
EXCURSION_MAX_SEC = 150.0
EXCURSION_MIN_BATTERY_SOC_PCT = 20.0
EXCURSION_MAX_RECOVERIES = 2
STAGING_DIST_SOLID_M = 0.90
STAGING_DIST_GLASS_M = 1.20
MACRO_WARMUP_SEC = 25.0
GLOBAL_MIN_BATTERY_SOC_PCT = 5.0
MAP_ESCAPE_MAX_SEC = 14.0
MAP_ESCAPE_ARRIVE_RADIUS_M = 0.75
MAP_ESCAPE_COOLDOWN_SEC = 25.0


def estimate_door_normal_yaw(
    door_xy: Tuple[float, float],
    ref_approach_xy: Tuple[float, float],
    map_data: Optional[Sequence[int]] = None,
    width: int = 0,
    height: int = 0,
    res: float = 0.05,
    origin_xy: Tuple[float, float] = (0.0, 0.0),
) -> float:
    """Estimate doorway normal pointing corridor -> room (+s_along).

    Fits the local wall tangent from occupied map cells within 1.2 m of door_xy, takes its
    perpendicular normal, and uses ref_approach_xy -> door_xy ONLY to choose the +s_along sign.
    Falls back to atan2(door_y - ref_y, door_x - ref_x) when fewer than 3 wall cells exist.
    """
    dx, dy = float(door_xy[0]), float(door_xy[1])
    ax, ay = float(ref_approach_xy[0]), float(ref_approach_xy[1])
    vx, vy = dx - ax, dy - ay
    v_norm = math.hypot(vx, vy)
    fallback_yaw = math.atan2(vy, vx) if v_norm > 1e-4 else 0.0

    if map_data is not None and width > 0 and height > 0 and res > 0.0:
        grid = np.asarray(map_data, dtype=np.int16).reshape((height, width))
        ox, oy = float(origin_xy[0]), float(origin_xy[1])
        r_cells = max(2, int(round(1.2 / res)))
        dc = int(round((dx - ox) / res))
        dr = int(round((dy - oy) / res))
        r0, r1 = max(0, dr - r_cells), min(height, dr + r_cells + 1)
        c0, c1 = max(0, dc - r_cells), min(width, dc + r_cells + 1)
        patch = grid[r0:r1, c0:c1]
        occ_r, occ_c = np.nonzero(patch >= 65)
        if occ_r.size >= 3:
            pts_x = ox + (c0 + occ_c + 0.5) * res
            pts_y = oy + (r0 + occ_r + 0.5) * res
            pts = np.column_stack((pts_x - np.mean(pts_x), pts_y - np.mean(pts_y)))
            cov = pts.T @ pts
            eigvals, eigvecs = np.linalg.eigh(cov)
            # Principal axis (largest eigenvalue) is wall tangent; smallest eigenvalue axis is wall normal!
            if float(eigvals[1]) > 1e-4 and float(eigvals[1]) >= 1.5 * float(eigvals[0]):
                nx, ny = float(eigvecs[0, 0]), float(eigvecs[1, 0])
                if v_norm > 1e-4 and (nx * vx + ny * vy) < 0.0:
                    nx, ny = -nx, -ny
                return math.atan2(ny, nx)
    return fallback_yaw


def door_commit_local_coords(
    robot_xy: Tuple[float, float],
    door_xy: Tuple[float, float],
    door_normal_yaw: float,
) -> Tuple[float, float]:
    """Project robot_xy into door local frame: (s_along, s_lat) in meters."""
    rx, ry = float(robot_xy[0]) - float(door_xy[0]), float(robot_xy[1]) - float(door_xy[1])
    c = math.cos(float(door_normal_yaw))
    s = math.sin(float(door_normal_yaw))
    s_along = rx * c + ry * s
    s_lat = -rx * s + ry * c
    return round(s_along, 4), round(s_lat, 4)


def is_in_door_commit_zone(
    robot_xy: Tuple[float, float],
    door_xy: Tuple[float, float],
    door_normal_yaw: float,
    door_width_m: float = 0.90,
) -> Tuple[bool, float, float]:
    """Check if robot_xy lies inside the door-local-frame geometric commit box."""
    s_along, s_lat = door_commit_local_coords(robot_xy, door_xy, door_normal_yaw)
    half_w = min(
        DOOR_COMMIT_HALF_WIDTH_MAX_M,
        max(DOOR_COMMIT_HALF_WIDTH_MIN_M, 0.5 * float(door_width_m) + 0.15),
    )
    inside = (DOOR_COMMIT_BACK_M <= s_along <= DOOR_COMMIT_PAST_M) and (abs(s_lat) <= half_w)
    return inside, s_along, s_lat


class DoorCommitTracker:
    """Pure, deterministic doorway-entry commit-box tracker with high-water-mark progress & safety preemption."""

    def __init__(self) -> None:
        self.active: bool = False
        self.door_xy: Optional[Tuple[float, float]] = None
        self.door_normal_yaw: float = 0.0
        self.door_width_m: float = 0.90
        self.started_mono: float = 0.0
        self.last_progress_mono: float = 0.0
        self.max_s_along: float = DOOR_COMMIT_BACK_M
        self.safety_aborts: int = 0

    def start(
        self,
        door_xy: Tuple[float, float],
        door_normal_yaw: float,
        robot_xy: Tuple[float, float],
        now_mono: float,
        door_width_m: float = 0.90,
        prior_safety_aborts: int = 0,
    ) -> None:
        s_along, _ = door_commit_local_coords(robot_xy, door_xy, door_normal_yaw)
        self.active = True
        self.door_xy = (float(door_xy[0]), float(door_xy[1]))
        self.door_normal_yaw = float(door_normal_yaw)
        self.door_width_m = float(door_width_m)
        self.started_mono = float(now_mono)
        self.last_progress_mono = float(now_mono)
        self.max_s_along = float(s_along)
        self.safety_aborts = int(prior_safety_aborts)

    def reset(self) -> None:
        self.active = False
        self.door_xy = None

    def update(
        self,
        robot_xy: Tuple[float, float],
        now_mono: float,
        *,
        safety_trigger: str = "",
        closed_flip: bool = False,
        front_m: float = 2.0,
    ) -> Tuple[bool, str, float]:
        """Step commit box. Returns (is_committed, outcome, s_along)."""
        if not self.active or self.door_xy is None:
            return False, "inactive", 0.0

        inside, s_along, _ = is_in_door_commit_zone(robot_xy, self.door_xy, self.door_normal_yaw, self.door_width_m)

        # Precedence 1: Hard safety shields ALWAYS preempt doorway commitment immediately
        if safety_trigger:
            self.safety_aborts += 1
            self.reset()
            return False, f"safety_abort:{safety_trigger}", s_along

        # Closed-door reclassification: abort before threshold (s_along <= 0) or if physically blocked;
        # once crossed (s_along > 0) with clear front >= 0.45 m, finish exiting instead of spinning mid-threshold.
        if closed_flip and (s_along <= 0.0 or float(front_m) < 0.45):
            self.reset()
            return False, "reclassified_closed", s_along

        if s_along > DOOR_COMMIT_PAST_M:
            self.reset()
            return False, "crossed", s_along

        if not inside:
            return False, "outside_zone", s_along

        # Jitter-proof high-water-mark progress reset
        if s_along >= self.max_s_along + DOOR_COMMIT_PROGRESS_M:
            self.max_s_along = s_along
            self.last_progress_mono = float(now_mono)

        if (float(now_mono) - self.started_mono) > DOOR_COMMIT_MAX_SEC:
            self.reset()
            return False, "timeout_max", s_along

        if (float(now_mono) - self.last_progress_mono) > DOOR_COMMIT_STALL_TIMEOUT_SEC:
            self.reset()
            return False, "timeout_stall", s_along

        return True, "committed", s_along


class FurnitureGuardState:
    """Single-boolean furniture obstruction guard with hysteresis and intentional asymmetric persistence
    (2 consecutive blocked frames to trigger, 1 clear frame for immediate release)."""

    def __init__(
        self,
        block_narrow_m: float = FURN_BLOCK_NARROW_M,
        release_narrow_m: float = FURN_RELEASE_NARROW_M,
        block_front_m: float = FURN_BLOCK_FRONT_M,
        release_front_m: Optional[float] = None,
        block_floor_frac: float = FURN_BLOCK_FLOOR_FRAC,
        release_floor_frac: float = FURN_RELEASE_FLOOR_FRAC,
        persist_frames: int = FURN_BLOCK_PERSIST_FRAMES,
    ) -> None:
        self.block_narrow_m = float(block_narrow_m)
        self.release_narrow_m = float(release_narrow_m)
        self.block_front_m = float(block_front_m)
        self.release_front_m = float(release_front_m) if release_front_m is not None else round(self.block_front_m + 0.20, 3)
        self.block_floor_frac = float(block_floor_frac)
        self.release_floor_frac = float(release_floor_frac)
        self.persist_frames = max(1, int(persist_frames))
        self.active: bool = False
        self._blocked_streak: int = 0

    def evaluate_path_blocked(self, narrow_front_m: float, front_m: float, floor_area_frac: float) -> bool:
        """Single boolean definition of path_blocked with hysteresis.

        When LiDAR clearly proves a wide-open corridor ahead (narrow >= 2.50m AND front >= 1.80m),
        a GrabCut floor=0% dropout alone does not trigger a false furniture stop.
        """
        nf = float(narrow_front_m)
        fr = float(front_m)
        fl = float(floor_area_frac)
        if nf >= 2.50 and fr >= 1.80:
            return False
        if self.active:
            return (
                nf < self.release_narrow_m
                or fr < self.release_front_m
                or fl < self.release_floor_frac
            )
        return (
            nf < self.block_narrow_m
            or fr < self.block_front_m
            or fl < self.block_floor_frac
        )

    def update(self, vlm_furniture_blocking: bool, narrow_front_m: float, front_m: float, floor_area_frac: float) -> bool:
        """Update guard state. Triggers after persist_frames consecutive blocked frames; releases in 1 clear frame."""
        path_blocked = self.evaluate_path_blocked(narrow_front_m, front_m, floor_area_frac)
        if vlm_furniture_blocking and path_blocked:
            self._blocked_streak += 1
            if self._blocked_streak >= self.persist_frames:
                self.active = True
        else:
            self._blocked_streak = 0
            self.active = False
        return self.active


def _patch_occ_fraction(
    grid: Optional[np.ndarray],
    width: int,
    height: int,
    res: float,
    origin_xy: Tuple[float, float],
    xy: Tuple[float, float],
    radius_m: float = 2.0,
) -> float:
    if grid is None or width <= 0 or height <= 0 or res <= 0.0:
        return 0.0
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    cx = int(math.floor((float(xy[0]) - ox) / res))
    cy = int(math.floor((float(xy[1]) - oy) / res))
    cr = max(1, int(round(radius_m / res)))
    y0, y1 = max(0, cy - cr), min(height, cy + cr + 1)
    x0, x1 = max(0, cx - cr), min(width, cx + cr + 1)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    patch = grid[y0:y1, x0:x1]
    return float(np.mean(patch >= 50)) if patch.size else 0.0


class FrontierBlacklist:
    """Escalating frontier failure blacklist: 1st fail 30s, 2nd 90s, 3rd until map changes (capped at 300s)."""

    def __init__(
        self,
        *,
        radius_m: float = 2.4,
        durations_sec: Tuple[float, float] = FRONTIER_BLACKLIST_DURATIONS_SEC,
        max_cap_sec: float = FRONTIER_BLACKLIST_MAX_SEC,
        map_change_delta: float = 0.15,
    ) -> None:
        self.radius_m = float(radius_m)
        self.durations_sec = durations_sec
        self.max_cap_sec = float(max_cap_sec)
        self.map_change_delta = float(map_change_delta)
        self.entries: List[Dict[str, Any]] = []

    def record_failure(self, xy: Tuple[float, float], now_mono: float, patch_occ_frac: float = 0.0) -> int:
        px, py = float(xy[0]), float(xy[1])
        for e in self.entries:
            if math.hypot(px - e["xy"][0], py - e["xy"][1]) <= self.radius_m:
                e["fail_count"] += 1
                fc = e["fail_count"]
                if fc == 1:
                    e["until_mono"] = float(now_mono) + float(self.durations_sec[0])
                elif fc == 2:
                    e["until_mono"] = float(now_mono) + float(self.durations_sec[1])
                else:
                    e["until_mono"] = float(now_mono) + self.max_cap_sec
                    e["until_map_change"] = True
                e["saved_occ_frac"] = float(patch_occ_frac)
                e["created_mono"] = float(now_mono)
                return fc
        self.entries.append(
            {
                "xy": (px, py),
                "fail_count": 1,
                "until_mono": float(now_mono) + float(self.durations_sec[0]),
                "until_map_change": False,
                "saved_occ_frac": float(patch_occ_frac),
                "created_mono": float(now_mono),
            }
        )
        return 1

    def prune(
        self,
        now_mono: float,
        grid: Optional[np.ndarray] = None,
        width: int = 0,
        height: int = 0,
        res: float = 0.05,
        origin_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        kept: List[Dict[str, Any]] = []
        for e in self.entries:
            if float(now_mono) >= float(e["until_mono"]):
                continue
            if e.get("until_map_change") and grid is not None:
                cur_occ = _patch_occ_fraction(grid, width, height, res, origin_xy, e["xy"])
                if abs(cur_occ - float(e.get("saved_occ_frac", 0.0))) >= self.map_change_delta:
                    continue
            kept.append(e)
        self.entries = kept

    def is_blocked(self, xy: Tuple[float, float], now_mono: float) -> bool:
        px, py = float(xy[0]), float(xy[1])
        for e in self.entries:
            if float(now_mono) < float(e["until_mono"]) and math.hypot(px - e["xy"][0], py - e["xy"][1]) <= self.radius_m:
                return True
        return False


def _build_planning_grid(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    *,
    obstacle_clearance_m: float = 0.20,
) -> Optional[Tuple[np.ndarray, int, int, float, int, float, float]]:
    """Build ONE unified inflated traversability grid shared by Dijkstra, BFS, and frontier scoring.

    Guarantees 0% finder-vs-follower mismatch between find_best_frontier_bearing() and
    compute_grid_bfs_next_waypoint() / compute_grid_bfs_path_length().
    Returns (safe_trav, hc, wc, eff_res, step, ox, oy) or None.
    """
    if width < 4 or height < 4 or resolution <= 0.0 or len(grid_data) < width * height:
        return None
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    total_cells = width * height
    # Keep <=0.20m eff_res on normal venues (up to ~35m x 35m), smoothly allowing up to 0.28m on huge 50m+ halls
    # so 1 Hz Dijkstra stays fast (<50ms) on Orin NX regardless of venue size.
    max_eff_res = 0.28 if total_cells > 500_000 else 0.20
    target_coarse = 6500.0 if total_cells > 500_000 else 5000.0
    max_step = max(1, int(round(max_eff_res / resolution)))
    step = min(max_step, max(1, int(math.ceil(math.sqrt(float(total_cells) / target_coarse)))))

    grid = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
    if step > 1:
        hc, wc = height // step, width // step
        if hc < 3 or wc < 3:
            return None
        sub = grid[: hc * step, : wc * step].reshape(hc, step, wc, step)
        occ_frac = np.mean(sub >= 50, axis=(1, 3))
        occ = occ_frac >= (0.15 if step >= 3 else 0.01)
        traversable = (~occ) & np.any(sub == 0, axis=(1, 3))
        eff_res = resolution * step
    else:
        hc, wc = height, width
        occ = grid >= 50
        traversable = grid == 0
        eff_res = resolution

    # Exact physical clearance (<= 0.20m) so 0.75m doorways & 0.90m corridors never pinch shut
    eff_clear = min(float(obstacle_clearance_m), 0.20)
    pad = 0 if eff_res >= 0.18 else max(1, int(round(eff_clear / eff_res)))
    if pad > 0 and np.any(occ):
        padded = np.pad(occ.astype(np.int32), ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
        cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0).cumsum(axis=0).cumsum(axis=1)
        win = 2 * pad + 1
        occ_near = (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) > 0
        safe_trav = traversable & (~occ_near)
    else:
        safe_trav = traversable.copy()

    return safe_trav, hc, wc, float(eff_res), int(step), ox, oy


def extract_dijkstra_lookahead_waypoint(
    parent_r: np.ndarray,
    parent_c: np.ndarray,
    start_rc: Tuple[int, int],
    goal_rc: Tuple[int, int],
    eff_res: float,
    ox: float,
    oy: float,
    start_xy: Tuple[float, float],
    *,
    lookahead_m: float = 1.6,
) -> Optional[Tuple[float, float]]:
    """Trace back a wall-free lookahead waypoint directly from Dijkstra parent pointers."""
    path: List[Tuple[int, int]] = []
    r, c = int(goal_rc[0]), int(goal_rc[1])
    sr, sc = int(start_rc[0]), int(start_rc[1])
    max_steps = int(parent_r.size) + 2
    steps = 0
    while steps < max_steps:
        path.append((r, c))
        if r == sr and c == sc:
            break
        pr, pc = int(parent_r[r, c]), int(parent_c[r, c])
        if pr < 0 or pc < 0:
            return None
        r, c = pr, pc
        steps += 1
    else:
        return None
    path.reverse()
    if len(path) < 2:
        wx = ox + (goal_rc[1] + 0.5) * eff_res
        wy = oy + (goal_rc[0] + 0.5) * eff_res
        return round(wx, 2), round(wy, 2)
    for pr, pc in path[1:]:
        wx = ox + (pc + 0.5) * eff_res
        wy = oy + (pr + 0.5) * eff_res
        if math.hypot(wx - float(start_xy[0]), wy - float(start_xy[1])) >= float(lookahead_m):
            return round(wx, 2), round(wy, 2)
    pr, pc = path[-1]
    return round(ox + (pc + 0.5) * eff_res, 2), round(oy + (pr + 0.5) * eff_res, 2)


def compute_dijkstra_cost_fields(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    start_xy: Tuple[float, float],
    *,
    visited_bins: Optional[Any] = None,
    bin_size_m: float = 1.0,
    visit_cost_k: float = VISIT_COST_K,
    obstacle_clearance_m: float = GO2_INFLATE_RADIUS_M,
    return_parents: bool = False,
) -> Optional[Tuple[Any, ...]]:
    """Single-source cost-weighted Dijkstra on the unified inflated occupancy grid.

    Step cost = step_len_m * (1.0 + visit_cost_k * cell_visit_count), so paths genuinely prefer
    clean unvisited corridors over heavily revisited hallways.
    Returns (total_cost, bfs_dist_m, revisit_cost, eff_res, ox, oy[, parent_r, parent_c, (sr, sc)]).
    """
    pg = _build_planning_grid(
        grid_data, width, height, resolution, origin_xy, obstacle_clearance_m=obstacle_clearance_m
    )
    if pg is None:
        return None
    safe_trav, hc, wc, eff_res, step, ox, oy = pg
    sc_raw = int(math.floor((float(start_xy[0]) - ox) / resolution))
    sr_raw = int(math.floor((float(start_xy[1]) - oy) / resolution))
    edge_tol_cells = max(1, int(math.ceil(0.45 / resolution)))
    if not (-edge_tol_cells <= sc_raw < width + edge_tol_cells and -edge_tol_cells <= sr_raw < height + edge_tol_cells):
        return None
    sc_raw = max(0, min(width - 1, sc_raw))
    sr_raw = max(0, min(height - 1, sr_raw))
    sc = min(wc - 1, sc_raw // step) if step > 1 else sc_raw
    sr = min(hc - 1, sr_raw // step) if step > 1 else sr_raw

    safe_trav[max(0, sr - 1) : min(hc, sr + 2), max(0, sc - 1) : min(wc, sc + 2)] = True

    cell_visit_mult = np.ones((hc, wc), dtype=np.float64)
    if visited_bins and visit_cost_k > 0.0:
        is_dict = isinstance(visited_bins, dict)
        for r in range(hc):
            wy = oy + (r + 0.5) * eff_res
            by = int(math.floor(wy / bin_size_m))
            for c in range(wc):
                wx = ox + (c + 0.5) * eff_res
                bx = int(math.floor(wx / bin_size_m))
                vc = float(visited_bins.get((bx, by), 0)) if is_dict else (1.0 if (bx, by) in visited_bins else 0.0)
                if vc > 0.0:
                    cell_visit_mult[r, c] = 1.0 + float(visit_cost_k) * min(vc, 25.0)

    total_cost = np.full((hc, wc), np.inf, dtype=np.float64)
    bfs_dist = np.full((hc, wc), np.inf, dtype=np.float64)
    revisit_cost = np.full((hc, wc), np.inf, dtype=np.float64)
    parent_r = np.full((hc, wc), -1, dtype=np.int32)
    parent_c = np.full((hc, wc), -1, dtype=np.int32)
    total_cost[sr, sc] = 0.0
    bfs_dist[sr, sc] = 0.0
    revisit_cost[sr, sc] = 0.0

    pq: List[Tuple[float, int, int]] = [(0.0, sr, sc)]
    diag_res = eff_res * math.SQRT2 if hasattr(math, "SQRT2") else eff_res * 1.41421356237
    nbrs = (
        (-1, 0, eff_res), (1, 0, eff_res), (0, -1, eff_res), (0, 1, eff_res),
        (-1, -1, diag_res), (-1, 1, diag_res), (1, -1, diag_res), (1, 1, diag_res),
    )
    while pq:
        cur_c, r, c = heapq.heappop(pq)
        if cur_c > total_cost[r, c]:
            continue
        cur_d = bfs_dist[r, c]
        cur_rev = revisit_cost[r, c]
        for dr, dc, step_m in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < hc and 0 <= nc < wc and safe_trav[nr, nc]:
                mult = cell_visit_mult[nr, nc]
                nd = cur_d + step_m
                nrev = cur_rev + step_m * (mult - 1.0)
                nc_tot = cur_c + step_m * mult
                if nc_tot < total_cost[nr, nc]:
                    total_cost[nr, nc] = nc_tot
                    bfs_dist[nr, nc] = nd
                    revisit_cost[nr, nc] = nrev
                    parent_r[nr, nc] = r
                    parent_c[nr, nc] = c
                    heapq.heappush(pq, (nc_tot, nr, nc))

    if return_parents:
        return total_cost, bfs_dist, revisit_cost, eff_res, ox, oy, parent_r, parent_c, (sr, sc)
    return total_cost, bfs_dist, revisit_cost, eff_res, ox, oy


def is_fused_map_blocked_ahead(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    pose_xy_yaw: Tuple[float, float, float],
    *,
    probe_dists_m: Sequence[float] = (0.42, 0.62),
    half_width_m: float = 0.18,
    min_furniture_occ: int = 85,
    max_furniture_occ: int = 94,
) -> bool:
    """Check whether /go2/fused_map has stamped semantic furniture cells (85..94: chairs=85, tables/desks=90) directly ahead.

    Explicitly ignores SLAM walls (100) and hazards (95) — which 2D LiDAR and VLM shields already guard — so Go2
    never misclassifies a normal corridor wall or doorway jamb as a furniture/table trap!
    """
    if width < 3 or height < 3 or resolution <= 0.0 or len(grid_data) < width * height:
        return False
    grid = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    rx, ry, ryaw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
    cos_y, sin_y = math.cos(ryaw), math.sin(ryaw)
    lat_offsets = (-float(half_width_m), 0.0, float(half_width_m)) if half_width_m > 0.0 else (0.0,)
    lo, hi = int(min_furniture_occ), int(max_furniture_occ)
    for d in probe_dists_m:
        df = float(d)
        for lat in lat_offsets:
            wx = rx + df * cos_y - lat * sin_y
            wy = ry + df * sin_y + lat * cos_y
            gc = int(math.floor((wx - ox) / resolution))
            gr = int(math.floor((wy - oy) / resolution))
            if 0 <= gc < width and 0 <= gr < height:
                val = int(grid[gr, gc])
                if lo <= val <= hi:
                    return True
    return False


def compute_map_clearance_field(safe_trav: np.ndarray, eff_res: float) -> np.ndarray:
    """Fast multi-source BFS distance transform giving obstacle clearance (m) for every traversable cell."""
    h, w = safe_trav.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    q: Deque[Tuple[int, int]] = deque()
    for r in range(h):
        for c in range(w):
            if (not safe_trav[r, c]) or r == 0 or r == h - 1 or c == 0 or c == w - 1:
                if not safe_trav[r, c]:
                    dist[r, c] = 0
                    q.append((r, c))
    if not q:
        # No obstacles at all -> high uniform clearance
        return np.full((h, w), 2.0, dtype=np.float64)
    while q:
        r, c = q.popleft()
        nd = dist[r, c] + 1
        if r > 0 and dist[r - 1, c] < 0:
            dist[r - 1, c] = nd
            q.append((r - 1, c))
        if r + 1 < h and dist[r + 1, c] < 0:
            dist[r + 1, c] = nd
            q.append((r + 1, c))
        if c > 0 and dist[r, c - 1] < 0:
            dist[r, c - 1] = nd
            q.append((r, c - 1))
        if c + 1 < w and dist[r, c + 1] < 0:
            dist[r, c + 1] = nd
            q.append((r, c + 1))
    return np.maximum(0.0, dist.astype(np.float64)) * float(eff_res)


def find_map_escape_anchor(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    robot_xy: Tuple[float, float],
    *,
    trail_xy: Sequence[Tuple[float, float]] = (),
    visited_targets: Sequence[Tuple[float, float]] = (),
    min_escape_dist_m: float = 2.0,
    max_escape_dist_m: float = 6.5,
    min_clearance_m: float = 0.55,
    lookahead_m: float = 1.4,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Use the live generating map to route Go2 out of a cluttered/under-table trap to the nearest wide-open space.

    Relaxes a 0.55m local start bubble so Go2 can plan an exit even if currently sitting inside a painted furniture
    or inflated obstacle cell, then scores reachable open cells by clearance distance transform & path cost.
    Returns (escape_anchor_xy, lookahead_waypoint_xy) or None.
    """
    pg = _build_planning_grid(grid_data, width, height, resolution, origin_xy, obstacle_clearance_m=0.20)
    if pg is None:
        return None
    safe_trav, hc, wc, eff_res, step, ox, oy = pg
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    sc_raw = int(math.floor((rx - ox) / resolution))
    sr_raw = int(math.floor((ry - oy) / resolution))
    if not (0 <= sc_raw < width and 0 <= sr_raw < height):
        return None
    sc = min(wc - 1, sc_raw // step) if step > 1 else sc_raw
    sr = min(hc - 1, sr_raw // step) if step > 1 else sr_raw

    # Measure true obstacle clearance BEFORE relaxing the local start bubble!
    clear_g = compute_map_clearance_field(safe_trav, eff_res)

    # Relax local start bubble (~0.55m) so a robot wedged inside a table/chair footprint can still route out
    esc_trav = safe_trav.copy()
    relax_r = max(2, int(round(0.55 / eff_res)))
    esc_trav[max(0, sr - relax_r) : min(hc, sr + relax_r + 1), max(0, sc - relax_r) : min(wc, sc + relax_r + 1)] = True

    dist_g = np.full((hc, wc), np.inf, dtype=np.float64)
    parent_r = np.full((hc, wc), -1, dtype=np.int32)
    parent_c = np.full((hc, wc), -1, dtype=np.int32)
    dist_g[sr, sc] = 0.0
    pq: List[Tuple[float, int, int]] = [(0.0, sr, sc)]
    diag_res = eff_res * 1.41421356237
    nbrs = (
        (-1, 0, eff_res), (1, 0, eff_res), (0, -1, eff_res), (0, 1, eff_res),
        (-1, -1, diag_res), (-1, 1, diag_res), (1, -1, diag_res), (1, 1, diag_res),
    )
    max_search_d = float(max_escape_dist_m) + 2.0
    while pq:
        cur_d, r, c = heapq.heappop(pq)
        if cur_d > dist_g[r, c] or cur_d > max_search_d:
            continue
        for dr, dc, step_m in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < hc and 0 <= nc < wc and esc_trav[nr, nc]:
                nd = cur_d + step_m
                if nd < dist_g[nr, nc] and nd <= max_search_d:
                    dist_g[nr, nc] = nd
                    parent_r[nr, nc] = r
                    parent_c[nr, nc] = c
                    heapq.heappush(pq, (nd, nr, nc))

    ref_pts = list(trail_xy) + list(visited_targets)
    ref_arr = np.asarray(ref_pts, dtype=np.float64) if ref_pts else None

    best_strict: Optional[Tuple[float, Tuple[int, int], Tuple[float, float]]] = None
    best_fallback: Optional[Tuple[float, Tuple[int, int], Tuple[float, float]]] = None
    for r in range(hc):
        for c in range(wc):
            if not safe_trav[r, c]:
                continue
            d = float(dist_g[r, c])
            if not math.isfinite(d) or d < float(min_escape_dist_m) or d > float(max_escape_dist_m):
                continue
            clr = float(clear_g[r, c])
            if clr < 0.25:
                continue
            wx = ox + (c + 0.5) * eff_res
            wy = oy + (r + 0.5) * eff_res
            score = 2.5 * min(clr, 2.0) - 0.25 * d
            if clr >= float(min_clearance_m):
                if best_strict is None or score > best_strict[0]:
                    best_strict = (score, (r, c), (round(wx, 2), round(wy, 2)))
            else:
                if best_fallback is None or score > best_fallback[0]:
                    best_fallback = (score, (r, c), (round(wx, 2), round(wy, 2)))

    chosen = best_strict if best_strict is not None else best_fallback
    if chosen is None:
        return None
    _, goal_rc, anchor_xy = chosen
    wp = extract_dijkstra_lookahead_waypoint(
        parent_r, parent_c, (sr, sc), goal_rc, eff_res, ox, oy, (rx, ry), lookahead_m=lookahead_m
    )
    return anchor_xy, (wp if wp is not None else anchor_xy)


def has_missing_map_beyond_door(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    door_xy: Tuple[float, float],
    normal_yaw: float,
    *,
    check_dist_m: float = 1.5,
    box_radius_m: float = 1.2,
) -> float:
    """Return fraction [0.0, 1.0] of unknown (-1) map cells beyond a candidate opening along normal_yaw."""
    if width < 4 or height < 4 or resolution <= 0.0 or len(grid_data) < width * height:
        return 0.0
    grid = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    px = float(door_xy[0]) + float(check_dist_m) * math.cos(float(normal_yaw))
    py = float(door_xy[1]) + float(check_dist_m) * math.sin(float(normal_yaw))
    cx = int(math.floor((px - ox) / resolution))
    cy = int(math.floor((py - oy) / resolution))
    cr = max(1, int(round(float(box_radius_m) / resolution)))
    y0, y1 = max(0, cy - cr), min(height, cy + cr + 1)
    x0, x1 = max(0, cx - cr), min(width, cx + cr + 1)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    patch = grid[y0:y1, x0:x1]
    return round(float(np.mean(patch == -1)), 4) if patch.size else 0.0


def compute_scan_to_map_consistency(
    ranges: Sequence[float],
    angle_min: float,
    angle_inc: float,
    pose_xy_yaw: Tuple[float, float, float],
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    *,
    range_min: float = 0.12,
    range_max: float = 12.0,
) -> float:
    """Fraction of valid live /scan endpoints landing on occupied (>=50) or 1-cell-adjacent /map cells."""
    if not ranges or width < 3 or height < 3 or resolution <= 0.0 or len(grid_data) < width * height:
        return 0.0
    arr = np.asarray(ranges, dtype=np.float64)
    angles = angle_min + np.arange(len(arr), dtype=np.float64) * angle_inc
    valid = np.isfinite(arr) & (arr >= range_min) & (arr <= range_max)
    if not np.any(valid):
        return 0.0

    rx, ry, ryaw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    grid = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
    occ = grid >= 50
    r_cells = max(1, int(round(0.10 / float(resolution))))

    world_a = ryaw + angles[valid]
    ex = rx + arr[valid] * np.cos(world_a)
    ey = ry + arr[valid] * np.sin(world_a)
    cols = np.floor((ex - ox) / resolution).astype(np.int64)
    rows = np.floor((ey - oy) / resolution).astype(np.int64)

    hits = 0
    total = 0
    in_bounds = 0
    for r, c in zip(rows.tolist(), cols.tolist()):
        if not (0 <= r < height and 0 <= c < width):
            continue
        in_bounds += 1
        r0, r1 = max(0, r - r_cells), min(height, r + r_cells + 1)
        c0, c1 = max(0, c - r_cells), min(width, c + r_cells + 1)
        # Skip endpoints landing entirely in unmapped (-1) space (e.g., looking through an open
        # doorway into a brand-new room) so unexplored territory is never misclassified as SLAM drift.
        if np.all(grid[r0:r1, c0:c1] < 0):
            continue
        total += 1
        if np.any(occ[r0:r1, c0:c1]):
            hits += 1
    if total > 0:
        return round(hits / float(total), 4)
    return 1.0 if in_bounds > 0 else 0.0


class LidarOpeningTracker:
    """Continuous 2D horizontal-slab LiDAR opening detector (0.6-1.5m co-linear wall gaps)."""

    def __init__(
        self,
        *,
        min_width_m: float = OPENING_MIN_WIDTH_M,
        max_width_m: float = OPENING_MAX_WIDTH_M,
        wall_line_tol_m: float = OPENING_WALL_LINE_TOL_M,
        consec_scans: int = OPENING_CONSEC_SCANS,
        merge_radius_m: float = OPENING_MERGE_RADIUS_M,
    ) -> None:
        self.min_width_m = float(min_width_m)
        self.max_width_m = float(max_width_m)
        self.wall_line_tol_m = float(wall_line_tol_m)
        self.consec_scans = max(1, int(consec_scans))
        self.merge_radius_m = float(merge_radius_m)
        self.candidates: List[Dict[str, Any]] = []

    def process_scan(
        self,
        ranges: Sequence[float],
        angle_min: float,
        angle_inc: float,
        pose_xy_yaw: Tuple[float, float, float],
        *,
        vx: float = 0.0,
        vyaw: float = 0.0,
        range_min: float = 0.12,
        range_max: float = 12.0,
        allow_turning: bool = False,
    ) -> List[Dict[str, Any]]:
        """Detect co-linear 0.6-1.5m wall openings; returns newly confirmed candidates."""
        if not ranges or abs(vx) > 0.50 or (not allow_turning and abs(vyaw) > 0.35):
            return []
        arr = np.asarray(ranges, dtype=np.float64)
        n = len(arr)
        if n < 16:
            return []
        angles = angle_min + np.arange(n, dtype=np.float64) * angle_inc
        rx, ry, ryaw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])

        # A beam is "deep" if >= 2.8m or +inf
        is_deep = (~np.isfinite(arr)) | (arr >= 2.8) | (arr > range_max)
        seen_now: List[Dict[str, Any]] = []
        i = 1
        while i < n - 1:
            if not is_deep[i]:
                i += 1
                continue
            j = i
            while j < n - 1 and is_deep[j]:
                j += 1
            if i > 0 and j < n and np.isfinite(arr[i - 1]) and np.isfinite(arr[j]):
                rL, aL = float(arr[i - 1]), float(angles[i - 1])
                rR, aR = float(arr[j]), float(angles[j])
                if range_min <= rL <= 6.5 and range_min <= rR <= 6.5:
                    xL, yL = rL * math.cos(aL), rL * math.sin(aL)
                    xR, yR = rR * math.cos(aR), rR * math.sin(aR)
                    chord = math.hypot(xR - xL, yR - yL)
                    # Same wall line check: jambs must not be two unrelated objects at wildly different depths!
                    depth_diff = abs(rL - rR)
                    if self.min_width_m <= chord <= self.max_width_m and depth_diff <= max(self.wall_line_tol_m, 0.45 * chord):
                        cx_loc, cy_loc = 0.5 * (xL + xR), 0.5 * (yL + yR)
                        wx = rx + cx_loc * math.cos(ryaw) - cy_loc * math.sin(ryaw)
                        wy = ry + cx_loc * math.sin(ryaw) + cy_loc * math.cos(ryaw)
                        # Wall normal points from robot toward doorway center
                        nyaw = math.atan2(wy - ry, wx - rx)
                        seen_now.append({"center_xy": (round(wx, 3), round(wy, 3)), "width_m": round(chord, 3), "normal_yaw": round(nyaw, 3)})
            i = j + 1

        newly_confirmed: List[Dict[str, Any]] = []
        for det in seen_now:
            wx, wy = det["center_xy"]
            matched = None
            for cand in self.candidates:
                if math.hypot(wx - cand["center_xy"][0], wy - cand["center_xy"][1]) <= self.merge_radius_m:
                    matched = cand
                    break
            if matched is None:
                cand = {
                    "center_xy": (wx, wy),
                    "width_m": det["width_m"],
                    "normal_yaw": det["normal_yaw"],
                    "hits": 1,
                    "confirmed": self.consec_scans <= 1,
                }
                self.candidates.append(cand)
                if cand["confirmed"]:
                    newly_confirmed.append(cand)
            else:
                matched["hits"] += 1
                matched["width_m"] = round(0.5 * (matched["width_m"] + det["width_m"]), 3)
                if not matched["confirmed"] and matched["hits"] >= self.consec_scans:
                    matched["confirmed"] = True
                    newly_confirmed.append(matched)
        return newly_confirmed


class DoorJobManager:
    """Manages job-based doorways, dual-authority VLM+LiDAR fusion, virtual-wall stamp/unstamp, and 2-view verification."""

    def __init__(self) -> None:
        self.jobs: List[Dict[str, Any]] = []
        self._next_id: int = 1

    def upsert_candidate(
        self,
        center_xy: Tuple[float, float],
        normal_yaw: float,
        width_m: float,
        *,
        source: str = "lidar_opening",
    ) -> Tuple[Dict[str, Any], bool]:
        cx, cy = float(center_xy[0]), float(center_xy[1])
        for j in self.jobs:
            if math.hypot(cx - j["center_xy"][0], cy - j["center_xy"][1]) <= OPENING_MERGE_RADIUS_M:
                j["hits"] += 1
                j["width_m"] = round(float(width_m), 3)
                return j, False
        job = {
            "job_id": self._next_id,
            "center_xy": (cx, cy),
            "normal_yaw": float(normal_yaw),
            "width_m": float(width_m),
            "hits": 1,
            "vlm_state": "unknown",
            "material": "unknown",
            "glass_suspect": False,
            "crossed_before": False,
            "fail_count": 0,
            "cooldown_until_mono": 0.0,
            "status": "unexplored",
            "virtual_wall_active": False,
            "source": source,
        }
        self._next_id += 1
        self.jobs.append(job)
        return job, True

    def apply_vlm_fusion(
        self,
        job_id: int,
        *,
        lidar_clear: bool,
        vlm_state: str,
        material: str = "solid",
        erratic_returns: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Apply Section 3d fusion table and return (job, event_name)."""
        for j in self.jobs:
            if int(j["job_id"]) != int(job_id):
                continue
            st = (vlm_state or "unknown").strip().lower()
            mat = (material or "solid").strip().lower()
            j["vlm_state"] = st
            j["material"] = mat

            if erratic_returns and mat == "glass":
                j["glass_suspect"] = True
                j["status"] = "GLASS_CLOSED"
                j["virtual_wall_active"] = True
                return j, "GLASS_CLOSED"
            if lidar_clear and st == "closed" and mat == "glass":
                j["glass_suspect"] = True
                j["status"] = "GLASS_CLOSED"
                j["virtual_wall_active"] = True
                return j, "GLASS_CLOSED"
            if not lidar_clear and st == "closed":
                j["status"] = "CLOSED_DOOR"
                j["virtual_wall_active"] = True
                return j, "DOOR_REJECTED"
            if lidar_clear and st == "open":
                j["glass_suspect"] = False
                j["virtual_wall_active"] = False
                j["status"] = "ready"
                return j, "DOOR_CONFIRMED"
            j["status"] = "retry"
            return j, "DOOR_VERIFY_FAIL"
        return None, ""

    def try_unstamp_virtual_wall(self, job_id: int, *, fresh_vlm_open: bool, lidar_clear: bool) -> bool:
        """Remove GLASS_CLOSED/CLOSED_DOOR virtual wall ONLY after fresh VLM open AND LiDAR clearance."""
        for j in self.jobs:
            if int(j["job_id"]) != int(job_id):
                continue
            if fresh_vlm_open and lidar_clear:
                j["virtual_wall_active"] = False
                j["glass_suspect"] = False
                j["vlm_state"] = "open"
                j["status"] = "ready"
                return True
            return False
        return False

    def active_virtual_walls(self) -> List[Dict[str, Any]]:
        return [
            {
                "center_xy": j["center_xy"],
                "normal_yaw": j["normal_yaw"],
                "width_m": j["width_m"],
                "active": True,
            }
            for j in self.jobs
            if j.get("virtual_wall_active")
        ]

    @staticmethod
    def evaluate_door_verify_gate(
        job: Dict[str, Any],
        views: Sequence[Dict[str, Any]],
        *,
        loc_healthy: bool,
        scan_consistency: float,
        local_lidar_clear: bool,
        forward_room_depth_m: float,
        wall_thickness_m: float = 0.25,
        floor_drop: bool = False,
        erratic_returns: bool = False,
        vlm_available: bool = True,
    ) -> Tuple[str, str]:
        """Hard DOOR_VERIFY gate: 2-view requirement for first cross / glass / unknown / erratic; local LiDAR clearance."""
        if not vlm_available:
            return "DEFER_VLM_UNAVAILABLE", "vlm_unavailable"
        if not loc_healthy or float(scan_consistency) < DOOR_VERIFY_MIN_SCAN_CONSISTENCY:
            return "HOLD_RELOCALIZE", "low_scan_to_map_consistency"
        if floor_drop:
            return "REJECT", "floor_drop"
        if not local_lidar_clear:
            return "REJECT", "insufficient_local_lidar_clearance"
        if float(forward_room_depth_m) <= float(wall_thickness_m) + 1.5:
            return "REJECT", "insufficient_depth_beyond_door"

        for v in views:
            st = str(v.get("state", "unknown")).strip().lower()
            mat = str(v.get("material", "solid")).strip().lower()
            if st == "closed" or bool(v.get("hazard")) or (mat == "glass" and st != "open"):
                return "REJECT", "vlm_closed_or_hazard"

        mat_job = str(job.get("material", "unknown")).strip().lower()
        needs_two_views = (
            (not bool(job.get("crossed_before", False)))
            or mat_job in ("glass", "mixed", "unknown")
            or bool(job.get("glass_suspect", False))
            or bool(erratic_returns)
        )
        req_views = 2 if needs_two_views else 1
        open_views = [
            v for v in views
            if str(v.get("state", "")).strip().lower() == "open" and float(v.get("confidence", 0.0)) >= 0.80
        ]
        if len(open_views) < req_views:
            if len(views) >= DOOR_VERIFY_MAX_FAILURES:
                return "UNVERIFIABLE", "max_verify_views_exceeded"
            return "NEED_ANOTHER_VIEW", "require_two_views"
        return "PASS", "verified_open"


def should_close_loop_return(
    loop_return_active: bool,
    loop_closed: bool,
    pose_xy: Tuple[float, float],
    start_xy: Optional[Tuple[float, float]],
    *,
    close_radius_m: float = 1.6,
) -> bool:
    """Close LOOP_RETURN unconditionally once Go2 reaches within close_radius_m of start_xy."""
    if not loop_return_active or loop_closed or start_xy is None:
        return False
    return math.hypot(float(pose_xy[0]) - float(start_xy[0]), float(pose_xy[1]) - float(start_xy[1])) <= float(close_radius_m)


class DoorVerifyController:
    """Deadlock-free 2-view staging verification controller for side/unverified doorways.

    Lifecycle: APPROACH_STAGING -> ALIGN_HEADING -> WAIT_VIEW_1 -> SHIFT_VIEW_2 -> WAIT_VIEW_2 -> PASS | REJECT.
    Reads strictly fresh VLM frames (vlm_seq > await_seq_target), checks scan-to-map localization consistency,
    live local LiDAR gap clearance, and DoorJobManager.evaluate_door_verify_gate().
    """

    def __init__(self, *, staging_tol_m: float = 1.05, view2_shift_deg: float = 12.0) -> None:
        self.staging_tol_m = float(staging_tol_m)
        self.view2_shift_rad = math.radians(float(view2_shift_deg))
        self.reset()

    def reset(self) -> None:
        self.active_door_key: Optional[Tuple[int, int]] = None
        self.phase: str = "IDLE"
        self.views: List[Dict[str, Any]] = []
        self.await_seq_target: int = 0
        self.wait_start_mono: float = 0.0
        self.view2_target_yaw: float = 0.0

    def step(
        self,
        door: Dict[str, Any],
        pose: Tuple[float, float, float],
        now_mono: float,
        *,
        vlm_seq: int,
        vlm_guidance: Dict[str, Any],
        doorway_gap: Optional[Dict[str, Any]],
        scan_consistency: float = 1.0,
        loc_healthy: bool = True,
        vlm_available: bool = True,
        vlm_wait_timeout_sec: float = 9.0,
        hard_safety_trigger: str = "",
    ) -> Dict[str, Any]:
        if hard_safety_trigger:
            return {
                "status": "DEFER",
                "cmd": (0.0, 0.0),
                "reason": f"safety:{hard_safety_trigger}",
                "stamp_virtual_wall": False,
                "virtual_wall_kind": "",
            }

        d_xy = tuple(door["door_xy"])
        d_key = (int(round(float(d_xy[0]) * 10.0)), int(round(float(d_xy[1]) * 10.0)))
        if self.active_door_key != d_key or self.phase == "IDLE":
            self.reset()
            self.active_door_key = d_key
            self.phase = "APPROACH_STAGING"

        rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
        app_xy = door.get("approach_xy") or d_xy
        d_app = math.hypot(float(app_xy[0]) - rx, float(app_xy[1]) - ry)

        if self.phase == "APPROACH_STAGING":
            if d_app > self.staging_tol_m:
                return {
                    "status": "APPROACHING",
                    "cmd": None,
                    "reason": "DOOR_VERIFY_APPROACH",
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }
            self.phase = "ALIGN_HEADING"

        door_yaw = math.atan2(float(d_xy[1]) - ry, float(d_xy[0]) - rx)
        if self.phase == "ALIGN_HEADING":
            face_err = _wrap_pi(door_yaw - ryaw)
            if abs(face_err) > 0.22:
                return {
                    "status": "ALIGNING",
                    "cmd": (0.0, round(math.copysign(0.55, face_err), 3)),
                    "reason": "DOOR_VERIFY_ALIGN",
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }
            self.phase = "WAIT_VIEW_1"
            self.await_seq_target = int(vlm_seq)
            self.wait_start_mono = float(now_mono)
            return {
                "status": "REQUEST_VLM",
                "cmd": (0.0, 0.0),
                "reason": "DOOR_VERIFY_WAIT_1",
                "stamp_virtual_wall": False,
                "virtual_wall_kind": "",
            }

        if self.phase == "SHIFT_VIEW_2":
            shift_err = _wrap_pi(self.view2_target_yaw - ryaw)
            if abs(shift_err) > 0.12:
                return {
                    "status": "SHIFTING_VIEW_2",
                    "cmd": (0.0, round(math.copysign(0.45, shift_err), 3)),
                    "reason": "DOOR_VERIFY_SHIFT_2",
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }
            self.phase = "WAIT_VIEW_2"
            self.await_seq_target = int(vlm_seq)
            self.wait_start_mono = float(now_mono)
            return {
                "status": "REQUEST_VLM",
                "cmd": (0.0, 0.0),
                "reason": "DOOR_VERIFY_WAIT_2",
                "stamp_virtual_wall": False,
                "virtual_wall_kind": "",
            }

        if self.phase in ("WAIT_VIEW_1", "WAIT_VIEW_2"):
            wait_reason = "DOOR_VERIFY_WAIT_1" if self.phase == "WAIT_VIEW_1" else "DOOR_VERIFY_WAIT_2"
            if int(vlm_seq) <= self.await_seq_target:
                if (float(now_mono) - self.wait_start_mono) >= float(vlm_wait_timeout_sec):
                    self.reset()
                    return {
                        "status": "DEFER",
                        "cmd": (0.0, 0.0),
                        "reason": "vlm_timeout",
                        "stamp_virtual_wall": False,
                        "virtual_wall_kind": "",
                    }
                return {
                    "status": "WAITING_VLM",
                    "cmd": (0.0, 0.0),
                    "reason": wait_reason,
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }

            # Strictly fresh VLM reply received (vlm_seq > await_seq_target)!
            st = str(vlm_guidance.get("front_door_state", "unknown")).strip().lower()
            mat = str(vlm_guidance.get("front_door_material", "unknown")).strip().lower()
            conf = float(vlm_guidance.get("front_door_conf", 0.0))
            if vlm_guidance.get("glass_door_ahead"):
                mat = "glass"
                if st == "unknown":
                    st = "closed"
            if vlm_guidance.get("closed_door_ahead") and st == "unknown":
                st = "closed"
            if (
                st == "unknown"
                and vlm_guidance.get("open_door_bearing_rad") is not None
                and abs(float(vlm_guidance["open_door_bearing_rad"])) <= 0.45
            ):
                st = "open"
                mat = "solid" if mat == "unknown" else mat
                conf = max(conf, 0.85)
            self.views.append(
                {
                    "state": st,
                    "material": mat,
                    "confidence": conf,
                    "hazard": bool(vlm_guidance.get("hazard_stop")),
                }
            )

            local_clear = bool(
                doorway_gap
                and doorway_gap.get("valid_scan", True)
                and not doorway_gap.get("front_bumper_blocked")
                and (
                    (
                        doorway_gap.get("gap_found")
                        and float(doorway_gap.get("gap_width_m", 0.0)) >= GO2_MIN_DOOR_WIDTH_M
                    )
                    or float(doorway_gap.get("narrow_front_m", 0.0)) >= 1.50
                )
            )
            fwd_depth = (
                max(
                    float(doorway_gap.get("narrow_front_m", 0.0)),
                    float(doorway_gap.get("gap_center_front_m", 0.0)),
                    float(doorway_gap.get("gap_max_depth_m", 0.0)),
                )
                if doorway_gap
                else 0.0
            )
            job_meta = {
                "material": door.get("material", mat if mat != "unknown" else "unknown"),
                "crossed_before": bool(door.get("crossed_before", False)),
                "glass_suspect": bool(door.get("glass_suspect", mat == "glass")),
            }
            decision, gate_reason = DoorJobManager.evaluate_door_verify_gate(
                job_meta,
                self.views,
                loc_healthy=loc_healthy,
                scan_consistency=scan_consistency,
                local_lidar_clear=local_clear,
                forward_room_depth_m=fwd_depth,
                vlm_available=vlm_available,
            )
            if decision == "PASS":
                self.reset()
                return {
                    "status": "PASS",
                    "cmd": None,
                    "reason": gate_reason,
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }
            if decision == "NEED_ANOTHER_VIEW":
                self.view2_target_yaw = _wrap_pi(door_yaw + self.view2_shift_rad)
                self.phase = "SHIFT_VIEW_2"
                return {
                    "status": "SHIFTING_VIEW_2",
                    "cmd": (0.0, 0.45),
                    "reason": "DOOR_VERIFY_SHIFT_2",
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }
            if decision == "HOLD_RELOCALIZE":
                self.reset()
                return {
                    "status": "HOLD_RELOCALIZE",
                    "cmd": (0.0, 0.0),
                    "reason": gate_reason,
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }
            if decision == "DEFER_VLM_UNAVAILABLE":
                self.reset()
                return {
                    "status": "DEFER",
                    "cmd": (0.0, 0.0),
                    "reason": gate_reason,
                    "stamp_virtual_wall": False,
                    "virtual_wall_kind": "",
                }

            is_glass = any(v.get("material") == "glass" for v in self.views)
            is_closed = any(v.get("state") == "closed" for v in self.views)
            self.reset()
            return {
                "status": "REJECT",
                "cmd": (0.0, 0.0),
                "reason": gate_reason,
                "stamp_virtual_wall": bool(is_glass or is_closed),
                "virtual_wall_kind": "GLASS_CLOSED" if is_glass else ("CLOSED_DOOR" if is_closed else ""),
            }

        self.reset()
        return {
            "status": "APPROACHING",
            "cmd": None,
            "reason": "DOOR_VERIFY_APPROACH",
            "stamp_virtual_wall": False,
            "virtual_wall_kind": "",
        }


class ExcursionLeash:
    """Enforces room excursion budgets: path distance, time, global return margin, BMS battery SOC, and recoveries."""

    def __init__(
        self,
        door_xy: Tuple[float, float],
        start_mono: float,
        *,
        max_path_m: float = EXCURSION_MAX_PATH_M,
        max_sec: float = EXCURSION_MAX_SEC,
        min_battery_soc_pct: float = EXCURSION_MIN_BATTERY_SOC_PCT,
        max_recoveries: int = EXCURSION_MAX_RECOVERIES,
    ) -> None:
        self.door_xy = (float(door_xy[0]), float(door_xy[1]))
        self.start_mono = float(start_mono)
        self.max_path_m = float(max_path_m)
        self.max_sec = float(max_sec)
        self.min_battery_soc_pct = float(min_battery_soc_pct)
        self.max_recoveries = int(max_recoveries)
        self.path_dist_m: float = 0.0
        self.recoveries: int = 0
        self._last_xy: Optional[Tuple[float, float]] = None

    def update_pose(self, xy: Tuple[float, float]) -> None:
        px, py = float(xy[0]), float(xy[1])
        if self._last_xy is not None:
            self.path_dist_m += math.hypot(px - self._last_xy[0], py - self._last_xy[1])
        self._last_xy = (px, py)

    def check_budget(
        self,
        now_mono: float,
        *,
        rem_global_sec: float,
        est_return_sec: float,
        battery_soc_pct: Optional[float] = None,
    ) -> Optional[str]:
        if self.path_dist_m >= self.max_path_m:
            return "path_distance"
        if (float(now_mono) - self.start_mono) >= self.max_sec:
            return "room_time"
        if float(rem_global_sec) <= float(est_return_sec) + 10.0:
            return "global_return_margin"
        if battery_soc_pct is not None and float(battery_soc_pct) <= self.min_battery_soc_pct:
            return "battery_low"
        if self.recoveries >= self.max_recoveries:
            return "recovery_limit"
        return None


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def estimate_return_time_sec(
    robot_xy: Tuple[float, float],
    start_xy: Tuple[float, float],
    *,
    bfs_dist_home_m: Optional[float] = None,
    last_known_bfs_home_m: float = 0.0,
    nominal_speed_mps: float = LOOP_RETURN_NOMINAL_SPEED_MPS,
    buffer_sec: float = LOOP_RETURN_BUFFER_SEC,
) -> float:
    """Continuously estimate safe time (s) needed to return home for loop closure.

    Uses live BFS path length when available; otherwise falls back conservatively to
    max(last_known_bfs_home_m, 2.0 * euclidean_dist_home).
    """
    if bfs_dist_home_m is not None and math.isfinite(bfs_dist_home_m) and bfs_dist_home_m >= 0.0:
        dist_home = float(bfs_dist_home_m)
    else:
        euclid = math.hypot(float(robot_xy[0]) - float(start_xy[0]), float(robot_xy[1]) - float(start_xy[1]))
        dist_home = max(float(last_known_bfs_home_m), 2.0 * euclid)
    return round(dist_home / max(0.05, float(nominal_speed_mps)) + float(buffer_sec), 2)


def effective_per_door_cap_sec(rem_time_sec: float, est_return_sec: float) -> float:
    """Per-door room exploration cap, bounded by remaining time before LOOP_RETURN margin."""
    return round(min(GAP_PER_DOOR_MAX_SEC, max(0.0, float(rem_time_sec) - float(est_return_sec))), 2)


def step_explore_phase(
    current_phase: str,
    *,
    elapsed_sec: float,
    max_duration_sec: float,
    est_return_sec: float,
    no_frontier_sec: float,
    since_new_target_sec: float,
    queued_doors_count: int,
    has_active_door: bool,
    battery_soc_pct: Optional[float] = None,
    min_battery_soc_pct: float = GLOBAL_MIN_BATTERY_SOC_PCT,
) -> Tuple[str, Optional[str]]:
    """Pure-function two-phase exploration state machine (MACRO_EXPLORE -> GAP_EXPLOIT -> LOOP_RETURN).

    Returns (next_phase, transition_reason_or_None). No reverse transition from GAP_EXPLOIT to MACRO_EXPLORE.
    """
    phase = str(current_phase or "MACRO_EXPLORE")
    rem_time = max(0.0, float(max_duration_sec) - float(elapsed_sec))

    if phase == "LOOP_RETURN":
        return "LOOP_RETURN", None

    if battery_soc_pct is not None and float(battery_soc_pct) < float(min_battery_soc_pct):
        return "LOOP_RETURN", "low_battery_return"

    if phase == "MACRO_EXPLORE":
        if rem_time <= float(est_return_sec):
            return "LOOP_RETURN", "return_margin_reached"

        macro_exhausted = (
            float(no_frontier_sec) >= MACRO_NO_FRONTIER_SEC
            and float(since_new_target_sec) >= MACRO_NO_NEW_TARGET_SEC
        )
        if macro_exhausted:
            if int(queued_doors_count) > 0 and rem_time >= float(est_return_sec) + GAP_MIN_DOOR_BUDGET_SEC:
                return "GAP_EXPLOIT", "macro_frontiers_exhausted"
            reason = "macro_exhausted_no_gap_budget" if int(queued_doors_count) > 0 else "macro_exhausted_empty_queue"
            return "LOOP_RETURN", reason

        if float(elapsed_sec) >= MACRO_TIME_FRAC_TO_EXPLOIT * float(max_duration_sec):
            if int(queued_doors_count) > 0 and rem_time >= float(est_return_sec) + GAP_MIN_DOOR_BUDGET_SEC:
                return "GAP_EXPLOIT", "macro_time_fraction_reached"
            # Empty queue (or insufficient door budget) at 55% stays in MACRO_EXPLORE until frontiers exhaust or return margin hits.
            return "MACRO_EXPLORE", None

        return "MACRO_EXPLORE", None

    if phase == "GAP_EXPLOIT":
        if rem_time <= float(est_return_sec):
            return "LOOP_RETURN", "return_margin_reached"
        if int(queued_doors_count) == 0 and (not bool(has_active_door)) and float(no_frontier_sec) >= GAP_NO_FRONTIER_SEC:
            return "LOOP_RETURN", "gap_queue_and_frontiers_exhausted"
        return "GAP_EXPLOIT", None

    return "MACRO_EXPLORE", None


class DeferredDoorQueue:
    """In-memory per-run queue of deferred open doorways for Phase-2 (GAP_EXPLOIT).

    Features:
      - Normal-aware deduplication & merge (distance <= 1.4m AND |delta_normal| <= 45 deg).
      - Re-queue carve-out if a door previously marked failed(reclassified_closed) is later reopened.
      - Dynamic BFS path-cost re-ordering from Go2's live pose on every pop.
      - Pop-time re-validation against known_open_doors, retry limit (MAX_DOOR_RETRIES_COUNT=2),
        and separate safety-abort cooldown cap (MAX_SAFETY_ABORTS_PER_DOOR_COUNT=3).
      - Emits structured door_lifecycle records for single-source metrics aggregation.
    """

    def __init__(
        self,
        *,
        dedup_radius_m: float = DOOR_DEDUP_RADIUS_M,
        dedup_normal_deg: float = DOOR_DEDUP_NORMAL_DEG,
        max_retries: int = MAX_DOOR_RETRIES_COUNT,
        max_safety_aborts: int = MAX_SAFETY_ABORTS_PER_DOOR_COUNT,
        safety_cooldown_sec: float = DOOR_SAFETY_COOLDOWN_SEC,
    ) -> None:
        self.dedup_radius_m = float(dedup_radius_m)
        self.dedup_normal_rad = math.radians(float(dedup_normal_deg))
        self.max_retries = int(max_retries)
        self.max_safety_aborts = int(max_safety_aborts)
        self.safety_cooldown_sec = float(safety_cooldown_sec)
        self._next_qid: int = 1
        self._entries: List[Dict[str, Any]] = []

    def _same_door(self, entry: Dict[str, Any], door_xy: Tuple[float, float], door_normal_yaw: float) -> bool:
        ex, ey = float(entry["door_xy"][0]), float(entry["door_xy"][1])
        dist = math.hypot(float(door_xy[0]) - ex, float(door_xy[1]) - ey)
        if dist > self.dedup_radius_m:
            return False
        enorm = float(entry.get("door_normal_yaw", 0.0))
        return abs(_wrap_pi(float(door_normal_yaw) - enorm)) <= self.dedup_normal_rad

    @staticmethod
    def _lifecycle_event(
        entry: Dict[str, Any],
        stage: str,
        *,
        reason: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ev: Dict[str, Any] = {
            "event_type": "door_lifecycle",
            "stage": stage,
            "queue_id": int(entry["queue_id"]),
            "door_id": entry.get("door_id"),
            "door_xy": [round(float(entry["door_xy"][0]), 2), round(float(entry["door_xy"][1]), 2)],
            "door_normal_yaw": round(float(entry.get("door_normal_yaw", 0.0)), 3),
            "reachable_at_queue": bool(entry.get("reachable_at_queue", False)),
            "attempts": int(entry.get("attempts", 0)),
            "safety_aborts": int(entry.get("safety_aborts", 0)),
        }
        if reason:
            ev["fail_reason"] = str(reason)
        if extra:
            ev.update(extra)
        return ev

    def enqueue(
        self,
        door_xy: Tuple[float, float],
        target_xy: Tuple[float, float],
        approach_xy: Tuple[float, float],
        door_normal_yaw: float,
        *,
        door_id: Optional[int] = None,
        door_width_m: float = 0.90,
        dist_m: float = 3.0,
        reachable_at_queue: bool = True,
        reopened_now: bool = False,
        needs_vlm_verify: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Insert or merge a confirmed open doorway. Returns (entry_or_None, lifecycle_event_or_None)."""
        dxy = (float(door_xy[0]), float(door_xy[1]))
        txy = (float(target_xy[0]), float(target_xy[1]))
        axy = (float(approach_xy[0]), float(approach_xy[1]))
        obs_dist = max(0.1, float(dist_m))

        for entry in self._entries:
            if not self._same_door(entry, dxy, door_normal_yaw):
                continue
            st = str(entry["status"])
            if st in ("entered", "active"):
                return entry, None
            if st == "queued":
                # Merge: keep the closer/better observation without duplicating
                if obs_dist < float(entry.get("dist_m", 99.0)):
                    entry["door_xy"] = dxy
                    entry["target_xy"] = txy
                    entry["approach_xy"] = axy
                    entry["door_normal_yaw"] = float(door_normal_yaw)
                    entry["door_width_m"] = float(door_width_m)
                    entry["dist_m"] = obs_dist
                if door_id is not None and entry.get("door_id") is None:
                    entry["door_id"] = int(door_id)
                entry["reachable_at_queue"] = bool(entry.get("reachable_at_queue", False) or reachable_at_queue)
                return entry, None
            if st == "failed":
                # Allow re-queue ONLY if previously failed(reclassified_closed) and later reopened!
                if str(entry.get("fail_reason", "")) == "reclassified_closed" and reopened_now:
                    entry["status"] = "queued"
                    entry["fail_reason"] = ""
                    entry["attempts"] = 0
                    entry["cooldown_until_mono"] = 0.0
                    entry["door_xy"] = dxy
                    entry["target_xy"] = txy
                    entry["approach_xy"] = axy
                    entry["door_normal_yaw"] = float(door_normal_yaw)
                    entry["door_width_m"] = float(door_width_m)
                    entry["dist_m"] = obs_dist
                    entry["reachable_at_queue"] = bool(reachable_at_queue)
                    if door_id is not None:
                        entry["door_id"] = int(door_id)
                    ev = self._lifecycle_event(entry, "queued", extra={"requeued_after_closed": True})
                    return entry, ev
                return None, None

        entry = {
            "queue_id": self._next_qid,
            "door_id": int(door_id) if door_id is not None else None,
            "door_xy": dxy,
            "target_xy": txy,
            "approach_xy": axy,
            "door_normal_yaw": float(door_normal_yaw),
            "door_width_m": float(door_width_m),
            "dist_m": obs_dist,
            "reachable_at_queue": bool(reachable_at_queue),
            "attempts": 0,
            "safety_aborts": 0,
            "cooldown_until_mono": 0.0,
            "status": "queued",
            "fail_reason": "",
            "source": "deferred_queue",
            "needs_vlm_verify": bool(needs_vlm_verify),
            "verify_views": 0,
        }
        self._next_qid += 1
        self._entries.append(entry)
        ev = self._lifecycle_event(entry, "queued")
        return entry, ev

    def queued_entries(self, now_mono: Optional[float] = None) -> List[Dict[str, Any]]:
        out = [e for e in self._entries if e["status"] == "queued"]
        if now_mono is not None:
            out = [e for e in out if float(e.get("cooldown_until_mono", 0.0)) <= float(now_mono)]
        return out

    def pending_count(self) -> int:
        return sum(1 for e in self._entries if e["status"] == "queued")

    def pop_next(
        self,
        robot_xy: Tuple[float, float],
        now_mono: float,
        *,
        known_open_ids: Optional[Set[int]] = None,
        known_closed_xys: Sequence[Tuple[float, float]] = (),
        path_cost_fn: Optional[Any] = None,
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Re-validate queued doors and pop the lowest live-BFS-cost eligible door."""
        events: List[Dict[str, Any]] = []
        eligible: List[Tuple[float, Dict[str, Any]]] = []
        rx, ry = float(robot_xy[0]), float(robot_xy[1])

        for entry in list(self._entries):
            if entry["status"] != "queued":
                continue
            if float(entry.get("cooldown_until_mono", 0.0)) > float(now_mono):
                continue

            # Pop-time re-validation against semantic map open/closed state
            did = entry.get("door_id")
            dxy = entry["door_xy"]
            closed_by_id = (did is not None) and (known_open_ids is not None) and (int(did) not in known_open_ids)
            closed_by_xy = any(math.hypot(dxy[0] - float(cx), dxy[1] - float(cy)) <= 1.2 for cx, cy in known_closed_xys)
            if closed_by_id or closed_by_xy:
                entry["status"] = "failed"
                entry["fail_reason"] = "reclassified_closed"
                events.append(self._lifecycle_event(entry, "failed", reason="reclassified_closed"))
                continue

            cost: Optional[float] = None
            if path_cost_fn is not None:
                try:
                    cost = path_cost_fn((rx, ry), entry["approach_xy"])
                except Exception:
                    cost = None
            if cost is None or not math.isfinite(float(cost)):
                # Unreachable via BFS: sort strictly behind BFS-reachable doors
                sort_cost = 10000.0 + math.hypot(entry["approach_xy"][0] - rx, entry["approach_xy"][1] - ry)
            else:
                sort_cost = float(cost)
            eligible.append((sort_cost, entry))

        if not eligible:
            return None, events

        eligible.sort(key=lambda item: (item[0], int(item[1]["queue_id"])))
        chosen_cost, chosen = eligible[0]
        chosen["status"] = "active"
        chosen["active_since_mono"] = float(now_mono)
        events.append(self._lifecycle_event(chosen, "popped", extra={"bfs_cost_m": round(chosen_cost, 2)}))
        return chosen, events

    def mark_entered(self, queue_id: int) -> Optional[Dict[str, Any]]:
        for entry in self._entries:
            if int(entry["queue_id"]) == int(queue_id):
                entry["status"] = "entered"
                entry["fail_reason"] = ""
                return self._lifecycle_event(entry, "entered")
        return None

    def mark_failed(self, queue_id: int, reason: str) -> Optional[Dict[str, Any]]:
        for entry in self._entries:
            if int(entry["queue_id"]) == int(queue_id):
                entry["status"] = "failed"
                entry["fail_reason"] = str(reason)
                return self._lifecycle_event(entry, "failed", reason=reason)
        return None

    def record_attempt_failure(
        self,
        queue_id: int,
        reason: str,
        now_mono: float,
        *,
        retry_cooldown_sec: float = 20.0,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Increment retry counter; mark failed if retry limit hit or terminal reason.

        Returns (is_terminal_failure, lifecycle_event_or_None).
        """
        for entry in self._entries:
            if int(entry["queue_id"]) != int(queue_id):
                continue
            if reason in ("reclassified_closed", "lidar_blocked", "per_door_timeout"):
                entry["status"] = "failed"
                entry["fail_reason"] = str(reason)
                return True, self._lifecycle_event(entry, "failed", reason=reason)
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            if entry["attempts"] >= self.max_retries:
                entry["status"] = "failed"
                entry["fail_reason"] = f"max_retries({reason})"
                return True, self._lifecycle_event(entry, "failed", reason=entry["fail_reason"])
            entry["status"] = "queued"
            entry["cooldown_until_mono"] = float(now_mono) + float(retry_cooldown_sec)
            return False, self._lifecycle_event(entry, "retry_queued", reason=reason)
        return False, None

    def record_safety_abort(
        self,
        queue_id: int,
        trigger: str,
        now_mono: float,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Handle transient safety abort without burning retry attempts, up to max_safety_aborts."""
        for entry in self._entries:
            if int(entry["queue_id"]) != int(queue_id):
                continue
            entry["safety_aborts"] = int(entry.get("safety_aborts", 0)) + 1
            if entry["safety_aborts"] >= self.max_safety_aborts:
                entry["status"] = "failed"
                entry["fail_reason"] = "repeated_safety_abort"
                return True, self._lifecycle_event(entry, "failed", reason="repeated_safety_abort")
            entry["status"] = "queued"
            entry["cooldown_until_mono"] = float(now_mono) + self.safety_cooldown_sec
            return False, self._lifecycle_event(entry, "safety_cooldown", reason=trigger)
        return False, None


def _yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _tilt_deg_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    return math.degrees(max(abs(roll), abs(pitch)))


def _sector_val(sectors: Dict[str, Optional[float]], key: str, default: float = 9.9) -> float:
    v = sectors.get(key)
    if v is None:
        return default
    fv = float(v)
    return fv if (math.isfinite(fv) and fv > 0.0) else default


def smooth_lidar_sectors(history: Sequence[Dict[str, Optional[float]]]) -> Dict[str, Optional[float]]:
    """Compute per-sector rolling median over recent scans so thin chair/table legs don't cause chatter."""
    if not history:
        return {}
    keys = ("front", "front_left", "left", "rear", "right", "front_right")
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        vals = []
        for s in history:
            v = s.get(k)
            if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                vals.append(float(v))
        out[k] = float(np.median(vals)) if vals else None
    return out


def analyze_doorway_gap_from_scan(
    ranges: Sequence[float],
    angle_min: float,
    angle_inc: float,
    *,
    target_bearing_rad: float = 0.0,
    range_min: float = 0.12,
    range_max: float = 12.0,
    open_depth_m: float = 1.40,
    search_half_angle_rad: float = math.radians(58.0),
) -> Dict[str, Any]:
    """Inspect raw /scan for valid non-keepalive scan, narrow body clearance, and threshold-proof Cartesian doorway gap.

    Uses actual Cartesian chord width between left/right jamb endpoints (so width never collapses as Go2 crosses the
    threshold), bridges 1-ray speckle noise, and reports both gap_center_front_m and gap_max_depth_m (far LiDAR rays).
    """
    n = len(ranges)
    if n == 0 or abs(angle_inc) < 1e-6:
        return {
            "valid_scan": False,
            "narrow_front_m": 0.0,
            "front_bumper_dist_m": 0.0,
            "lidar_nose_clearance_m": 0.0,
            "front_bumper_blocked": True,
            "rear_bumper_dist_m": 0.0,
            "rear_clear": False,
            "gap_found": False,
            "gap_bearing_rad": 0.0,
            "gap_width_m": 0.0,
            "jamb_dist_m": 0.0,
            "gap_max_depth_m": 0.0,
            "gap_center_front_m": 0.0,
        }

    arr = np.asarray(ranges, dtype=np.float64)
    finite_mask = np.isfinite(arr) & (arr >= range_min) & (arr <= range_max)
    finite_count = int(np.count_nonzero(finite_mask))
    if finite_count < 8:
        # All-inf keepalive scan published during brief LiDAR DDS dropout -> NEVER treat as 9.9m open space!
        return {
            "valid_scan": False,
            "narrow_front_m": 0.0,
            "front_bumper_dist_m": 0.0,
            "lidar_nose_clearance_m": 0.0,
            "front_bumper_blocked": True,
            "rear_bumper_dist_m": 0.0,
            "rear_clear": False,
            "gap_found": False,
            "gap_bearing_rad": 0.0,
            "gap_width_m": 0.0,
            "jamb_dist_m": 0.0,
            "gap_max_depth_m": 0.0,
            "gap_center_front_m": 0.0,
        }

    angles = angle_min + np.arange(n, dtype=np.float64) * angle_inc
    # Wrap angles to [-pi, pi]
    angles = (angles + math.pi) % (2.0 * math.pi) - math.pi

    # Exact 2D rectangular Go2 footprint sweep check in base_link frame (protects front LiDAR chin & rear tail!)
    pts_x = arr[finite_mask] * np.cos(angles[finite_mask])
    pts_y = arr[finite_mask] * np.sin(angles[finite_mask])
    swept_half_w = GO2_HALF_WIDTH_M + GO2_SWAY_MARGIN_M  # 0.24m (0.48m total forward/rear corridor)
    fwd_box = pts_x[(pts_x >= 0.18) & (np.abs(pts_y) <= swept_half_w)]
    if fwd_box.size >= 2:
        fwd_sorted = np.sort(fwd_box)
        front_bumper_dist = float(fwd_sorted[1])  # 2nd-closest point resists 1-pixel noise, catches any real leg/wall!
    elif fwd_box.size == 1:
        front_bumper_dist = float(fwd_box[0])
    else:
        front_bumper_dist = 6.0
    lidar_nose_clearance = front_bumper_dist - GO2_NOSE_X_M
    front_bumper_blocked = front_bumper_dist < (GO2_NOSE_X_M + GO2_FRONT_BUFFER_M)

    # Wider rear box (+-0.28m) so angled walls behind Go2 are ALWAYS caught before reversing!
    rear_box = -pts_x[(pts_x <= -0.18) & (np.abs(pts_y) <= max(swept_half_w, 0.28))]
    if rear_box.size >= 2:
        rear_sorted = np.sort(rear_box)
        rear_bumper_dist = float(rear_sorted[1])
    elif rear_box.size == 1:
        rear_bumper_dist = float(rear_box[0])
    else:
        rear_bumper_dist = 6.0
    rear_clear = rear_bumper_dist >= (GO2_TAIL_X_M + GO2_REAR_BUFFER_M)

    # Narrow +-8 deg forward corridor matching Go2's body width (2nd-smallest ray resists 1-ray speckle)
    narrow_mask = finite_mask & (np.abs(angles) <= math.radians(8.0))
    if np.any(narrow_mask):
        n_vals = np.sort(arr[narrow_mask])
        narrow_front = float(n_vals[1] if len(n_vals) >= 4 else n_vals[0])
    else:
        narrow_front = 6.0

    # Collect rays within +-58 deg of the doorway/frontier target bearing, sorted by angular offset
    rel = (angles - target_bearing_rad + math.pi) % (2.0 * math.pi) - math.pi
    win_idx = np.nonzero(np.abs(rel) <= search_half_angle_rad)[0]
    if win_idx.size < 5:
        return {
            "valid_scan": True,
            "narrow_front_m": round(narrow_front, 3),
            "front_bumper_dist_m": round(front_bumper_dist, 3),
            "lidar_nose_clearance_m": round(lidar_nose_clearance, 3),
            "front_bumper_blocked": bool(front_bumper_blocked),
            "rear_bumper_dist_m": round(rear_bumper_dist, 3),
            "rear_clear": bool(rear_clear),
            "gap_found": False,
            "gap_bearing_rad": target_bearing_rad,
            "gap_width_m": 0.0,
            "jamb_dist_m": round(narrow_front, 3),
            "gap_max_depth_m": round(narrow_front, 3),
            "gap_center_front_m": round(narrow_front, 3),
        }

    order = np.argsort(rel[win_idx])
    win_idx = win_idx[order]
    win_angles = angles[win_idx]
    win_rel = rel[win_idx]
    win_r = arr[win_idx]
    # A ray is "deep/open" if it reaches >= open_depth_m OR is +inf inside a valid scan
    is_deep = ((~np.isfinite(win_r)) | (win_r >= open_depth_m) | (win_r > range_max)).copy()
    # Bridge isolated 1-ray grazing speckle inside an open doorway (only if speckle isn't dangerously close)
    m = len(is_deep)
    for k in range(1, m - 1):
        if (not is_deep[k]) and is_deep[k - 1] and is_deep[k + 1] and np.isfinite(win_r[k]) and win_r[k] >= 0.65:
            is_deep[k] = True

    # Find best contiguous deep gap using exact Cartesian jamb-to-jamb chord width
    best_gap: Optional[Tuple[float, float, float, float, float, float]] = None  # (score, center_ang, width_m, jamb_d, max_depth, center_front)
    i = 0
    while i < m:
        if not is_deep[i]:
            i += 1
            continue
        j = i
        while j < m and is_deep[j]:
            j += 1
        span_rad = float(win_rel[j - 1] - win_rel[i]) + abs(angle_inc)
        center_ang = float(0.5 * (win_angles[i] + win_angles[j - 1]))
        center_rel = float(0.5 * (win_rel[i] + win_rel[j - 1]))

        has_left = i > 0 and np.isfinite(win_r[i - 1]) and range_min <= win_r[i - 1] <= range_max
        has_right = j < m and np.isfinite(win_r[j]) and range_min <= win_r[j] <= range_max
        if has_left and has_right:
            rL, aL = float(win_r[i - 1]), float(win_angles[i - 1])
            rR, aR = float(win_r[j]), float(win_angles[j])
            chord_m = math.hypot(rL * math.cos(aL) - rR * math.cos(aR), rL * math.sin(aL) - rR * math.sin(aR))
            jamb_d = min(rL, rR)
            width_m = max(chord_m, 2.0 * jamb_d * math.sin(min(math.pi * 0.45, 0.5 * span_rad)))
        else:
            jamb_vals = []
            if has_left:
                jamb_vals.append(float(win_r[i - 1]))
            if has_right:
                jamb_vals.append(float(win_r[j]))
            # When straddling the doorway threshold, jambs sit outside +-58 deg -> use >= 0.70m effective ref
            jamb_d = min(jamb_vals) if jamb_vals else 1.5
            width_m = 2.0 * max(jamb_d, 0.70) * math.sin(min(math.pi * 0.45, 0.5 * span_rad))

        seg_r = win_r[i:j]
        eff_r = np.where(np.isfinite(seg_r) & (seg_r <= range_max), seg_r, range_max)
        max_depth = float(np.percentile(eff_r, 85)) if eff_r.size else 0.0

        # Clearance within +-7 deg of the gap center bearing (immune to slight robot heading offset!)
        c_rel = (angles - center_ang + math.pi) % (2.0 * math.pi) - math.pi
        c_mask = finite_mask & (np.abs(c_rel) <= math.radians(7.0))
        if np.any(c_mask):
            c_vals = np.sort(arr[c_mask])
            center_front = float(c_vals[1] if len(c_vals) >= 4 else c_vals[0])
        else:
            center_front = 6.0

        # Prefer wide, deep navigable openings aligned close to the doorway/frontier bearing
        depth_bonus = min(1.2, 0.25 * max(0.0, max_depth - 1.4))
        score = min(width_m, 2.2) + depth_bonus - 0.55 * abs(center_rel)
        if width_m >= GO2_MIN_DOOR_WIDTH_M and (best_gap is None or score > best_gap[0]):
            best_gap = (score, center_ang, width_m, jamb_d, max_depth, center_front)
        i = j

    if best_gap is None:
        return {
            "valid_scan": True,
            "narrow_front_m": round(narrow_front, 3),
            "front_bumper_dist_m": round(front_bumper_dist, 3),
            "lidar_nose_clearance_m": round(lidar_nose_clearance, 3),
            "front_bumper_blocked": bool(front_bumper_blocked),
            "rear_bumper_dist_m": round(rear_bumper_dist, 3),
            "rear_clear": bool(rear_clear),
            "gap_found": False,
            "gap_bearing_rad": target_bearing_rad,
            "gap_width_m": 0.0,
            "jamb_dist_m": round(narrow_front, 3),
            "gap_max_depth_m": round(narrow_front, 3),
            "gap_center_front_m": round(narrow_front, 3),
        }

    return {
        "valid_scan": True,
        "narrow_front_m": round(narrow_front, 3),
        "front_bumper_dist_m": round(front_bumper_dist, 3),
        "lidar_nose_clearance_m": round(lidar_nose_clearance, 3),
        "front_bumper_blocked": bool(front_bumper_blocked),
        "rear_bumper_dist_m": round(rear_bumper_dist, 3),
        "rear_clear": bool(rear_clear),
        "gap_found": True,
        "gap_bearing_rad": round(_wrap_pi(best_gap[1]), 4),
        "gap_width_m": round(best_gap[2], 3),
        "jamb_dist_m": round(best_gap[3], 3),
        "gap_max_depth_m": round(best_gap[4], 3),
        "gap_center_front_m": round(best_gap[5], 3),
    }


def find_longest_clear_lidar_bearing(
    ranges: Sequence[float],
    angle_min: float,
    angle_inc: float,
    *,
    robot_xy_yaw: Optional[Tuple[float, float, float]] = None,
    visit_counts: Optional[Dict[Tuple[int, int], int]] = None,
    grid_data: Optional[Sequence[int]] = None,
    width: int = 0,
    height: int = 0,
    resolution: float = 0.0,
    origin_xy: Optional[Tuple[float, float]] = None,
    visited_targets: Sequence[Tuple[float, float]] = (),
    range_min: float = 0.12,
    range_max: float = 12.0,
    min_cone_clearance_m: float = 1.20,
    min_deep_depth_m: float = 2.8,
    return_unexplored_frac: bool = False,
) -> Optional[Tuple[Any, ...]]:
    """Find the deepest body-safe (26 deg wide, >=1.20m min clearance) LiDAR sightline leading into unexplored space.

    Projects far LiDAR rays (2.0..10.0m) onto /go2/fused_map (or /map) and visited T1..Tk discs, strongly rewarding
    rays penetrating into unknown (-1) or uncovered space while suppressing rays pointing back down mapped corridors.
    Returns (bearing_rad, depth_m) or None.
    """
    n = len(ranges)
    if n < 16 or abs(angle_inc) < 1e-6:
        return None
    arr = np.asarray(ranges, dtype=np.float64)
    finite = np.isfinite(arr) & (arr >= range_min) & (arr <= range_max)
    if int(np.count_nonzero(finite)) < 8:
        return None
    angles = (angle_min + np.arange(n, dtype=np.float64) * angle_inc + math.pi) % (2.0 * math.pi) - math.pi
    eff = np.where(finite, arr, np.where(~np.isfinite(arr) | (arr > range_max), range_max, 0.0))

    grid_2d: Optional[np.ndarray] = None
    ox = oy = 0.0
    if (
        grid_data is not None
        and width >= 3
        and height >= 3
        and resolution > 0.0
        and origin_xy is not None
        and len(grid_data) >= width * height
    ):
        grid_2d = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
        ox, oy = float(origin_xy[0]), float(origin_xy[1])
    vt_arr = np.asarray(visited_targets, dtype=np.float64) if visited_targets else None

    best: Optional[Tuple[float, float, float, float]] = None  # (score, bearing_rad, depth_m, unexp_frac)
    cone_half = math.radians(13.0)  # 26 deg cone -> ~0.55m wide at 1.20m (> Go2's 0.48m swept body)
    for deg in range(-150, 151, 6):
        cand_b = math.radians(deg)
        rel = (angles - cand_b + math.pi) % (2.0 * math.pi) - math.pi
        mask = np.abs(rel) <= cone_half
        if int(np.count_nonzero(mask)) < 3:
            continue
        c_vals = np.sort(eff[mask])
        cone_min = float(c_vals[1] if len(c_vals) >= 4 else c_vals[0])
        if cone_min < min_cone_clearance_m:
            continue
        cone_depth = float(np.median(c_vals))
        if cone_depth < min_deep_depth_m:
            continue
        # Score by BOTH cone_min (centering away from corridor walls!) and median depth (deep sightline)
        score = 0.35 * min(cone_min, 6.0) + 0.65 * min(cone_depth, 10.0) - 0.50 * abs(cand_b)
        unexplored_hit_frac = 0.0
        if robot_xy_yaw is not None:
            rx, ry, ryaw = float(robot_xy_yaw[0]), float(robot_xy_yaw[1]), float(robot_xy_yaw[2])
            ray_yaw = ryaw + cand_b
            cos_r, sin_r = math.cos(ray_yaw), math.sin(ray_yaw)
            max_ray_d = min(cone_depth, 10.0)
            if grid_2d is not None or (vt_arr is not None and vt_arr.size):
                unexp_hits = 0
                unknown_cell_hits = 0
                vis_hits = 0
                n_samples = 0
                d_cur = 2.0
                while d_cur <= max_ray_d + 1e-6:
                    qx = rx + d_cur * cos_r
                    qy = ry + d_cur * sin_r
                    n_samples += 1
                    cell_unknown = False
                    cell_occ = False
                    if grid_2d is not None:
                        gc = int(math.floor((qx - ox) / resolution))
                        gr = int(math.floor((qy - oy) / resolution))
                        if not (0 <= gc < width and 0 <= gr < height):
                            cell_unknown = True
                        else:
                            val = int(grid_2d[gr, gc])
                            if val == -1:
                                cell_unknown = True
                            elif val >= 50:
                                cell_occ = True
                    outside_t = False
                    inside_t = False
                    if vt_arr is not None and vt_arr.size:
                        min_td = float(np.min(np.hypot(qx - vt_arr[:, 0], qy - vt_arr[:, 1])))
                        outside_t = min_td >= 3.0
                        inside_t = min_td < 2.4
                    high_visit = bool(
                        visit_counts
                        and visit_counts.get((int(math.floor(qx)), int(math.floor(qy))), 0) >= VISITED_BIN_CORRIDOR_SUPPRESS_COUNT
                    )
                    if cell_unknown:
                        unexp_hits += 1
                        unknown_cell_hits += 1
                    elif outside_t and not high_visit and not cell_occ:
                        unexp_hits += 1
                    if inside_t or high_visit:
                        vis_hits += 1
                    d_cur += 1.0
                if n_samples > 0:
                    unexplored_hit_frac = float(unexp_hits) / float(n_samples)
                    visited_corridor_frac = float(vis_hits) / float(n_samples)
                    score += 4.0 * unexplored_hit_frac
                    if unknown_cell_hits > 0:
                        score += 1.5
                    if unexplored_hit_frac == 0.0 and visited_corridor_frac >= 0.60:
                        score -= 8.0
            if visit_counts:
                probe_d = min(3.5, 0.65 * cone_depth)
                v_pen = 0.0
                for d_step in (1.5, probe_d):
                    qx = rx + d_step * cos_r
                    qy = ry + d_step * sin_r
                    v_pen += 1.2 * float(min(visit_counts.get((int(math.floor(qx)), int(math.floor(qy))), 0), 8))
                score -= v_pen
        if best is None or score > best[0]:
            best = (score, cand_b, cone_depth, unexplored_hit_frac)
    if best is None:
        return None
    if return_unexplored_frac:
        return round(best[1], 4), round(best[2], 2), round(best[3], 3)
    return round(best[1], 4), round(best[2], 2)


def _compute_grid_bfs_path(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    *,
    obstacle_clearance_m: float = 0.20,
) -> Optional[Tuple[List[Tuple[int, int]], float]]:
    """Compute an 8-connected wall-avoiding grid BFS path on the unified planning grid."""
    pg = _build_planning_grid(
        grid_data, width, height, resolution, origin_xy, obstacle_clearance_m=obstacle_clearance_m
    )
    if pg is None:
        return None
    safe_trav, hc, wc, eff_res, step, ox, oy = pg
    sc_raw = int(math.floor((start_xy[0] - ox) / resolution))
    sr_raw = int(math.floor((start_xy[1] - oy) / resolution))
    gc_raw = int(math.floor((goal_xy[0] - ox) / resolution))
    gr_raw = int(math.floor((goal_xy[1] - oy) / resolution))
    if not (0 <= sc_raw < width and 0 <= sr_raw < height and 0 <= gc_raw < width and 0 <= gr_raw < height):
        return None
    sc = min(wc - 1, sc_raw // step) if step > 1 else sc_raw
    sr = min(hc - 1, sr_raw // step) if step > 1 else sr_raw
    gc = min(wc - 1, gc_raw // step) if step > 1 else gc_raw
    gr = min(hc - 1, gr_raw // step) if step > 1 else gr_raw

    # Allow stepping out of start & into goal even if close to a doorframe
    safe_trav[max(0, sr - 1) : min(hc, sr + 2), max(0, sc - 1) : min(wc, sc + 2)] = True
    safe_trav[max(0, gr - 1) : min(hc, gr + 2), max(0, gc - 1) : min(wc, gc + 2)] = True

    parent: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sr, sc): None}
    q: Deque[Tuple[int, int]] = deque([(sr, sc)])
    found = False
    max_exp = 20000
    exp = 0
    while q and exp < max_exp:
        r, c = q.popleft()
        exp += 1
        if abs(r - gr) <= 1 and abs(c - gc) <= 1:
            gr, gc = r, c
            found = True
            break
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < hc and 0 <= nc < wc and (nr, nc) not in parent and safe_trav[nr, nc]:
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    if not found:
        return None

    path: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = (gr, gc)
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    return path, float(eff_res)


def compute_grid_bfs_path_length(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    *,
    obstacle_clearance_m: float = 0.25,
) -> Optional[float]:
    """Return exact metric BFS path length (m) along free /map cells, or None if unreachable."""
    res = _compute_grid_bfs_path(
        grid_data,
        width,
        height,
        resolution,
        origin_xy,
        start_xy,
        goal_xy,
        obstacle_clearance_m=obstacle_clearance_m,
    )
    if res is None:
        return None
    path, eff_res = res
    if len(path) < 2:
        return round(math.hypot(float(goal_xy[0]) - float(start_xy[0]), float(goal_xy[1]) - float(start_xy[1])), 3)
    total = 0.0
    for (r0, c0), (r1, c1) in zip(path[:-1], path[1:]):
        total += math.hypot(r1 - r0, c1 - c0) * eff_res
    return round(total, 3)


def compute_grid_bfs_next_waypoint(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    *,
    lookahead_m: float = 1.6,
    obstacle_clearance_m: float = 0.25,
) -> Optional[Tuple[float, float]]:
    """Find a wall-avoiding intermediate waypoint along free /map cells using fast 2D grid BFS.

    Prevents LOOP_RETURN_WALK and around-corner frontier navigation from steering straight into walls!
    """
    res = _compute_grid_bfs_path(
        grid_data,
        width,
        height,
        resolution,
        origin_xy,
        start_xy,
        goal_xy,
        obstacle_clearance_m=obstacle_clearance_m,
    )
    if res is None:
        return None
    path, eff_res = res
    if len(path) < 2:
        return goal_xy

    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    # Pick the waypoint ~lookahead_m along the wall-free BFS path
    for r, c in path[1:]:
        wx = ox + (c + 0.5) * eff_res
        wy = oy + (r + 0.5) * eff_res
        if math.hypot(wx - start_xy[0], wy - start_xy[1]) >= lookahead_m:
            return round(wx, 2), round(wy, 2)
    r, c = path[-1]
    return round(ox + (c + 0.5) * eff_res, 2), round(oy + (r + 0.5) * eff_res, 2)


def _group_frontier_clusters(frontier_mask: np.ndarray, resolution: float) -> List[List[Tuple[int, int]]]:
    """Group 8-connected frontier cells into connected components."""
    h, w = frontier_mask.shape
    ys, xs = np.nonzero(frontier_mask)
    if len(xs) == 0:
        return []
    frontier_set = set(zip(ys.tolist(), xs.tolist()))
    visited: Set[Tuple[int, int]] = set()
    clusters: List[List[Tuple[int, int]]] = []
    for seed in sorted(frontier_set):
        if seed in visited:
            continue
        comp: List[Tuple[int, int]] = []
        stack = [seed]
        visited.add(seed)
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nb = (cy + dy, cx + dx)
                    if nb in frontier_set and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        comp.sort()
        clusters.append(comp)
    return clusters


def find_best_frontier_bearing(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    robot_xy_yaw: Tuple[float, float, float],
    *,
    min_dist_m: float = 1.6,
    max_dist_m: float = 40.0,
    obstacle_clearance_m: float = GO2_INFLATE_RADIUS_M,
    visited_bins: Optional[Any] = None,
    visited_targets: Sequence[Tuple[float, float]] = (),
    visited_target_radius_m: float = 3.2,
    skipped_frontiers: Sequence[Tuple[float, float]] = (),
    blacklist: Optional[FrontierBlacklist] = None,
    now_mono: Optional[float] = None,
    bin_size_m: float = 1.0,
    min_cluster_len_m: float = FRONTIER_MIN_CLUSTER_LEN_M,
    visit_cost_k: float = VISIT_COST_K,
    current_goal_xy: Optional[Tuple[float, float]] = None,
    hysteresis_ratio: float = FRONTIER_HYSTERESIS_RATIO,
    return_waypoint: bool = False,
    waypoint_lookahead_m: float = 1.6,
    preferred_lidar_bearing_rad: Optional[float] = None,
    return_candidates_k: int = 0,
) -> Any:
    """Find the best REACHABLE frontier cluster in /go2/fused_map (or /map).

    Hard filters:
      1. Unreachable on unified inflated Dijkstra grid (behind walls / closed doors / virtual walls).
      2. Connected frontier cluster length < min_cluster_len_m (0.50m).
      3. Strictly excluded by skipped_frontiers or FrontierBlacklist (no fallback when all skipped).
    Scoring:
      utility = gain * (1 + 0.20 * min(dist_from_nearest_T, 8.0)) / (1.0 + 0.18 * path_cost + 0.90 * revisit_cost)
      with uncovered T1..Tk tie-break, 40m reach, and 30% hysteresis to prevent goal ping-pong.
    When return_waypoint=True, returns (fx, fy, bearing, (wx, wy)) extracted directly from the Dijkstra parent tree.
    """
    if width < 3 or height < 3 or resolution <= 0.0 or len(grid_data) < width * height:
        return None

    grid = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
    free = grid == 0
    unknown = grid == -1
    occ = grid >= 50

    if not np.any(free) or not np.any(unknown):
        return None

    adj_unknown = np.zeros_like(free)
    adj_unknown[1:, :] |= unknown[:-1, :]
    adj_unknown[:-1, :] |= unknown[1:, :]
    adj_unknown[:, 1:] |= unknown[:, :-1]
    adj_unknown[:, :-1] |= unknown[:, 1:]
    frontier = free & adj_unknown
    if not np.any(frontier):
        return None

    # Extract frontier boundary cells with 0.18m wall clearance (preserving 0.8-1.0m corridor ends on 0.05m maps)
    # while unified Dijkstra routing enforces <=0.20m physical wall clearance.
    f_clear = min(float(obstacle_clearance_m), 0.18)
    pad = max(1, int(round(f_clear / resolution)))
    if np.any(occ):
        padded = np.pad(occ.astype(np.int32), ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
        cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0).cumsum(axis=0).cumsum(axis=1)
        win = 2 * pad + 1
        occ_near = (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) > 0
        frontier = frontier & (~occ_near)

    clusters = _group_frontier_clusters(frontier, resolution)
    if not clusters:
        return None

    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    rx, ry, ryaw = float(robot_xy_yaw[0]), float(robot_xy_yaw[1]), float(robot_xy_yaw[2])
    t_now = float(now_mono) if now_mono is not None else time.monotonic()

    # Single-pass cost-weighted Dijkstra on the unified inflated grid (with parent pointers for exact waypoints!)
    dijk = compute_dijkstra_cost_fields(
        grid_data,
        width,
        height,
        resolution,
        origin_xy,
        (rx, ry),
        visited_bins=visited_bins,
        bin_size_m=bin_size_m,
        visit_cost_k=visit_cost_k,
        obstacle_clearance_m=obstacle_clearance_m,
        return_parents=True,
    )
    if dijk is None:
        return None
    total_cost_g, bfs_dist_g, revisit_cost_g, eff_res, d_ox, d_oy, parent_r, parent_c, start_rc = dijk
    dh, dw = total_cost_g.shape

    u_rad = max(2, int(round(1.4 / resolution)))
    vt_arr = np.asarray(visited_targets, dtype=np.float64) if visited_targets else None
    sf_arr = np.asarray(skipped_frontiers, dtype=np.float64) if skipped_frontiers else None

    cands: List[Dict[str, Any]] = []
    for comp in clusters:
        # Cluster physical length check (>= 0.50m)
        c_ys = np.array([p[0] for p in comp], dtype=np.float64)
        c_xs = np.array([p[1] for p in comp], dtype=np.float64)
        span_m = max(len(comp) * resolution, math.hypot((np.max(c_xs) - np.min(c_xs) + 1.0) * resolution, (np.max(c_ys) - np.min(c_ys) + 1.0) * resolution))
        if span_m < float(min_cluster_len_m):
            continue

        # Sample representative waypoints along large clusters (every ~1.0m) so a 10m corridor frontier
        # does not collapse to a single midpoint near an already-visited target!
        comp_pts_xy = [(ox + (px_c + 0.5) * resolution, oy + (py_c + 0.5) * resolution, py_c, px_c) for py_c, px_c in comp]
        # Prefer sampling straight-ahead points first, spaced ~1.0m apart
        comp_pts_xy.sort(key=lambda pt: abs(_wrap_pi(math.atan2(pt[1] - ry, pt[0] - rx) - ryaw)))
        reps: List[Tuple[float, float, int, int]] = []
        for fx_p, fy_p, py_c, px_c in comp_pts_xy:
            if all(math.hypot(fx_p - rx0, fy_p - ry0) >= 1.0 for rx0, ry0, _, _ in reps):
                reps.append((fx_p, fy_p, py_c, px_c))

        for fx, fy, ry_c, rx_c in reps:
            euclid_d = math.hypot(fx - rx, fy - ry)
            if euclid_d < 0.75 or euclid_d > max_dist_m:
                continue

            # Strict blacklist / skipped check (NEVER fall back to skipped targets)
            if sf_arr is not None and sf_arr.size:
                if float(np.min(np.hypot(fx - sf_arr[:, 0], fy - sf_arr[:, 1]))) < 2.4:
                    continue
            if blacklist is not None and blacklist.is_blocked((fx, fy), t_now):
                continue

            # Look up exact unified-grid Dijkstra reachability & path/revisit cost (check 3x3 around rep)
            dc = int(math.floor((fx - d_ox) / eff_res))
            dr = int(math.floor((fy - d_oy) / eff_res))
            best_tot = math.inf
            best_bfs = math.inf
            best_rev = 0.0
            best_rc: Optional[Tuple[int, int]] = None
            for rr in range(max(0, dr - 1), min(dh, dr + 2)):
                for cc in range(max(0, dc - 1), min(dw, dc + 2)):
                    tc = float(total_cost_g[rr, cc])
                    if math.isfinite(tc) and tc < best_tot:
                        best_tot = tc
                        best_bfs = float(bfs_dist_g[rr, cc])
                        best_rev = float(revisit_cost_g[rr, cc])
                        best_rc = (rr, cc)
            if not math.isfinite(best_tot) or best_rc is None:
                continue

            # Unknown area gain around sample point + outward-reach bonus away from visited T1..Tk discs
            y0, y1 = max(0, ry_c - u_rad), min(height, ry_c + u_rad + 1)
            x0, x1 = max(0, rx_c - u_rad), min(width, rx_c + u_rad + 1)
            unk_frac = float(np.mean(unknown[y0:y1, x0:x1])) if (y1 > y0 and x1 > x0) else 0.0
            bearing = _wrap_pi(math.atan2(fy - ry, fx - rx) - ryaw)
            gain = min(span_m, 4.0) * (0.5 + 2.0 * unk_frac) * (1.0 + 0.55 * max(0.0, math.cos(bearing)))

            is_uncovered = True
            outward_bonus = 1.0
            if vt_arr is not None and vt_arr.size:
                min_vt = float(np.min(np.hypot(fx - vt_arr[:, 0], fy - vt_arr[:, 1])))
                is_uncovered = min_vt >= visited_target_radius_m
                outward_bonus = 1.0 + 0.20 * min(min_vt, 8.0)
            lidar_align_bonus = (
                1.40
                if (preferred_lidar_bearing_rad is not None and abs(_wrap_pi(bearing - float(preferred_lidar_bearing_rad))) <= math.radians(25.0))
                else 1.0
            )
            # Site-agnostic local-sweep bonus: finish nearby alcoves/pockets (<= 5 m BFS) before crossing the building
            local_sweep_bonus = 1.25 if (best_bfs <= 5.0 and unk_frac >= 0.12) else 1.0
            utility = (gain * outward_bonus * lidar_align_bonus * local_sweep_bonus) / (0.8 + 0.85 * best_bfs + 1.0 * best_rev)

            cands.append(
                {
                    "xy": (fx, fy),
                    "rc": best_rc,
                    "bearing": bearing,
                    "utility": utility,
                    "info_gain": unk_frac,
                    "is_uncovered": is_uncovered,
                    "bfs_dist": best_bfs,
                    "revisit_cost": best_rev,
                }
            )

    if not cands:
        return [] if int(return_candidates_k) > 0 else None

    # Uncovered tie-break tier (prefer uncovered regions first when available)
    uncovered_cands = [c for c in cands if c["is_uncovered"]]
    pool = uncovered_cands if uncovered_cands else cands

    if int(return_candidates_k) > 0:
        ranked = sorted(pool, key=lambda c: c["utility"], reverse=True)
        out_cands: List[Dict[str, Any]] = []
        max_u = max(1e-6, float(ranked[0]["utility"]))
        for c in ranked:
            cx, cy = float(c["xy"][0]), float(c["xy"][1])
            if any(math.hypot(cx - p["xy"][0], cy - p["xy"][1]) < 1.25 for p in out_cands):
                continue
            out_cands.append(
                {
                    "id": len(out_cands) + 1,
                    "xy": (cx, cy),
                    "bearing": float(c["bearing"]),
                    "bfs_dist": float(c["bfs_dist"]),
                    "utility": float(c["utility"]),
                    "geometric_score": round(float(c["utility"]) / max_u, 4),
                    "info_gain": round(float(c["info_gain"]), 4),
                    "is_uncovered": bool(c["is_uncovered"]),
                }
            )
            if len(out_cands) >= int(return_candidates_k):
                break
        return out_cands

    best = max(pool, key=lambda c: c["utility"])

    # 30% hysteresis: keep current_goal_xy if still reachable & within hysteresis ratio
    if current_goal_xy is not None:
        cur_match = min(pool, key=lambda c: math.hypot(c["xy"][0] - current_goal_xy[0], c["xy"][1] - current_goal_xy[1]))
        if math.hypot(cur_match["xy"][0] - current_goal_xy[0], cur_match["xy"][1] - current_goal_xy[1]) <= 1.8:
            if best["utility"] < float(hysteresis_ratio) * cur_match["utility"]:
                best = cur_match

    if return_waypoint:
        wp = extract_dijkstra_lookahead_waypoint(
            parent_r,
            parent_c,
            start_rc,
            best["rc"],
            eff_res,
            d_ox,
            d_oy,
            (rx, ry),
            lookahead_m=waypoint_lookahead_m,
        )
        if wp is None:
            wp = (round(float(best["xy"][0]), 2), round(float(best["xy"][1]), 2))
        wp_bearing = _wrap_pi(math.atan2(wp[1] - ry, wp[0] - rx) - ryaw)
        return float(best["xy"][0]), float(best["xy"][1]), float(wp_bearing), (float(wp[0]), float(wp[1]))

    return float(best["xy"][0]), float(best["xy"][1]), float(best["bearing"])


def find_candidate_frontiers(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    robot_xy_yaw: Tuple[float, float, float],
    *,
    max_candidates: int = 5,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Return top-K spatially distinct reachable frontier candidates for belief-driven scoring."""
    res = find_best_frontier_bearing(
        grid_data,
        width,
        height,
        resolution,
        origin_xy,
        robot_xy_yaw,
        return_candidates_k=max(1, int(max_candidates)),
        **kwargs,
    )
    return list(res) if isinstance(res, list) else []


def find_unvisited_lidar_doorways(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    robot_xy_yaw: Tuple[float, float, float],
    *,
    visited_bins: Optional[Set[Tuple[int, int]]] = None,
    entered_door_xys: Sequence[Tuple[float, float]] = (),
    min_dist_m: float = 1.1,
    max_dist_m: float = 8.5,
    entered_radius_m: float = 1.6,
) -> Optional[Dict[str, Any]]:
    """Detect genuine perimeter wall-segment open doorways in /go2/fused_map (or /map) leading into unexplored rooms.

    Distinguishes real wall openings from table/chair legs by requiring:
      1. Both jambs belong to substantial walls/corners (high occupied support around each jamb, never 1-3px table legs),
      2. Unobstructed deep ray fan (>= 1.8m) extending past the doorway into a gray unexplored exterior,
      3. Asymmetric interior->exterior signature (explored free interior on one side, unknown exterior on the other).
    """
    if width < 16 or height < 16 or resolution <= 0.0 or len(grid_data) < width * height:
        return None

    grid = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
    occ = grid >= 50
    free = grid == 0
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    rx, ry, ryaw = float(robot_xy_yaw[0]), float(robot_xy_yaw[1]), float(robot_xy_yaw[2])

    rc = int(math.floor((rx - ox) / resolution))
    rr = int(math.floor((ry - oy) / resolution))
    r_max_cells = int(math.ceil(max_dist_m / resolution))

    step = max(1, int(round(0.10 / resolution)))
    min_jamb_c = max(2, int(round(0.30 / resolution)))
    max_jamb_c = max(min_jamb_c + 2, int(round(0.95 / resolution)))
    jamb_box = max(2, int(round(0.30 / resolution)))
    min_jamb_occ = max(4, int(round(0.50 / resolution)))
    throat_r = max(1, int(round(0.10 / resolution)))
    ray_depth_c = max(12, int(round(1.90 / resolution)))
    in_off_c = max(6, int(round(1.00 / resolution)))
    out_off_c = max(12, int(round(1.90 / resolution)))
    in_box = max(4, int(round(0.45 / resolution)))
    out_box = max(6, int(round(0.75 / resolution)))
    margin = max(max_jamb_c + jamb_box + 1, 6)

    r0, r1 = max(margin, rr - r_max_cells), min(height - margin - 1, rr + r_max_cells)
    c0, c1 = max(margin, rc - r_max_cells), min(width - margin - 1, rc + r_max_cells)
    if r0 >= r1 or c0 >= c1:
        return None

    v_bins = visited_bins or set()
    best: Optional[Tuple[float, Dict[str, Any]]] = None

    for r in range(r0, r1 + 1, step):
        wy = oy + (r + 0.5) * resolution
        for c in range(c0, c1 + 1, step):
            if not free[r, c]:
                continue
            wx = ox + (c + 0.5) * resolution
            d = math.hypot(wx - rx, wy - ry)
            if d < min_dist_m or d > max_dist_m:
                continue
            if any(math.hypot(wx - ex, wy - ey) <= entered_radius_m for ex, ey in entered_door_xys):
                continue
            if int(np.count_nonzero(occ[r - throat_r : r + throat_r + 1, c - throat_r : c + throat_r + 1])) > 1:
                continue

            for tr, tc, nr, nc in ((0, 1, 1, 0), (1, 0, 0, 1)):
                jp = None
                jn = None
                for k in range(min_jamb_c, max_jamb_c + 1):
                    if occ[r + tr * k, c + tc * k]:
                        jp = k
                        break
                if jp is None:
                    continue
                for k in range(min_jamb_c, max_jamb_c + 1):
                    if occ[r - tr * k, c - tc * k]:
                        jn = k
                        break
                if jn is None:
                    continue
                door_w = (jp + jn) * resolution
                if not (0.65 <= door_w <= 1.65):
                    continue

                rp, cp = r + tr * jp, c + tc * jp
                rn, cn = r - tr * jn, c - tc * jn
                if int(np.count_nonzero(occ[rp - jamb_box : rp + jamb_box + 1, cp - jamb_box : cp + jamb_box + 1])) < min_jamb_occ:
                    continue
                if int(np.count_nonzero(occ[rn - jamb_box : rn + jamb_box + 1, cn - jamb_box : cn + jamb_box + 1])) < min_jamb_occ:
                    continue

                # Prefer outward normal away from robot, testing both directions for perimeter interior->exterior asymmetry
                dot = (wx - rx) * nc + (wy - ry) * nr
                order_sgn = (1, -1) if dot >= 0.0 else (-1, 1)
                for sgn in order_sgn:
                    # Deep ray fan check tolerating 1-pixel speckle, rejecting real walls (>=3 occ in 3x3)
                    blocked = False
                    free_along = 0
                    for dn in range(1, ray_depth_c + 1):
                        rr_i = r + sgn * nr * dn
                        cc_i = c + sgn * nc * dn
                        if not (2 <= rr_i < height - 2 and 2 <= cc_i < width - 2):
                            blocked = True
                            break
                        if int(np.count_nonzero(occ[rr_i - 1 : rr_i + 2, cc_i - 1 : cc_i + 2])) >= 3:
                            blocked = True
                            break
                        if np.any(free[rr_i - 2 : rr_i + 3, cc_i - 2 : cc_i + 3]):
                            free_along += 1
                    if blocked or free_along < int(round(0.60 * ray_depth_c)):
                        continue

                    r_in, c_in = r - sgn * nr * in_off_c, c - sgn * nc * in_off_c
                    r_out, c_out = r + sgn * nr * out_off_c, c + sgn * nc * out_off_c
                    if not (
                        in_box <= r_in < height - in_box
                        and in_box <= c_in < width - in_box
                        and out_box <= r_out < height - out_box
                        and out_box <= c_out < width - out_box
                    ):
                        continue

                    px_in = ox + (c_out + 0.5) * resolution
                    py_in = oy + (r_out + 0.5) * resolution
                    if (int(math.floor(px_in)), int(math.floor(py_in))) in v_bins:
                        continue

                    p_in = grid[r_in - in_box : r_in + in_box + 1, c_in - in_box : c_in + in_box + 1]
                    p_out = grid[r_out - out_box : r_out + out_box + 1, c_out - out_box : c_out + out_box + 1]
                    in_free = float(np.mean(p_in == 0))
                    in_unk = float(np.mean(p_in == -1))
                    out_unk = float(np.mean(p_out == -1))
                    out_free = float(np.mean(p_out == 0))
                    if not (in_free >= 0.52 and in_unk <= 0.25 and out_unk >= 0.35 and out_free >= 0.12):
                        continue

                    tx = wx + sgn * nc * 1.55
                    ty = wy + sgn * nr * 1.55
                    bearing = _wrap_pi(math.atan2(ty - ry, tx - rx) - ryaw)
                    score = d + 0.35 * abs(bearing)
                    if best is None or score < best[0]:
                        best = (
                            score,
                            {
                                "door_id": None,
                                "door_xy": (round(wx, 2), round(wy, 2)),
                                "target_xy": (round(tx, 2), round(ty, 2)),
                                "dist_m": round(d, 2),
                                "bearing_rad": round(bearing, 4),
                                "width_m": round(door_w, 2),
                                "source": "lidar_doorway",
                            },
                        )
                    break

    return best[1] if best is not None else None


def pick_unvisited_open_door(
    vlm_scene: Optional[Dict[str, Any]],
    robot_xy_yaw: Tuple[float, float, float],
    entered_door_xys: Sequence[Tuple[float, float]],
    *,
    max_dist_m: float = 7.5,
    entered_radius_m: float = 1.6,
) -> Optional[Dict[str, Any]]:
    """Select the closest unvisited VLM-confirmed OPEN door and compute a through-doorway entry waypoint."""
    if not isinstance(vlm_scene, dict):
        return None
    rx, ry, ryaw = float(robot_xy_yaw[0]), float(robot_xy_yaw[1]), float(robot_xy_yaw[2])
    cands: List[Tuple[float, Dict[str, Any]]] = []

    def _add_candidate(pos_xy: Sequence[float], app_xy: Optional[Sequence[float]], door_id: Optional[int]) -> None:
        px, py = float(pos_xy[0]), float(pos_xy[1])
        if any(math.hypot(px - ex, py - ey) <= entered_radius_m for ex, ey in entered_door_xys):
            return
        d = math.hypot(px - rx, py - ry)
        if d < 0.45 or d > max_dist_m:
            return
        if app_xy and len(app_xy) >= 2:
            vx, vy = px - float(app_xy[0]), py - float(app_xy[1])
        else:
            vx, vy = px - rx, py - ry
        vn = math.hypot(vx, vy)
        ux, uy = (vx / vn, vy / vn) if vn > 1e-3 else (math.cos(ryaw), math.sin(ryaw))
        tx, ty = px + 1.55 * ux, py + 1.55 * uy
        bearing = _wrap_pi(math.atan2(ty - ry, tx - rx) - ryaw)
        cands.append((
            d + 0.9 * abs(bearing),
            {
                "door_id": door_id,
                "door_xy": (px, py),
                "target_xy": (tx, ty),
                "dist_m": d,
                "bearing_rad": bearing,
            },
        ))

    for d in vlm_scene.get("known_open_doors") or []:
        if str(d.get("state", "open")).lower() == "open" and d.get("position_xy"):
            _add_candidate(d["position_xy"], d.get("approach_xy"), d.get("id"))

    for obj in vlm_scene.get("projected_objects") or []:
        if str(obj.get("label", "")).lower() == "door" and str(obj.get("state", "")).lower() == "open" and obj.get("map_xy"):
            _add_candidate(obj["map_xy"], [rx, ry], None)

    if not cands:
        return None
    cands.sort(key=lambda item: item[0])
    return cands[0][1]


def extract_vlm_guidance(
    vlm_scene: Optional[Dict[str, Any]],
    now_unix: float,
    max_age_sec: float = 14.0,
) -> Dict[str, Any]:
    """Extract safety cues, open/closed doors, close furniture blockers, and clear-floor steering from /go2/vlm/scene.

    Note: `floor_area_frac` is a normalized image-area fraction in [0.0, 1.0] (derived from GrabCut `polygon_area_fraction`).
    """
    out: Dict[str, Any] = {
        "fresh": False,
        "hazard_stop": False,
        "person_blocking": False,
        "person_bearing_rad": None,
        "furniture_blocking": False,
        "furniture_bearing_rad": None,
        "closed_door_ahead": False,
        "glass_door_ahead": False,
        "front_door_state": "unknown",
        "front_door_material": "unknown",
        "front_door_conf": 0.0,
        "floor_bearing_rad": None,
        "floor_area_frac": 0.0,
        "open_door_bearing_rad": None,
        "reason": "",
    }
    if not isinstance(vlm_scene, dict) or not vlm_scene:
        return out

    ts = vlm_scene.get("timestamp")
    if ts is not None and (now_unix - float(ts)) > max_age_sec:
        return out
    out["fresh"] = True

    action = str(vlm_scene.get("cognitive_action") or "CONTINUE_AUTONOMOUS").upper()
    if action in ("SAFE_HOLD", "ESCALATE_TO_HUMAN"):
        out["hazard_stop"] = True
        out["reason"] = f"cognitive_action={action}"

    for hz in vlm_scene.get("hazards") or []:
        dist = float(hz.get("approx_dist_m") or 1.5)
        if dist <= 1.8:
            out["hazard_stop"] = True
            out["reason"] = f"hazard={hz.get('type', 'unknown')}@{dist:.1f}m"
            break

    fp = vlm_scene.get("floor_path")
    if isinstance(fp, dict):
        area = float(fp.get("polygon_area_fraction") or 0.0)
        uv = fp.get("polygon_center_uv")
        bbox_n = fp.get("bbox_normalized")
        cx: Optional[float] = None
        if isinstance(uv, (list, tuple)) and len(uv) >= 2 and (area >= 0.08 or fp.get("polygon_area_fraction") is None):
            cx = float(uv[0])
            out["floor_area_frac"] = area if area > 0 else 0.15
        elif isinstance(bbox_n, (list, tuple)) and len(bbox_n) >= 4:
            cx = 0.5 * (float(bbox_n[0]) + float(bbox_n[2]))
            out["floor_area_frac"] = max(area, 0.12)
        if cx is not None and 0.0 <= cx <= 1.0:
            out["floor_bearing_rad"] = (0.5 - cx) * GO2_CAMERA_HFOV_RAD

    for obj in vlm_scene.get("projected_objects") or []:
        lbl = str(obj.get("label", "")).strip().lower()
        st = str(obj.get("state", "")).strip().lower()
        dist = float(obj.get("dist_m") or obj.get("approx_dist_m") or 9.9)
        x_norm = float(obj.get("x_norm", 0.5))
        bbox = obj.get("bbox_1000")
        bearing = (0.5 - x_norm) * GO2_CAMERA_HFOV_RAD
        if lbl == "person":
            if dist <= 1.30 and abs(x_norm - 0.5) <= 0.22:
                out["person_blocking"] = True
                out["person_bearing_rad"] = bearing
                out["reason"] = f"person_ahead@{dist:.1f}m"
        elif lbl == "door":
            if st == "closed" and abs(x_norm - 0.5) <= 0.22 and dist <= 1.50:
                out["closed_door_ahead"] = True
            elif st == "open" and 0.8 <= dist <= 6.0 and out["open_door_bearing_rad"] is None:
                out["open_door_bearing_rad"] = bearing
            if abs(x_norm - 0.5) <= 0.25 and dist <= 2.50:
                st_f = st if st in ("open", "closed") else "unknown"
                mat_f = str(obj.get("material", "solid")).strip().lower() or "solid"
                conf_f = float(obj.get("confidence") or (0.92 if dist <= 1.5 else 0.85))
                if out["front_door_state"] == "unknown" or (st_f == "closed" and out["front_door_state"] != "closed"):
                    out["front_door_state"] = st_f
                    out["front_door_material"] = mat_f
                    out["front_door_conf"] = conf_f
        elif lbl == "glass_door":
            if abs(x_norm - 0.5) <= 0.25 and dist <= 1.80:
                out["closed_door_ahead"] = True
                out["glass_door_ahead"] = True
            if abs(x_norm - 0.5) <= 0.25 and dist <= 2.50:
                st_g = "open" if st == "open" else "closed"
                conf_g = float(obj.get("confidence") or (0.90 if dist <= 1.5 else 0.82))
                if out["front_door_state"] == "unknown" or st_g == "closed":
                    out["front_door_state"] = st_g
                    out["front_door_material"] = "glass"
                    out["front_door_conf"] = conf_g

    # Check BOTH LiDAR-projected objects AND raw grounded VLM furniture boxes (catches floating tabletops & thin chair
    # legs where 2D LiDAR rays shoot underneath — preventing Go2 from walking under chairs/tables!)
    all_furn = list(vlm_scene.get("projected_objects") or []) + list(vlm_scene.get("vlm_obstacles") or [])
    cluster_bearings: List[float] = []
    for obj in all_furn:
        lbl = str(obj.get("label", "")).strip().lower()
        if lbl not in FURNITURE_OBSTACLE_LABELS:
            continue
        dist = float(obj.get("dist_m") or obj.get("approx_dist_m") or 9.9)
        x_norm = float(obj.get("x_norm", 0.5))
        bbox = obj.get("bbox_1000")
        bearing = (0.5 - x_norm) * GO2_CAMERA_HFOV_RAD
        in_center_lane = abs(x_norm - 0.5) <= 0.25
        has_bbox = isinstance(bbox, (list, tuple)) and len(bbox) >= 4
        bbox_looms = (
            has_bbox
            and float(bbox[3]) >= 720.0
            and float(bbox[0]) <= 580.0
            and float(bbox[2]) >= 420.0
        )
        if (in_center_lane and dist <= 1.20) or (bbox_looms and dist <= 1.45):
            out["furniture_blocking"] = True
            out["furniture_bearing_rad"] = bearing
            if not out["reason"]:
                out["reason"] = f"{lbl}_ahead@{dist:.1f}m"
        if 0.15 <= x_norm <= 0.85 and (dist <= 1.90 or (has_bbox and float(bbox[3]) >= 560.0)):
            cluster_bearings.append(bearing)

    # Dense chair/table cluster filling the view with almost no open floor (e.g. '5x chair', floor=0%) -> NEVER drive in!
    if not out["furniture_blocking"] and len(cluster_bearings) >= 2 and float(out["floor_area_frac"] or 0.0) < 0.14:
        out["furniture_blocking"] = True
        out["furniture_bearing_rad"] = float(np.mean(cluster_bearings))
        if not out["reason"]:
            out["reason"] = f"furniture_cluster({len(cluster_bearings)})"

    return out


