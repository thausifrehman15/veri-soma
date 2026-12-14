#!/usr/bin/env python3
"""VLM-synchronized, narrow-doorway-squeezing autonomous big-office & loop-closure mapper for Unitree Go2.

Designed to run alongside:
  1. ./scripts/launch_go2_slam_mapping.sh --foxglove --ekf
  2. ./scripts/launch_go2_vlm.sh --auto-map

Key Capabilities:
  1. Closed-Loop VLM-Plan-Then-Execute (--vlm-sync): triggers immediate Qwen3-VL-2B scan ("__EXPLORE_SCAN__")
     and awaits fresh /go2/vlm/scene + /go2/fused_map updates before executing brisk 1.1-2.4m strides.
  2. Narrow-Doorway Squeeze (OPEN_DOOR_SQUEEZE): uses raw /scan +-10 deg narrow body corridor + LiDAR gap
     centering so Go2 squeezes cleanly through standard 0.75-0.95m open doorways without U-turning at the jambs.
  3. Table/Chair & Keepalive Shields: VLM close-furniture brake (table/chair ahead), all-inf keepalive /scan
     hold (LIDAR_KEEPALIVE_HOLD), and proprioceptive stuck-on-leg recovery (STUCK_BACKUP_RECOVERY).
  4. Full Big-Office Loop Closure: explores all reachable frontiers and open doors before closing the loop home.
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
    if not (0 <= sc_raw < width and 0 <= sr_raw < height):
        return None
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

    world_a = ryaw + angles[valid]
    ex = rx + arr[valid] * np.cos(world_a)
    ey = ry + arr[valid] * np.sin(world_a)
    cols = np.floor((ex - ox) / resolution).astype(np.int64)
    rows = np.floor((ey - oy) / resolution).astype(np.int64)

    hits = 0
    total = 0
    for r, c in zip(rows.tolist(), cols.tolist()):
        if not (0 <= r < height and 0 <= c < width):
            continue
        total += 1
        r0, r1 = max(0, r - 1), min(height, r + 2)
        c0, c1 = max(0, c - 1), min(width, c + 2)
        if np.any(occ[r0:r1, c0:c1]):
            hits += 1
    return round(hits / float(total), 4) if total > 0 else 0.0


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
                and doorway_gap.get("gap_found")
                and float(doorway_gap.get("gap_width_m", 0.0)) >= GO2_MIN_DOOR_WIDTH_M
                and not doorway_gap.get("front_bumper_blocked")
            )
            fwd_depth = float(doorway_gap.get("narrow_front_m", 0.0)) if doorway_gap else 0.0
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
) -> Optional[Tuple[Any, ...]]:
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
            utility = (gain * outward_bonus * lidar_align_bonus) / (0.8 + 0.85 * best_bfs + 1.0 * best_rev)

            cands.append(
                {
                    "xy": (fx, fy),
                    "rc": best_rc,
                    "bearing": bearing,
                    "utility": utility,
                    "is_uncovered": is_uncovered,
                    "bfs_dist": best_bfs,
                    "revisit_cost": best_rev,
                }
            )

    if not cands:
        return None

    # Uncovered tie-break tier (prefer uncovered regions first when available)
    uncovered_cands = [c for c in cands if c["is_uncovered"]]
    pool = uncovered_cands if uncovered_cands else cands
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


def compute_slow_vlm_explore_cmd(
    sectors_m: Dict[str, Optional[float]],
    imu_tilt_deg: float,
    vlm_scene: Optional[Dict[str, Any]],
    frontier_bearing_rad: Optional[float],
    *,
    is_paused: bool = False,
    awaiting_vlm: bool = False,
    initial_scan_active: bool = False,
    scan_valid: bool = True,
    now_unix: float = 0.0,
    max_vx: float = 0.45,
    max_vyaw: float = 0.72,
    stop_dist_m: float = 0.78,
    clear_dist_m: float = 1.08,
    backup_dist_m: float = 0.46,
    turn_dir_hint: float = 1.0,
    latched_turn_dir: float = 0.0,
    latched_uturn: bool = False,
    person_blocked_sec: float = 0.0,
    open_door_bearing_rad: Optional[float] = None,
    doorway_gap: Optional[Dict[str, Any]] = None,
    long_lidar_bearing_rad: Optional[float] = None,
    loop_return_bearing_rad: Optional[float] = None,
    stuck_recovery_phase: str = "",
    backtrack_active: bool = False,
    backtrack_steer_rad: float = 0.0,
    robot_yaw_rad: Optional[float] = None,
    forward_is_visited: bool = False,
    furniture_blocked_override: Optional[bool] = None,
    commit_past_threshold: bool = False,
    furn_block_front_m: float = FURN_BLOCK_FRONT_M,
    map_footprint_blocked: bool = False,
    overhead_blocked: bool = False,
    escape_bearing_rad: Optional[float] = None,
    door_needs_verify: bool = False,
    long_lidar_unexplored: bool = False,
) -> Tuple[float, float, str]:
    """Compute Go2-dimension-safe, doors-only-squeezing, backtrack-capable (vx, vyaw, state_reason) exploration command."""
    # 1. Hard IMU posture cutoff
    if imu_tilt_deg >= 15.0:
        return 0.0, 0.0, "SAFE_STOP_TILT"

    # 2. Never move blind on an all-inf keepalive /scan during brief LiDAR DDS dropout
    if not scan_valid:
        return 0.0, 0.0, "LIDAR_KEEPALIVE_HOLD"

    front = _sector_val(sectors_m, "front")
    front_left = _sector_val(sectors_m, "front_left")
    front_right = _sector_val(sectors_m, "front_right")
    left = _sector_val(sectors_m, "left")
    right = _sector_val(sectors_m, "right")
    rear = _sector_val(sectors_m, "rear")

    narrow_front = float(doorway_gap["narrow_front_m"]) if (doorway_gap and "narrow_front_m" in doorway_gap) else front
    front_bumper_blocked = bool(doorway_gap and doorway_gap.get("front_bumper_blocked"))
    rear_clear_box = bool(doorway_gap.get("rear_clear", rear >= (GO2_TAIL_X_M + GO2_REAR_BUFFER_M))) if doorway_gap else (rear >= (GO2_TAIL_X_M + GO2_REAR_BUFFER_M))
    can_reverse_safely = rear_clear_box and (rear >= (GO2_TAIL_X_M + GO2_REAR_BUFFER_M))

    left_space = min(front_left, 4.5) + 0.65 * min(left, 4.5)
    right_space = min(front_right, 4.5) + 0.65 * min(right, 4.5)
    if abs(left_space - right_space) > 0.25:
        esc_dir = 1.0 if left_space > right_space else -1.0
    else:
        esc_dir = 1.0 if turn_dir_hint >= 0.0 else -1.0

    # 3. Proprioceptive stuck/wedged recovery OR active breadcrumb backtrack retreat
    if stuck_recovery_phase == "backup":
        if can_reverse_safely:
            return -0.25, 0.0, "STUCK_BACKUP_RECOVERY"
        return 0.0, (-1.0 if turn_dir_hint >= 0 else 1.0) * max(max_vyaw, 0.82), "STUCK_ESCAPE_TURN"
    if stuck_recovery_phase == "turn":
        return 0.0, (-1.0 if turn_dir_hint >= 0 else 1.0) * max(max_vyaw, 0.82), "STUCK_ESCAPE_TURN"

    if backtrack_active:
        if can_reverse_safely:
            vy_bt = max(-0.22, min(0.22, 0.55 * backtrack_steer_rad))
            return -0.24, round(vy_bt, 3), "BACKTRACK_RETREAT"
        return 0.0, esc_dir * max_vyaw, "LIDAR_ESCAPE_TURN"

    # 4. Hard VLM safety layer (hazards & directly-blocking people)
    vlm = extract_vlm_guidance(vlm_scene, now_unix=now_unix)
    # If Go2 has already turned >=26 deg (0.45 rad) away from where vlm_scene was captured, stale directional
    # blockers (furniture/closed_door from the old heading) are no longer ahead!
    if robot_yaw_rad is not None and isinstance(vlm_scene, dict) and isinstance(vlm_scene.get("pose"), dict):
        v_yaw = vlm_scene["pose"].get("yaw")
        if v_yaw is not None and abs(_wrap_pi(float(robot_yaw_rad) - float(v_yaw))) >= 0.45:
            vlm["furniture_blocking"] = False
            vlm["closed_door_ahead"] = False
            vlm["glass_door_ahead"] = False
    if vlm["hazard_stop"]:
        return 0.0, 0.0, "VLM_HAZARD_HOLD"

    if vlm["person_blocking"]:
        if person_blocked_sec < 2.5:
            return 0.0, 0.0, "VLM_PERSON_YIELD"
        pb = vlm["person_bearing_rad"]
        bypass_dir = (-1.0 if (pb is not None and pb > 0) else 1.0) if abs(left_space - right_space) < 0.4 else esc_dir
        return 0.0, bypass_dir * max_vyaw, "VLM_PERSON_BYPASS_TURN"

    # 5. Stationary VLM feedback wait
    if awaiting_vlm:
        return 0.0, 0.0, "AWAIT_VLM"
    if is_paused:
        return 0.0, 0.0, "PAUSE_SCAN"

    # 6. HARD Go2 Physical Footprint / LiDAR Chin Bumper Guard
    #    Front LiDAR dome sits at x=+0.36m in base_link -> hard backup at x < 0.50m inside +-0.19m chin box.
    #    Dynamic VLM cross-check: if VLM confirms an empty straight hallway ahead AND narrow_front >= 1.25m,
    #    ignore wide +-30 deg grazing hits (front) so Go2 never reverses in an empty straight corridor!
    gap_found = bool(doorway_gap and doorway_gap.get("gap_found"))
    gap_w = float(doorway_gap.get("gap_width_m", 0.0)) if doorway_gap else 0.0
    gap_b = float(doorway_gap.get("gap_bearing_rad", 0.0)) if doorway_gap else 0.0
    gap_center_clear = float(doorway_gap.get("gap_center_front_m", narrow_front)) if doorway_gap else narrow_front

    # Close-up VLM frames often see the swung-open wooden door leaf as 'door(closed)' even while LiDAR sees a
    # wide-open >=2.0m passage straight through the doorway! Trust LiDAR for non-glass doorways (NEVER for glass!).
    lidar_proves_open_doorway = (
        not front_bumper_blocked
        and not vlm["hazard_stop"]
        and not vlm["furniture_blocking"]
        and not vlm.get("glass_door_ahead", False)
        and gap_found
        and gap_w >= GO2_MIN_DOOR_WIDTH_M
        and abs(gap_b) <= 0.45
        and narrow_front >= 2.00
        and gap_center_clear >= 2.00
    )
    eff_closed_door_ahead = bool(vlm["closed_door_ahead"]) and not lidar_proves_open_doorway
    # Once Go2 has crossed the doorway plane (s_along > 0) with clear front >= 0.45 m and clear chin bumper,
    # a late VLM closed-door flip does NOT spin the robot mid-threshold (hard physical bumper/tilt still preempt).
    if commit_past_threshold and not front_bumper_blocked and front >= 0.45 and not vlm.get("glass_door_ahead", False):
        eff_closed_door_ahead = False

    floor_b = vlm["floor_bearing_rad"]
    floor_area = float(vlm["floor_area_frac"] or 0.0)
    # Single-boolean furniture guard (uses FurnitureGuardState hysteresis/persistence when provided by node)
    if furniture_blocked_override is not None:
        eff_furniture_blocking = bool(furniture_blocked_override)
    else:
        path_blocked = (
            (narrow_front < FURN_BLOCK_NARROW_M)
            or (front < float(furn_block_front_m))
            or (floor_area < FURN_BLOCK_FLOOR_FRAC)
        )
        eff_furniture_blocking = bool(vlm["furniture_blocking"]) and path_blocked

    vlm_hallway_clear = (
        vlm["fresh"]
        and floor_b is not None
        and floor_area >= 0.18
        and abs(floor_b) <= 0.48
        and not vlm["hazard_stop"]
        and not vlm["person_blocking"]
        and not eff_furniture_blocking
        and not eff_closed_door_ahead
    )

    if overhead_blocked:
        if can_reverse_safely:
            return -0.22, 0.0, "OVERHEAD_TABLE_BACKUP"
        return 0.0, esc_dir * max_vyaw, "OVERHEAD_TABLE_TURN"

    if front_bumper_blocked or narrow_front < backup_dist_m or (front < backup_dist_m and not ((vlm_hallway_clear and narrow_front >= 1.25) or lidar_proves_open_doorway)):
        if can_reverse_safely:
            return -0.24, 0.0, "LIDAR_BACKUP"
        tdir = latched_turn_dir if abs(latched_turn_dir) > 0.5 else esc_dir
        return 0.0, tdir * max_vyaw, "LIDAR_ESCAPE_TURN"

    # 7. STRICTLY DOORS-ONLY Squeeze Mode (ONLY for verified open doors, NEVER between chairs or under tables!)
    #    Wider +-0.95 rad tolerance against noisy VLM depth + 88% LiDAR gap centering stops OPEN_DOOR_SQUEEZE <->
    #    OPEN_DOOR_ENTRY oscillation from steering Go2 into the doorframe jamb!
    #    Also: when Go2 is physically crossing a verified doorway threshold, the jambs can briefly slip past +-58 deg
    #    or flicker gap_width just below 0.52m for a single 100ms tick while narrow_front (+-8 deg) is wide open (>=1.5m)
    #    and the physical chin bumper box (+-0.19m) is completely clear — keep squeezing straight through instead of
    #    dropping into a latched CORRIDOR_UTURN between the jambs!
    threshold_corridor_clear = (
        not door_needs_verify
        and open_door_bearing_rad is not None
        and abs(open_door_bearing_rad) <= 0.45
        and doorway_gap is not None
        and front < clear_dist_m
        and not eff_closed_door_ahead
        and not eff_furniture_blocking
        and not front_bumper_blocked
        and narrow_front >= 1.50
    )
    can_squeeze_door = (
        not door_needs_verify
        and open_door_bearing_rad is not None
        and not eff_closed_door_ahead
        and not eff_furniture_blocking
        and not front_bumper_blocked
        and gap_found
        and gap_w >= GO2_MIN_DOOR_WIDTH_M
        and abs(_wrap_pi(gap_b - open_door_bearing_rad)) <= 0.95
        and max(narrow_front, gap_center_clear) >= 0.55
    )
    if (can_squeeze_door or threshold_corridor_clear) and abs(latched_turn_dir) < 0.5:
        squeeze_b = (0.88 * gap_b + 0.12 * open_door_bearing_rad) if can_squeeze_door else float(open_door_bearing_rad)
        if abs(squeeze_b) > 0.30 or (narrow_front < 0.52 and gap_center_clear >= 0.90 and abs(squeeze_b) > 0.08):
            turn_rate = min(max_vyaw, max(0.55, 1.45 * abs(squeeze_b)))
            return 0.0, round(math.copysign(turn_rate, squeeze_b), 3), "OPEN_DOOR_SQUEEZE_TURN"
        vyaw_sq = max(-0.40, min(0.40, 1.20 * squeeze_b))
        return 0.26, round(vyaw_sq, 3), "OPEN_DOOR_SQUEEZE"

    # 8. Hard LiDAR + VLM Furniture Safety Shield (dynamic clearance in VLM-verified straight hallways & open doorways!)
    if abs(latched_turn_dir) > 0.5:
        need_clear = max(clear_dist_m, 1.45) if latched_uturn else clear_dist_m
        # Exit turn latch early ONLY once front >= 1.0m AND lined up with an empty straight hallway or open doorway!
        if not (front >= 1.0 and ((vlm_hallway_clear and narrow_front >= 1.60) or lidar_proves_open_doorway)):
            if front < need_clear or min(front_left, front_right) < 0.45:
                return 0.0, math.copysign(max_vyaw, latched_turn_dir), ("CORRIDOR_UTURN" if latched_uturn else "LIDAR_AVOID_TURN")

    # Dynamic forward obstacle trigger: in an empty straight hallway or right inside an open doorway, trust narrow_front over wide jamb grazes!
    eff_front_blocked = (narrow_front < stop_dist_m) if ((vlm_hallway_clear and narrow_front >= 1.25) or lidar_proves_open_doorway or threshold_corridor_clear) else (front < stop_dist_m)
    eff_side_pinch = min(front_left, front_right) < (0.28 if (lidar_proves_open_doorway or threshold_corridor_clear) else (0.30 if vlm_hallway_clear else 0.36))
    eff_map_fp_blocked = bool(map_footprint_blocked) and not (narrow_front >= 2.0 and floor_area >= 0.22)
    if (
        eff_front_blocked
        or eff_side_pinch
        or eff_closed_door_ahead
        or eff_furniture_blocking
        or (eff_map_fp_blocked and escape_bearing_rad is None)
    ):
        # Back straight out ONLY when truly boxed into a tight furniture corner (NOT in a normal open hallway!)
        boxed_in = (
            narrow_front < 1.20
            and not vlm_hallway_clear
            and (
                (front < 0.65 and min(front_left, front_right) < 0.50)
                or (eff_furniture_blocking and front < 0.80 and min(front_left, front_right) < 0.52)
            )
        )
        if boxed_in and can_reverse_safely and not eff_closed_door_ahead:
            return -0.24, 0.0, "BACKTRACK_RETREAT"
        # A passage with >= 1.50m clear narrow_front straight ahead is NOT a dead end (e.g. doorway jambs grazing +-30 deg)!
        is_dead_end = (
            (front < stop_dist_m)
            and (narrow_front < 1.50)
            and (front_left < 1.15)
            and (front_right < 1.15)
            and not lidar_proves_open_doorway
        )
        if is_dead_end:
            return 0.0, esc_dir * max_vyaw, "CORRIDOR_UTURN"
        if eff_closed_door_ahead and front >= stop_dist_m:
            return 0.0, esc_dir * max_vyaw, "VLM_CLOSED_DOOR_TURN"
        if (eff_furniture_blocking or map_footprint_blocked) and front >= stop_dist_m:
            # Keep committed turn sign while avoiding furniture/table footprints so left/right ping-pong NEVER occurs!
            if abs(latched_turn_dir) > 0.5:
                f_dir = latched_turn_dir
            else:
                fb = vlm["furniture_bearing_rad"]
                f_dir = (-1.0 if (fb is not None and fb > 0) else 1.0) if abs(left_space - right_space) < 0.45 else esc_dir
            return 0.0, math.copysign(max_vyaw, f_dir), ("MAP_TABLE_AVOID_TURN" if (map_footprint_blocked and not eff_furniture_blocking) else "VLM_FURNITURE_AVOID_TURN")
        return 0.0, esc_dir * max_vyaw, "LIDAR_AVOID_TURN"

    # 9. Optional initial scan
    if initial_scan_active:
        return 0.0, max_vyaw, "INIT_360_SCAN"

    # 10. Dynamic VLM-guided planning priority:
    #     Loop Return > VLM+LiDAR Open Door > Full Straight Corridor Completion > Frontier > Long LiDAR > Floor Path
    strong_vlm_corridor = vlm_hallway_clear and (max(front, narrow_front) >= 1.45)
    # Never spin 180 deg away from a wide-open, unvisited clear corridor straight ahead just because a blurry turn
    # frame briefly reported floor=0% and a distant frontier sits behind Go2!
    clear_lidar_corridor_ahead = (
        not front_bumper_blocked
        and not vlm["hazard_stop"]
        and not vlm["person_blocking"]
        and not vlm["furniture_blocking"]
        and not eff_closed_door_ahead
        and front >= 2.20
        and narrow_front >= 2.80
        and gap_found
        and gap_w >= 0.90
        and long_lidar_bearing_rad is not None
        and abs(long_lidar_bearing_rad) <= 0.50
    )

    door_b = open_door_bearing_rad if open_door_bearing_rad is not None else vlm["open_door_bearing_rad"]

    if escape_bearing_rad is not None:
        target_b = float(escape_bearing_rad)
        mode = "MAP_ESCAPE_WALK"
    elif loop_return_bearing_rad is not None:
        if floor_b is not None and abs(_wrap_pi(loop_return_bearing_rad - floor_b)) <= 0.85:
            target_b = 0.60 * loop_return_bearing_rad + 0.40 * floor_b
        else:
            target_b = loop_return_bearing_rad
        mode = "LOOP_RETURN_WALK"
    elif door_b is not None:
        if door_needs_verify:
            # Approach staging point cleanly without premature doorway squeeze — DoorVerifyController holds for VLM!
            target_b = door_b
            mode = "DOOR_VERIFY_APPROACH"
        elif gap_found and gap_w >= GO2_MIN_DOOR_WIDTH_M and abs(_wrap_pi(gap_b - door_b)) <= 1.05:
            # Bias toward the real LiDAR doorway gap when available so noisy VLM depth never pulls Go2 into a jamb
            target_b = 0.80 * gap_b + 0.20 * door_b
            mode = "OPEN_DOOR_ENTRY"
        else:
            target_b = door_b
            mode = "OPEN_DOOR_ENTRY"
    elif strong_vlm_corridor and frontier_bearing_rad is not None and abs(_wrap_pi(frontier_bearing_rad - floor_b)) <= 0.90:
        target_b = 0.50 * frontier_bearing_rad + 0.50 * floor_b
        mode = "VLM_CORRIDOR_CRUISE"
    elif not forward_is_visited and strong_vlm_corridor and narrow_front >= 1.60 and (frontier_bearing_rad is None or abs(frontier_bearing_rad) > 0.70):
        # Complete the full straight UNVISITED hallway ahead using VLM floor center + LiDAR wall centering
        wall_center_b = max(-0.22, min(0.22, (min(left, 3.0) - min(right, 3.0)) * 0.14))
        target_b = 0.65 * floor_b + 0.35 * wall_center_b
        mode = "VLM_CORRIDOR_CRUISE"
    elif not forward_is_visited and clear_lidar_corridor_ahead and (frontier_bearing_rad is None or abs(frontier_bearing_rad) > 0.85):
        target_b = long_lidar_bearing_rad
        mode = "LONG_LIDAR_EXPLORE"
    elif long_lidar_unexplored and long_lidar_bearing_rad is not None and (frontier_bearing_rad is None or abs(frontier_bearing_rad) > 1.20):
        # Actively turn to look down far LiDAR sightlines penetrating unexplored (-1) map space!
        target_b = long_lidar_bearing_rad
        mode = "LONG_LIDAR_EXPLORE"
    elif frontier_bearing_rad is not None and floor_b is not None and abs(_wrap_pi(frontier_bearing_rad - floor_b)) <= 1.05:
        target_b = 0.55 * frontier_bearing_rad + 0.45 * floor_b
        mode = "VLM_FRONTIER_WALK"
    elif frontier_bearing_rad is not None:
        target_b = frontier_bearing_rad
        mode = "FRONTIER_WALK"
    elif not forward_is_visited and strong_vlm_corridor:
        target_b = floor_b
        mode = "VLM_CORRIDOR_CRUISE"
    elif long_lidar_bearing_rad is not None:
        target_b = long_lidar_bearing_rad
        mode = "LONG_LIDAR_EXPLORE"
    elif floor_b is not None:
        target_b = floor_b
        mode = "VLM_FLOOR_WALK"
    else:
        side_diff = max(-1.0, min(1.0, (left_space - right_space) * 0.22))
        target_b = 0.30 * side_diff
        mode = "LIDAR_CORRIDOR_WALK"

    if abs(target_b) > 0.65:
        if mode == "LOOP_RETURN_WALK" and front >= 1.25 and min(front_left, front_right) < 0.90 and (target_b * esc_dir) < 0.0:
            # Glide forward out of tight obstacle pocket before turning back toward home, preventing -0.72 <-> +0.72 spin-lock!
            return 0.26, round(0.35 * esc_dir, 3), "LOOP_RETURN_WALK"
        if front < stop_dist_m:
            # Never emit FRONTIER_WALK_TURN in the opposite direction while front < stop_dist_m (prevents +-0.72 ping-pong!)
            tdir = latched_turn_dir if abs(latched_turn_dir) > 0.5 else esc_dir
            return 0.0, math.copysign(max_vyaw, tdir), "LIDAR_AVOID_TURN"
        return 0.0, math.copysign(max_vyaw, target_b), f"{mode}_TURN"

    # Smooth adaptive speed: brisk 0.45 m/s in open halls, slower 0.26-0.34 m/s near desks/chairs
    speed_scale = 1.0
    if mode == "MAP_ESCAPE_WALK":
        speed_scale = min(speed_scale, 0.65)
    if mode == "OPEN_DOOR_ENTRY":
        speed_scale = min(speed_scale, 0.72)
    if front < 1.80:
        speed_scale = min(speed_scale, max(0.56, (front - stop_dist_m) / max(0.25, 1.80 - stop_dist_m)))
    if abs(target_b) > 0.35:
        speed_scale = min(speed_scale, 0.72)

    # Gentle side-wall / table-leg repulsion so Go2 glides away from a nearby desk instead of clipping its shoulders
    side_nudge = 0.0
    if front_left < 0.56 and front_right > front_left + 0.15:
        side_nudge = -0.24
    elif front_right < 0.56 and front_left > front_right + 0.15:
        side_nudge = 0.24

    vx = max(0.25, min(max_vx, max_vx * speed_scale))
    vyaw = max(-0.48, min(0.48, 0.95 * target_b + side_nudge))
    return round(vx, 3), round(vyaw, 3), mode


def plan_stride_distance_m(front_m: float, floor_area_frac: float, max_stride_m: float = 4.5) -> float:
    """Choose adaptive advance stride length between synchronized VLM scans based on sightline clearance."""
    if front_m >= 2.8 and floor_area_frac >= 0.20:
        return max_stride_m
    if front_m >= 1.8:
        return min(max_stride_m, 2.5)
    return min(max_stride_m, 1.4)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VLM-synchronized, doorway-squeezing big-office mapper for Unitree Go2.")
    p.add_argument("--max-vx", type=float, default=0.45, help="Cruise speed in open office/corridor (m/s).")
    p.add_argument("--max-vyaw", type=float, default=0.72, help="Crisp turn rate (rad/s, well above carpet deadband).")
    p.add_argument("--vlm-sync", dest="vlm_sync", action="store_true", default=True, help="Wait for fresh VLM reply before each stride (default: ON).")
    p.add_argument("--no-vlm-sync", dest="vlm_sync", action="store_false", help="Disable VLM wait-for-reply synchronization.")
    p.add_argument("--vlm-wait-timeout", type=float, default=9.0, help="Max seconds to wait for a fresh VLM reply before fallback.")
    p.add_argument("--stride-dist", type=float, default=4.5, help="Max forward stride distance (m) per VLM-approved move (continuous VLM still runs in background).")
    p.add_argument("--stride-sec", type=float, default=9.0, help="Max duration (s) of one VLM-approved stride before pause-check.")
    p.add_argument("--stride-turn-deg", type=float, default=95.0, help="Re-scan with VLM after rotating this many degrees.")
    p.add_argument("--stop-dist", type=float, default=0.78, help="Front LiDAR distance (m, base_link) to initiate obstacle turn (0.42m ahead of LiDAR dome).")
    p.add_argument("--clear-dist", type=float, default=1.08, help="Front LiDAR clearance (m, base_link) required to exit turn latch.")
    p.add_argument("--backup-dist", type=float, default=0.46, help="Emergency front LiDAR backup threshold (m, base_link = 0.10m ahead of LiDAR dome; chin box guards 0.50m).")
    p.add_argument("--min-turn-sec", type=float, default=1.15, help="Minimum committed turn duration to eliminate chatter.")
    p.add_argument("--uturn-sec", type=float, default=2.30, help="Minimum committed U-turn duration at corridor dead-end.")
    p.add_argument("--loop-return-dist", type=float, default=18.0, help="Min reach (m) before allowing final loop-return home.")
    p.add_argument("--max-duration-sec", type=float, default=600.0, help="Total mapping budget (s); last 20%% reserved for loop closure.")
    p.add_argument("--min-battery-soc", type=float, default=GLOBAL_MIN_BATTERY_SOC_PCT, help="Global low-battery SOC threshold (%%) below which Go2 forces LOOP_RETURN from any phase (default: <5.0%%).")
    p.add_argument("--auto-save-map", type=str, default="", help="If set, automatically run scripts/save_go2_map.sh <NAME> when exploration finishes cleanly.")
    p.add_argument("--explore-strategy", choices=("legacy", "two_phase"), default="two_phase", help="Exploration strategy: 'two_phase' (MACRO_EXPLORE -> GAP_EXPLOIT -> LOOP_RETURN, default) or 'legacy' (immediate doorway entry).")
    p.add_argument("--door-classify-only", action="store_true", help="Phase B.1 staging mode: detect & classify door candidates via LiDAR+VLM without crossing them.")
    p.add_argument("--furn-block-front-m", type=float, default=FURN_BLOCK_FRONT_M, help="Front LiDAR distance (m) below which VLM furniture avoidance triggers.")
    p.add_argument("--targets-yaml", default="maps/explore_targets.yaml", help="YAML file storing visited Pass-1 exploration targets (T1, T2, ...) for 2nd-pass refinement.")
    p.add_argument("--second-pass", action="store_true", help="Revisit saved Pass-1 targets from --targets-yaml in order to refine map detail & loop closure.")
    p.add_argument("--dry-run", action="store_true", help="Compute and log commands without publishing non-zero /cmd_vel.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    import rclpy
    import yaml
    from geometry_msgs.msg import Point, Twist
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, LaserScan
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener
    from visualization_msgs.msg import Marker, MarkerArray

    class Go2VLMExplorerNode(Node):
        def __init__(self) -> None:
            super().__init__("go2_vlm_explorer")
            self._lock = threading.RLock()
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)

            self._sector_hist: Deque[Dict[str, Optional[float]]] = deque(maxlen=3)
            self._bumper_hist: Deque[float] = deque(maxlen=3)
            self._narrow_hist: Deque[float] = deque(maxlen=3)
            self._raw_scan: Optional[Tuple[List[float], float, float, float, float]] = None
            self._scan_valid: bool = False
            self._last_scan_mono: float = 0.0
            self._tilt_deg: float = 0.0
            self._odom_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self._actual_vel: Tuple[float, float] = (0.0, 0.0)
            self._map_msg: Optional[OccupancyGrid] = None
            self._fused_map_msg: Optional[OccupancyGrid] = None
            self._vlm_scene: Optional[Dict[str, Any]] = None
            self._vlm_seq: int = 0
            self._frontier_bearing: Optional[float] = None
            self._frontier_xy: Optional[Tuple[float, float]] = None
            self._frontier_locked_mono: float = 0.0
            self._frontier_best_dist_m: float = 999.0
            self._frontier_avoid_hits: int = 0
            self._preferred_lidar_bearing: Optional[float] = None
            self._skipped_frontiers: List[Tuple[Tuple[float, float], float]] = []
            self._frontier_blacklist = FrontierBlacklist()
            self._lidar_door_cooldown_until: float = 0.0
            self._dwell_anchor_xy: Optional[Tuple[float, float]] = None
            self._dwell_since_mono: float = 0.0
            self._yaw_flip_times: Deque[float] = deque(maxlen=8)
            self._last_vyaw_sign: float = 0.0
            self._no_frontier_since_mono: Optional[float] = None

            self._start_xy: Optional[Tuple[float, float]] = None
            self._max_dist_from_start: float = 0.0
            self._last_reach_progress_mono: float = time.monotonic()
            self._visited_bins: Set[Tuple[int, int]] = set()
            self._visit_counts: Dict[Tuple[int, int], int] = {}
            self._visited_targets: List[Dict[str, Any]] = []  # Visited coverage waypoints T1, T2, ... (2.5m spacing)
            self._pass2_queue: List[Dict[str, Any]] = []
            self._targets_yaml_path = Path(args.targets_yaml)
            if not self._targets_yaml_path.is_absolute():
                self._targets_yaml_path = REPO_ROOT / self._targets_yaml_path
            if args.second_pass and self._targets_yaml_path.exists():
                try:
                    loaded = yaml.safe_load(self._targets_yaml_path.read_text(encoding="utf-8")) or {}
                    self._pass2_queue = list(loaded.get("targets") or [])
                except Exception:
                    self._pass2_queue = []
            self._trail_xy: Deque[Tuple[float, float]] = deque(maxlen=40)
            self._recent_poses: Deque[Tuple[float, float, float]] = deque(maxlen=40)
            self._backtrack_until_mono: float = 0.0
            self._last_loop_escape_mono: float = 0.0
            self._entered_door_xys: List[Tuple[float, float]] = []
            self._active_open_door: Optional[Dict[str, Any]] = None
            self._active_door_start_mono: float = 0.0
            self._active_door_marked: bool = False
            self._door_avoid_hits: int = 0
            self._door_commit = DoorCommitTracker()
            self._door_verify = DoorVerifyController()
            self._door_safety_abort_counts: Dict[Tuple[int, int], int] = {}
            self._furn_guard = FurnitureGuardState(block_front_m=args.furn_block_front_m)
            self._explore_strategy: str = str(args.explore_strategy)
            self._explore_phase: str = "MACRO_EXPLORE" if self._explore_strategy == "two_phase" else "LEGACY"
            self._deferred_doors = DeferredDoorQueue()
            self._opening_tracker = LidarOpeningTracker()
            self._door_jobs = DoorJobManager()
            self._excursion_leash: Optional[ExcursionLeash] = None
            self._battery_soc_pct: Optional[float] = None
            self._last_known_bfs_home_m: float = 0.0
            self._last_new_target_mono: float = time.monotonic()
            self._active_door_room_start_mono: Optional[float] = None
            self._active_door_approach_blocked_ticks: int = 0
            self._prev_deferred_marker_ids: Set[int] = set()
            self._loop_return_active: bool = False
            self._loop_closed: bool = False

            self._start_mono = time.monotonic()
            self._state = "AWAIT_VLM" if args.vlm_sync else "EXECUTE_STRIDE"
            self._await_start_mono = self._start_mono
            self._await_seq_target = 0
            self._scan_requested = False
            self._stride_start_mono = self._start_mono
            self._stride_start_pose: Optional[Tuple[float, float, float]] = None
            self._stride_target_dist = args.stride_dist

            self._turn_dir_hint = 1.0
            self._latched_turn_dir = 0.0
            self._latched_uturn = False
            self._latch_until_mono = 0.0
            self._door_squeeze_until_mono = 0.0
            self._skipped_doors: List[Tuple[Tuple[float, float], float]] = []
            self._person_block_start_mono: Optional[float] = None

            # Proprioceptive stuck/wedged recovery state
            self._last_cmd_vel: Tuple[float, float] = (0.0, 0.0)
            self._stuck_since_mono: Optional[float] = None
            self._recovery_phase: str = ""
            self._recovery_until_mono: float = 0.0
            self._escape_anchor_xy: Optional[Tuple[float, float]] = None
            self._escape_until_mono: float = 0.0
            self._last_escape_mono: float = -999.0
            self._overhead_blocked: bool = False
            self._overhead_streak: int = 0
            self._fused_blocked_streak: int = 0
            self._auto_save_started: bool = False
            self._state_log_path: Path = DEFAULT_STAGING_DIR / "explorer_states.log"
            try:
                self._state_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._state_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(
                        f"=== EXPLORER SESSION START {time.strftime('%Y-%m-%d %H:%M:%S')} "
                        f"strategy={self._explore_strategy} max_vx={args.max_vx} budget={args.max_duration_sec}s ===\n"
                    )
            except OSError:
                pass

            self._last_logged_reason = ""
            self._last_log_mono = 0.0
            self._last_stage_log_mono = 0.0
            self._done = False

            sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
            )
            map_qos = QoSProfile(
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos)
            self.create_subscription(Imu, "/go2/imu", self._on_imu, sensor_qos)
            self.create_subscription(Odometry, "/go2/odom", self._on_odom, 10)
            self.create_subscription(OccupancyGrid, "/go2/fused_map", self._on_fused_map, map_qos)
            self.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
            self.create_subscription(String, "/go2/vlm/scene", self._on_vlm_scene, 10)
            self.create_subscription(String, "/go2/safety/overhead_obstacle", self._on_overhead_obstacle, 10)
            try:
                from unitree_go.msg import LowState  # type: ignore[import-not-found]
                self.create_subscription(LowState, "/lf/lowstate", self._on_lowstate, sensor_qos)
            except Exception:
                pass

            self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
            self.pub_vlm_cmd = self.create_publisher(String, "/go2/vlm/command", 10)
            self.pub_explore_markers = self.create_publisher(MarkerArray, "/go2/explore/markers", 10)
            # Also mirror T1..Tk region markers onto /go2/aruco_markers (already displayed in Foxglove Studio!)
            self.pub_foxglove_markers = self.create_publisher(MarkerArray, "/go2/aruco_markers", 10)
            self.create_timer(0.10, self._control_tick)
            self.create_timer(1.0, self._frontier_tick)

            self.get_logger().info(
                f"VLM-Sync Doorway-Squeezing Big-Office Explorer started "
                f"(strategy={self._explore_strategy}, vx={args.max_vx:.2f}m/s, vyaw={args.max_vyaw:.2f}rad/s, "
                f"vlm_sync={args.vlm_sync}, stride={args.stride_dist:.1f}m, "
                f"budget={args.max_duration_sec:.0f}s, dry_run={args.dry_run}). "
                "Press Ctrl+C anytime to stop immediately."
            )

        def _log_explorer_event(self, record: Dict[str, Any]) -> None:
            try:
                append_jsonl(DEFAULT_STAGING_DIR / "explorer_events.jsonl", dict(record))
            except OSError:
                pass

        def _compute_est_return_sec(self, pose: Tuple[float, float, float], m: Any) -> float:
            with self._lock:
                start_xy = self._start_xy
                last_bfs = self._last_known_bfs_home_m
            if start_xy is None:
                return LOOP_RETURN_BUFFER_SEC
            bfs_home: Optional[float] = None
            if m is not None:
                bfs_home = compute_grid_bfs_path_length(
                    m.data,
                    int(m.info.width),
                    int(m.info.height),
                    float(m.info.resolution),
                    (float(m.info.origin.position.x), float(m.info.origin.position.y)),
                    (pose[0], pose[1]),
                    start_xy,
                )
                if bfs_home is not None:
                    with self._lock:
                        self._last_known_bfs_home_m = max(0.0, float(bfs_home))
                        last_bfs = self._last_known_bfs_home_m
            return estimate_return_time_sec(
                (pose[0], pose[1]),
                start_xy,
                bfs_dist_home_m=bfs_home,
                last_known_bfs_home_m=last_bfs,
            )

        def _update_explore_phase(self, pose: Tuple[float, float, float], m: Any, now_mono: float) -> float:
            est_ret = self._compute_est_return_sec(pose, m)
            if self._explore_strategy != "two_phase" or self._pass2_queue:
                return est_ret
            elapsed = max(0.0, now_mono - self._start_mono)
            with self._lock:
                cur_phase = self._explore_phase
                no_f_sec = (now_mono - self._no_frontier_since_mono) if self._no_frontier_since_mono is not None else 0.0
                since_new_t = max(0.0, now_mono - self._last_new_target_mono)
                q_cnt = self._deferred_doors.pending_count()
                has_active = self._active_open_door is not None
                soc_now = self._battery_soc_pct
            next_phase, why = step_explore_phase(
                cur_phase,
                elapsed_sec=elapsed,
                max_duration_sec=args.max_duration_sec,
                est_return_sec=est_ret,
                no_frontier_sec=no_f_sec,
                since_new_target_sec=since_new_t,
                queued_doors_count=q_cnt,
                has_active_door=has_active,
                battery_soc_pct=soc_now,
                min_battery_soc_pct=args.min_battery_soc,
            )
            if (
                cur_phase == "MACRO_EXPLORE"
                and next_phase == "LOOP_RETURN"
                and why == "macro_exhausted_empty_queue"
                and elapsed < MACRO_WARMUP_SEC
            ):
                next_phase, why = "MACRO_EXPLORE", None
            if next_phase != cur_phase and why is not None:
                rem = max(0.0, args.max_duration_sec - elapsed)
                with self._lock:
                    self._explore_phase = next_phase
                    if next_phase == "LOOP_RETURN":
                        self._loop_return_active = True
                        self._active_open_door = None
                        self._active_door_room_start_mono = None
                self.get_logger().info(
                    f"[EXPLORE/PHASE] {cur_phase} -> {next_phase} "
                    f"(reason={why}, queued={q_cnt}, rem={rem:.1f}s, est_return={est_ret:.1f}s)"
                )
                self._log_explorer_event(
                    {
                        "event_type": "phase_transition",
                        "from_phase": cur_phase,
                        "to_phase": next_phase,
                        "transition_reason": why,
                        "queued_doors": q_cnt,
                        "elapsed_sec": round(elapsed, 2),
                        "rem_time_sec": round(rem, 2),
                        "est_return_sec": round(est_ret, 2),
                    }
                )
            return est_ret

        def _enqueue_visible_open_doors(self, vlm_scene: Optional[Dict[str, Any]], pose: Tuple[float, float, float], m: Any) -> None:
            rx, ry, ryaw = pose
            with self._lock:
                visited_t_xys = [(float(t["x"]), float(t["y"])) for t in self._visited_targets]
                entered_xys = list(self._entered_door_xys)
                visited_bins_snap = set(self._visited_bins)

            raw_doors: List[Tuple[Tuple[float, float], Tuple[float, float], Optional[int], float]] = []
            if isinstance(vlm_scene, dict):
                for d in vlm_scene.get("known_open_doors") or []:
                    if str(d.get("state", "open")).lower() == "open" and d.get("position_xy"):
                        px, py = float(d["position_xy"][0]), float(d["position_xy"][1])
                        app = d.get("approach_xy")
                        axy = (float(app[0]), float(app[1])) if (app and len(app) >= 2) else (rx, ry)
                        raw_doors.append(((px, py), axy, d.get("id"), math.hypot(px - rx, py - ry)))
                for obj in vlm_scene.get("projected_objects") or []:
                    if str(obj.get("label", "")).lower() == "door" and str(obj.get("state", "")).lower() == "open" and obj.get("map_xy"):
                        px, py = float(obj["map_xy"][0]), float(obj["map_xy"][1])
                        raw_doors.append(((px, py), (rx, ry), None, math.hypot(px - rx, py - ry)))
            for d_xy, app_xy, did, dist_m in raw_doors:
                if dist_m < 0.40 or dist_m > 9.0:
                    continue
                if m is not None:
                    d_norm = estimate_door_normal_yaw(
                        d_xy,
                        app_xy,
                        m.data,
                        int(m.info.width),
                        int(m.info.height),
                        float(m.info.resolution),
                        (float(m.info.origin.position.x), float(m.info.origin.position.y)),
                    )
                    bfs_len = compute_grid_bfs_path_length(
                        m.data,
                        int(m.info.width),
                        int(m.info.height),
                        float(m.info.resolution),
                        (float(m.info.origin.position.x), float(m.info.origin.position.y)),
                        (rx, ry),
                        app_xy,
                    )
                    reachable = bfs_len is not None
                else:
                    d_norm = estimate_door_normal_yaw(d_xy, app_xy)
                    reachable = True
                tx = d_xy[0] + 1.55 * math.cos(d_norm)
                ty = d_xy[1] + 1.55 * math.sin(d_norm)
                entry, ev = self._deferred_doors.enqueue(
                    d_xy,
                    (tx, ty),
                    app_xy,
                    d_norm,
                    door_id=did,
                    dist_m=dist_m,
                    reachable_at_queue=reachable,
                    reopened_now=True,
                )
                if ev is not None:
                    self._log_explorer_event(ev)
                    self.get_logger().info(
                        f"[EXPLORE/DOOR] GAP #{ev['queue_id']} queued at ({d_xy[0]:+.1f}, {d_xy[1]:+.1f}) "
                        f"reachable={reachable} (total_queued={self._deferred_doors.pending_count()})"
                    )

            # Dual-source side-door discovery: enqueue BOTH LidarOpeningTracker wall openings AND
            # perimeter map wall-breaks (find_unvisited_lidar_doorways) leading into missing (-1) map space!
            if m is not None:
                mw, mh, mres = int(m.info.width), int(m.info.height), float(m.info.resolution)
                m_ori = (float(m.info.origin.position.x), float(m.info.origin.position.y))

                # Catch wall-breaks passed while turning via perimeter map detector
                map_door = find_unvisited_lidar_doorways(
                    m.data,
                    mw,
                    mh,
                    mres,
                    m_ori,
                    pose,
                    visited_bins=visited_bins_snap,
                    entered_door_xys=entered_xys,
                    max_dist_m=12.0,
                )
                if map_door is not None:
                    md_xy = tuple(map_door["door_xy"])
                    md_tgt = tuple(map_door["target_xy"])
                    md_nyaw = math.atan2(md_tgt[1] - md_xy[1], md_tgt[0] - md_xy[0])
                    md_w = float(map_door.get("width_m", 0.95))
                    job_m, is_new_m = self._door_jobs.upsert_candidate(md_xy, md_nyaw, md_w, source="map_wall_break")
                    if is_new_m:
                        self._log_explorer_event({
                            "event_type": "DOOR_CANDIDATE",
                            "reason": "DOOR_CANDIDATE",
                            "source": "map_wall_break",
                            "job_id": job_m["job_id"],
                            "center_xy": list(job_m["center_xy"]),
                            "width_m": job_m["width_m"],
                        })

                unverified_pending = sum(
                    1 for e in self._deferred_doors.queued_entries() if bool(e.get("needs_vlm_verify"))
                )
                for job in self._door_jobs.jobs:
                    if unverified_pending >= MAX_PENDING_UNVERIFIED_GAPS:
                        break
                    if job.get("virtual_wall_active") or job.get("status") not in ("unexplored", "ready"):
                        continue
                    w_m = float(job.get("width_m", 0.90))
                    if w_m < 0.68 or w_m > 1.35:
                        continue
                    d_xy = tuple(job["center_xy"])
                    nyaw = float(job["normal_yaw"])
                    unk_beyond = has_missing_map_beyond_door(m.data, mw, mh, mres, m_ori, d_xy, nyaw)
                    if unk_beyond < SIDE_DOOR_MIN_UNKNOWN_FRAC:
                        continue
                    app_xy = (d_xy[0] - STAGING_DIST_SOLID_M * math.cos(nyaw), d_xy[1] - STAGING_DIST_SOLID_M * math.sin(nyaw))
                    tgt_xy = (d_xy[0] + 1.55 * math.cos(nyaw), d_xy[1] + 1.55 * math.sin(nyaw))
                    if visited_t_xys and any(math.hypot(tgt_xy[0] - vx_t, tgt_xy[1] - vy_t) < 2.2 for vx_t, vy_t in visited_t_xys):
                        continue
                    bfs_len = compute_grid_bfs_path_length(m.data, mw, mh, mres, m_ori, (rx, ry), app_xy)
                    if bfs_len is None:
                        continue
                    entry, ev = self._deferred_doors.enqueue(
                        d_xy,
                        tgt_xy,
                        app_xy,
                        nyaw,
                        door_width_m=w_m,
                        dist_m=math.hypot(d_xy[0] - rx, d_xy[1] - ry),
                        reachable_at_queue=True,
                        needs_vlm_verify=True,
                    )
                    if entry is not None:
                        entry["job_id"] = int(job["job_id"])
                        entry["material"] = str(job.get("material", "unknown"))
                        entry["crossed_before"] = bool(job.get("crossed_before", False))
                        entry["glass_suspect"] = bool(job.get("glass_suspect", False))
                    if ev is not None:
                        unverified_pending += 1
                        self._log_explorer_event(ev)
                        self.get_logger().info(
                            f"[EXPLORE/DOOR] Side GAP #{ev['queue_id']} ({job.get('source', 'lidar')}, missing_map={unk_beyond:.0%}) "
                            f"queued at ({d_xy[0]:+.1f}, {d_xy[1]:+.1f})!"
                        )

        def _on_scan(self, msg: LaserScan) -> None:
            ranges = list(msg.ranges)
            rmin = float(msg.range_min or 0.12)
            rmax = float(msg.range_max or 12.0)
            finite_n = sum(1 for r in ranges if math.isfinite(r) and rmin <= r <= rmax)
            with self._lock:
                self._last_scan_mono = time.monotonic()
                if finite_n < 8:
                    self._scan_valid = False
                    return
                self._scan_valid = True
                self._raw_scan = (ranges, float(msg.angle_min), float(msg.angle_increment), rmin, rmax)
                summary = summarize_laserscan(ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
                self._sector_hist.append(dict(summary.get("sectors_m") or {}))

        def _on_imu(self, msg: Imu) -> None:
            q = msg.orientation
            tilt = _tilt_deg_from_quat(q.x, q.y, q.z, q.w)
            with self._lock:
                self._tilt_deg = tilt

        def _on_lowstate(self, msg: Any) -> None:
            try:
                soc = float(msg.bms_state.soc)
                if 0.0 <= soc <= 100.0:
                    with self._lock:
                        self._battery_soc_pct = soc
            except Exception:
                pass

        def _on_odom(self, msg: Odometry) -> None:
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            tw = msg.twist.twist
            with self._lock:
                self._odom_pose = (float(p.x), float(p.y), _yaw_from_quat(q.x, q.y, q.z, q.w))
                self._actual_vel = (float(tw.linear.x), float(tw.angular.z))

        def _on_map(self, msg: OccupancyGrid) -> None:
            with self._lock:
                self._map_msg = msg

        def _on_fused_map(self, msg: OccupancyGrid) -> None:
            with self._lock:
                self._fused_map_msg = msg

        def _on_vlm_scene(self, msg: String) -> None:
            try:
                data = json.loads(msg.data)
            except Exception:
                return
            if isinstance(data, dict):
                with self._lock:
                    self._vlm_scene = data
                    seq = int(data.get("vlm_seq") or (self._vlm_seq + 1))
                    self._vlm_seq = max(self._vlm_seq + 1, seq)

        def _on_overhead_obstacle(self, msg: String) -> None:
            try:
                data = json.loads(msg.data)
            except Exception:
                return
            if isinstance(data, dict):
                blk = bool(data.get("overhead_blocked", False))
                with self._lock:
                    self._overhead_streak = (self._overhead_streak + 1) if blk else 0
                    self._overhead_blocked = self._overhead_streak >= 2

        def _log_state_line(self, line: str) -> None:
            try:
                self._state_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._state_log_path.open("a", encoding="utf-8") as sf:
                    sf.write(line + "\n")
            except OSError:
                pass

        def _trigger_map_escape(
            self,
            pose: Tuple[float, float, float],
            m: Any,
            now_mono: float,
            *,
            reason: str,
            need_reverse: bool = False,
            force: bool = False,
        ) -> Optional[Tuple[float, float]]:
            """Use the live generating map to pick a wide-open escape anchor and route Go2 out of a trap."""
            with self._lock:
                if self._escape_anchor_xy is not None:
                    return self._escape_anchor_xy
                if (not force) and (now_mono - self._last_escape_mono) < MAP_ESCAPE_COOLDOWN_SEC:
                    return None
                self._last_escape_mono = now_mono
            rx, ry = float(pose[0]), float(pose[1])
            with self._lock:
                trail_snap = list(self._trail_xy)
                vt_snap = [(float(t["x"]), float(t["y"])) for t in self._visited_targets]
                self._skipped_frontiers.append(((rx, ry), now_mono + 90.0))
                if reason.startswith("dwell") and self._frontier_xy is not None:
                    self._skipped_frontiers.append((self._frontier_xy, now_mono + 60.0))
                    self._frontier_xy = None
                    self._frontier_avoid_hits = 0
                self._visit_counts[(int(math.floor(rx)), int(math.floor(ry)))] = (
                    self._visit_counts.get((int(math.floor(rx)), int(math.floor(ry))), 0) + 4
                )
            anchor: Optional[Tuple[float, float]] = None
            if m is not None and len(m.data) >= int(m.info.width) * int(m.info.height):
                esc = find_map_escape_anchor(
                    m.data,
                    int(m.info.width),
                    int(m.info.height),
                    float(m.info.resolution),
                    (float(m.info.origin.position.x), float(m.info.origin.position.y)),
                    (rx, ry),
                    trail_xy=trail_snap,
                    visited_targets=vt_snap,
                )
                if esc is not None:
                    anchor = esc[0]
            if anchor is None and trail_snap:
                for bx, by in reversed(trail_snap):
                    if math.hypot(bx - rx, by - ry) >= 1.5:
                        anchor = (round(bx, 2), round(by, 2))
                        break
            if anchor is not None:
                with self._lock:
                    self._escape_anchor_xy = anchor
                    self._escape_until_mono = now_mono + MAP_ESCAPE_MAX_SEC
                self._latched_turn_dir = 0.0
                self._latched_uturn = False
                if need_reverse:
                    self._backtrack_until_mono = max(self._backtrack_until_mono, now_mono + 0.8)
                self._log_explorer_event({
                    "event_type": "MAP_ESCAPE_START",
                    "reason": reason,
                    "from_xy": [round(rx, 2), round(ry, 2)],
                    "anchor_xy": [round(anchor[0], 2), round(anchor[1], 2)],
                })
                self._log_state_line(
                    f"{time.strftime('%H:%M:%S')} | EVENT=MAP_ESCAPE_START | trigger={reason} | "
                    f"from=({rx:+.2f},{ry:+.2f}) -> anchor=({anchor[0]:+.2f},{anchor[1]:+.2f})"
                )
                self.get_logger().warning(
                    f"[EXPLORE/ESCAPE] Triggered ({reason}) near ({rx:+.1f}, {ry:+.1f}) — routing via live map to open anchor ({anchor[0]:+.1f}, {anchor[1]:+.1f})!"
                )
            return anchor

        def _trigger_auto_save_if_configured(self) -> None:
            map_name = str(args.auto_save_map or "").strip()
            if not map_name or args.dry_run or self._auto_save_started:
                return
            self._auto_save_started = True
            save_sh = REPO_ROOT / "scripts" / "save_go2_map.sh"
            if not save_sh.exists():
                self.get_logger().warning(f"[EXPLORE] --auto-save-map requested but {save_sh} not found.")
                return

            def _run_save() -> None:
                self.get_logger().info(f"[EXPLORE] Auto-saving finished map & run archive as '{map_name}'...")
                try:
                    proc = subprocess.run(
                        ["bash", str(save_sh), map_name],
                        cwd=str(REPO_ROOT),
                        capture_output=True,
                        text=True,
                        timeout=45.0,
                    )
                    if proc.returncode == 0:
                        self.get_logger().info(f"[EXPLORE] Auto-save '{map_name}' completed cleanly!")
                    else:
                        self.get_logger().warning(f"[EXPLORE] Auto-save exited with code {proc.returncode}: {proc.stderr[-200:]}")
                except Exception as exc:
                    self.get_logger().warning(f"[EXPLORE] Auto-save failed: {exc}")

            threading.Thread(target=_run_save, daemon=True).start()

        def _get_robot_pose(self) -> Tuple[float, float, float]:
            try:
                tf = self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
                t = tf.transform.translation
                q = tf.transform.rotation
                return float(t.x), float(t.y), _yaw_from_quat(q.x, q.y, q.z, q.w)
            except Exception:
                with self._lock:
                    return self._odom_pose

        def _request_vlm_scan(self, now_mono: float) -> None:
            with self._lock:
                self._await_seq_target = self._vlm_seq
            self._state = "AWAIT_VLM"
            self._await_start_mono = now_mono
            self._scan_requested = True
            msg = String()
            msg.data = "__EXPLORE_SCAN__"
            self.pub_vlm_cmd.publish(msg)

        def _frontier_tick(self) -> None:
            now_mono = time.monotonic()
            pose = self._get_robot_pose()
            with self._lock:
                s_xy = self._start_xy
                max_d_s = self._max_dist_from_start
                loop_ret_now = self._loop_return_active
                loop_cls_now = self._loop_closed
            if should_close_loop_return(loop_ret_now, loop_cls_now, (pose[0], pose[1]), s_xy):
                with self._lock:
                    self._loop_closed = True
                self._log_explorer_event({"event_type": "LOOP_RETURN", "reason": "LOOP_RETURN", "reach_m": round(max_d_s, 2)})
                self._log_explorer_event({"event_type": "DONE", "reason": "DONE", "reach_m": round(max_d_s, 2)})
                self._publish_twist(0.0, 0.0)
                return
            rx, ry, _ = pose
            with self._lock:
                m = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                visited = set(self._visited_bins)
                vlm_scene = dict(self._vlm_scene) if self._vlm_scene else None
                if self._start_xy is None:
                    self._start_xy = (rx, ry)
                d_start = math.hypot(rx - self._start_xy[0], ry - self._start_xy[1])
                if d_start > self._max_dist_from_start:
                    if (d_start - self._max_dist_from_start) >= 0.25:
                        self._last_reach_progress_mono = now_mono
                        self._no_frontier_since_mono = None
                    self._max_dist_from_start = d_start
                self._visited_bins.add((int(math.floor(rx)), int(math.floor(ry))))
                vbin = (int(math.floor(rx)), int(math.floor(ry)))
                self._visit_counts[vbin] = self._visit_counts.get(vbin, 0) + 1
                visit_counts = dict(self._visit_counts)

                # Stamp a new visited coverage target (T1, T2, ...) every 2.5m of newly discovered space
                if all(math.hypot(rx - float(t["x"]), ry - float(t["y"])) >= 2.5 for t in self._visited_targets):
                    tid = len(self._visited_targets) + 1
                    self._last_new_target_mono = now_mono
                    self._visited_targets.append({
                        "id": tid,
                        "x": round(rx, 2),
                        "y": round(ry, 2),
                        "yaw": round(pose[2], 3),
                        "timestamp": round(time.time(), 2),
                    })
                    self.get_logger().info(f"[EXPLORE] Marked visited target T{tid} at ({rx:+.2f}, {ry:+.2f}) — Pass-1 will push into uncovered areas.")
                    self._save_explore_targets()

                # Record clean arrival breadcrumbs every 0.45m for exact reverse backtracking when blocked
                if not self._trail_xy or math.hypot(rx - self._trail_xy[-1][0], ry - self._trail_xy[-1][1]) >= 0.45:
                    self._trail_xy.append((rx, ry))

                # Anti-looping detector: if trapped inside a <1.8m patch for >=22s, backtrack out to seek fresh space!
                self._recent_poses.append((now_mono, rx, ry))
                while self._recent_poses and (now_mono - self._recent_poses[0][0]) > 26.0:
                    self._recent_poses.popleft()
                if (
                    len(self._recent_poses) >= 22
                    and (now_mono - self._last_loop_escape_mono) >= 22.0
                    and not self._recovery_phase
                    and now_mono >= self._backtrack_until_mono
                ):
                    xs_r = [p[1] for p in self._recent_poses]
                    ys_r = [p[2] for p in self._recent_poses]
                    span_m = math.hypot(max(xs_r) - min(xs_r), max(ys_r) - min(ys_r))
                    sec_now = smooth_lidar_sectors(list(self._sector_hist))
                    front_now = _sector_val(sec_now, "front", 0.0)
                    # Only backtrack on loop if NOT already lined up with an open hallway (>= 1.8m ahead)
                    # AND NOT during LOOP_RETURN (where BFS routes home safely forward without backing into walls!)
                    rear_now = _sector_val(sec_now, "rear", 0.0)
                    if span_m < 1.8 and front_now < 1.8 and rear_now >= 0.80 and not self._loop_return_active:
                        self._last_loop_escape_mono = now_mono
                        self._backtrack_until_mono = now_mono + 1.1
                        self._latched_turn_dir = 0.0
                        self._latched_uturn = False
                        self.get_logger().warning(
                            f"[EXPLORE] Loop detected (stayed within {span_m:.2f}m for 22s) — backtracking out safely (rear={rear_now:.2f}m)!"
                        )

                # Revoke active open door immediately if VLM later updated it to closed (or spotted closed door ahead on lidar_doorway)
                if self._active_open_door is not None and vlm_scene is not None:
                    known_ids = {int(d["id"]) for d in (vlm_scene.get("known_open_doors") or []) if "id" in d}
                    aid = self._active_open_door.get("door_id")
                    vlm_chk = extract_vlm_guidance(vlm_scene, now_unix=time.time())
                    if aid is not None and int(aid) not in known_ids:
                        self.get_logger().info(
                            f"[EXPLORE] Door #{aid} is now CLOSED in VLM map — cancelling doorway entry."
                        )
                        if self._explore_strategy == "two_phase" and self._active_open_door.get("queue_id") is not None:
                            ev = self._deferred_doors.mark_failed(int(self._active_open_door["queue_id"]), "reclassified_closed")
                            if ev is not None:
                                self._log_explorer_event(ev)
                        self._entered_door_xys.append(self._active_open_door["door_xy"])
                        self._active_open_door = None
                    elif self._active_open_door.get("source") == "lidar_doorway" and (
                        vlm_chk["hazard_stop"]
                        or vlm_chk["furniture_blocking"]
                        or vlm_chk.get("glass_door_ahead")
                        or (vlm_chk["closed_door_ahead"] and _sector_val(smooth_lidar_sectors(list(self._sector_hist)), "front", 0.0) < 2.0)
                    ):
                        self.get_logger().info(
                            f"[EXPLORE] VLM verified LiDAR doorway at {self._active_open_door['door_xy']} is CLOSED/BLOCKED — skipping!"
                        )
                        self._entered_door_xys.append(self._active_open_door["door_xy"])
                        self._active_open_door = None
                    elif (
                        self._active_open_door.get("source") == "lidar_doorway"
                        and not self._active_door_marked
                        and vlm_chk["open_door_bearing_rad"] is not None
                    ):
                        # Strict VLM + LiDAR mutual agreement: ONLY acknowledge/mark DOOR: OPEN when BOTH
                        # LiDAR detected the wall-gap doorway AND VLM explicitly sees an OPEN door aligned with it!
                        door_b_now = _wrap_pi(
                            math.atan2(self._active_open_door["door_xy"][1] - ry, self._active_open_door["door_xy"][0] - rx) - pose[2]
                        )
                        if abs(door_b_now) <= 0.50 and abs(_wrap_pi(float(vlm_chk["open_door_bearing_rad"]) - door_b_now)) <= 0.45:
                            self._active_door_marked = True
                            m_msg = String()
                            m_msg.data = json.dumps({
                                "command": "__MARK_OPEN_DOOR__",
                                "door_xy": list(self._active_open_door["door_xy"]),
                                "approach_xy": [round(rx, 3), round(ry, 3)],
                            })
                            self.pub_vlm_cmd.publish(m_msg)

                # Check if we finished passing through our active open door (or timed out)
                if self._active_open_door is not None:
                    tx, ty = self._active_open_door["target_xy"]
                    dist_to_target = math.hypot(rx - tx, ry - ty)
                    if dist_to_target <= 0.65:
                        if self._explore_strategy == "two_phase" and self._active_open_door.get("queue_id") is not None:
                            ev = self._deferred_doors.mark_entered(int(self._active_open_door["queue_id"]))
                            if ev is not None:
                                self._log_explorer_event(ev)
                            self._active_door_room_start_mono = now_mono
                            self._excursion_leash = ExcursionLeash(self._active_open_door["door_xy"], now_mono)
                            self._log_explorer_event({
                                "event_type": "DOOR_ENTER",
                                "reason": "DOOR_ENTER",
                                "door_xy": [round(float(self._active_open_door["door_xy"][0]), 2), round(float(self._active_open_door["door_xy"][1]), 2)],
                            })
                        self._entered_door_xys.append(self._active_open_door["door_xy"])
                        self.get_logger().info(
                            f"[EXPLORE] Completed open door entry at ({self._active_open_door['door_xy'][0]:+.1f}, "
                            f"{self._active_open_door['door_xy'][1]:+.1f}) — continuing office mapping!"
                        )
                        self._active_open_door = None
                    elif (now_mono - self._active_door_start_mono) > 35.0:
                        if self._explore_strategy == "two_phase" and self._active_open_door.get("queue_id") is not None:
                            _, ev = self._deferred_doors.record_attempt_failure(
                                int(self._active_open_door["queue_id"]), "approach_timeout", now_mono
                            )
                            if ev is not None:
                                self._log_explorer_event(ev)
                        # Do NOT permanently blacklist an uncrossed doorway — defer 30s so Go2 retries from a cleaner angle!
                        self._skipped_doors.append((self._active_open_door["door_xy"], now_mono + 30.0))
                        self.get_logger().info(
                            f"[EXPLORE] Deferred doorway at ({self._active_open_door['door_xy'][0]:+.1f}, "
                            f"{self._active_open_door['door_xy'][1]:+.1f}) for 30s — will retry from another angle!"
                        )
                        self._active_open_door = None

                # Prune expired temporary doorway cooldowns
                self._skipped_doors = [(xy, until) for xy, until in self._skipped_doors if until > now_mono]
                blocked_door_xys = list(self._entered_door_xys) + [xy for xy, _ in self._skipped_doors]

                # Continuous 2D horizontal-slab LiDAR opening detector during SWEEP / navigation
                raw_scan_snap = self._raw_scan
                act_vx_s, act_vyaw_s = self._actual_vel
                if raw_scan_snap is not None:
                    r_list_s, amin_s, ainc_s, rmin_s, rmax_s = raw_scan_snap
                    new_openings = self._opening_tracker.process_scan(
                        r_list_s, amin_s, ainc_s, pose,
                        vx=act_vx_s, vyaw=act_vyaw_s, range_min=rmin_s, range_max=rmax_s,
                    )
                    for op in new_openings:
                        op_nyaw = float(op["normal_yaw"])
                        if m is not None:
                            op_nyaw = estimate_door_normal_yaw(
                                op["center_xy"],
                                (rx, ry),
                                m.data,
                                int(m.info.width),
                                int(m.info.height),
                                float(m.info.resolution),
                                (float(m.info.origin.position.x), float(m.info.origin.position.y)),
                            )
                        job, is_new = self._door_jobs.upsert_candidate(op["center_xy"], op_nyaw, op["width_m"])
                        if is_new:
                            self._log_explorer_event({
                                "event_type": "DOOR_CANDIDATE",
                                "reason": "DOOR_CANDIDATE",
                                "job_id": job["job_id"],
                                "center_xy": list(job["center_xy"]),
                                "width_m": job["width_m"],
                            })

                if self._explore_strategy == "two_phase" and not self._loop_return_active and not self._pass2_queue:
                    # Two-phase mode: queue every confirmed open door during MACRO_EXPLORE (and newly spotted ones in GAP_EXPLOIT)
                    self._enqueue_visible_open_doors(vlm_scene, pose, m)
                elif not args.door_classify_only:
                    # Legacy mode: enter confirmed open doors immediately (Commits 1 & 2 remain fully active)
                    vlm_confirmed_door = pick_unvisited_open_door(vlm_scene, pose, blocked_door_xys)
                    if (
                        vlm_confirmed_door is not None
                        and self._active_open_door is not None
                        and self._active_open_door.get("source") == "lidar_doorway"
                    ):
                        self.get_logger().info(
                            f"[EXPLORE] Switching from unverified wall-gap to VLM+LiDAR OPEN door at ({vlm_confirmed_door['door_xy'][0]:+.1f}, {vlm_confirmed_door['door_xy'][1]:+.1f})!"
                        )
                        self._active_open_door = vlm_confirmed_door
                        self._active_door_start_mono = now_mono
                        self._active_door_marked = True
                        self._door_avoid_hits = 0

                    if self._active_open_door is None and not self._loop_return_active and not self._pass2_queue:
                        cand_door = vlm_confirmed_door
                        if cand_door is not None:
                            self._active_open_door = cand_door
                            self._active_door_start_mono = now_mono
                            self._active_door_marked = True
                            self._door_avoid_hits = 0
                            self.get_logger().info(
                                f"[EXPLORE] Spotted VLM+LiDAR OPEN doorway at ({cand_door['door_xy'][0]:+.1f}, "
                                f"{cand_door['door_xy'][1]:+.1f}) — turning to inspect & squeeze in!"
                            )

                visited_target_xys = [(float(t["x"]), float(t["y"])) for t in self._visited_targets]

            # 2nd-Pass refinement mode: revisit saved Pass-1 targets T1..Tk in sequence!
            if self._pass2_queue:
                with self._lock:
                    cur_t = self._pass2_queue[0]
                    tx, ty = float(cur_t["x"]), float(cur_t["y"])
                    if math.hypot(rx - tx, ry - ty) <= 1.4:
                        done_t = self._pass2_queue.pop(0)
                        self.get_logger().info(
                            f"[EXPLORE][PASS-2] Reached refinement target T{done_t.get('id')} ({tx:+.1f}, {ty:+.1f}); "
                            f"{len(self._pass2_queue)} remaining."
                        )
                    if self._pass2_queue:
                        nxt = self._pass2_queue[0]
                        nx, ny = float(nxt["x"]), float(nxt["y"])
                        self._frontier_xy = (nx, ny)
                        self._frontier_bearing = _wrap_pi(math.atan2(ny - ry, nx - rx) - pose[2])
                        self._no_frontier_since_mono = None
                self._publish_explore_markers(pose)
                return

            if m is None:
                self._publish_explore_markers(pose)
                return

            # Prune expired skipped frontiers & escalating blacklist, break local dwell (>15s in same 2.0m spot)
            m_grid_arr = np.asarray(m.data, dtype=np.int16).reshape((int(m.info.height), int(m.info.width))) if len(m.data) >= int(m.info.width) * int(m.info.height) else None
            m_origin = (float(m.info.origin.position.x), float(m.info.origin.position.y))
            with self._lock:
                self._skipped_frontiers = [(xy, until) for xy, until in self._skipped_frontiers if until > now_mono]
                self._frontier_blacklist.prune(
                    now_mono, m_grid_arr, int(m.info.width), int(m.info.height), float(m.info.resolution), m_origin
                )
                in_existing_t = any(math.hypot(rx - vx_t, ry - vy_t) < 2.2 for vx_t, vy_t in visited_target_xys)
                dwell_rad = 1.8 if in_existing_t else 2.0
                dwell_lim = 18.0 if in_existing_t else 22.0
                dwell_triggered = False
                # Never accumulate dwell time while intentionally paused for VLM, door verify, active escape, or LOOP_RETURN!
                dwell_paused = (
                    self._state == "AWAIT_VLM"
                    or self._door_verify.phase != "IDLE"
                    or self._escape_anchor_xy is not None
                    or self._loop_return_active
                )
                if dwell_paused or self._dwell_anchor_xy is None or math.hypot(rx - self._dwell_anchor_xy[0], ry - self._dwell_anchor_xy[1]) > dwell_rad:
                    self._dwell_anchor_xy = (rx, ry)
                    self._dwell_since_mono = now_mono
                elif (now_mono - self._dwell_since_mono) >= dwell_lim:
                    occ_f = _patch_occ_fraction(m_grid_arr, int(m.info.width), int(m.info.height), float(m.info.resolution), m_origin, (rx, ry))
                    self._frontier_blacklist.record_failure((rx, ry), now_mono, occ_f)
                    if self._frontier_xy is not None:
                        occ_ff = _patch_occ_fraction(m_grid_arr, int(m.info.width), int(m.info.height), float(m.info.resolution), m_origin, self._frontier_xy)
                        self._frontier_blacklist.record_failure(self._frontier_xy, now_mono, occ_ff)
                    self._dwell_anchor_xy = (rx, ry)
                    self._dwell_since_mono = now_mono
                    dwell_triggered = True
                skipped_f_xys = [xy for xy, _ in self._skipped_frontiers]
            if dwell_triggered:
                self._trigger_map_escape(pose, m, now_mono, reason=f"dwell_{dwell_lim:.0f}s")
                with self._lock:
                    skipped_f_xys = [xy for xy, _ in self._skipped_frontiers]

            # Frontier target commitment (hysteresis): keep pursuing locked EXPLORE GOAL through brief chair avoidances!
            keep_locked = False
            with self._lock:
                cur_goal_xy = self._frontier_xy
                pref_ll_b = self._preferred_lidar_bearing
                if self._frontier_xy is not None:
                    d_now_f = math.hypot(self._frontier_xy[0] - rx, self._frontier_xy[1] - ry)
                    if d_now_f <= self._frontier_best_dist_m - 0.60:
                        self._frontier_best_dist_m = d_now_f
                        self._frontier_avoid_hits = 0
                if self._frontier_xy is not None and self._frontier_avoid_hits >= FRONTIER_AVOID_BLACKLIST_HITS:
                    occ_ff = _patch_occ_fraction(m_grid_arr, int(m.info.width), int(m.info.height), float(m.info.resolution), m_origin, self._frontier_xy)
                    fc = self._frontier_blacklist.record_failure(self._frontier_xy, now_mono, occ_ff)
                    self._skipped_frontiers.append((self._frontier_xy, now_mono + (30.0 if fc == 1 else 90.0)))
                    skipped_f_xys.append(self._frontier_xy)
                    self.get_logger().info(
                        f"[EXPLORE] Blacklisted obstructed frontier {self._frontier_xy} (fail#{fc}) — picking reachable corridor!"
                    )
                    self._frontier_xy = None
                    self._frontier_avoid_hits = 0
                    self._frontier_best_dist_m = 999.0
                elif self._frontier_xy is not None:
                    fx, fy = self._frontier_xy
                    d_lock = math.hypot(fx - rx, fy - ry)
                    age_lock = now_mono - self._frontier_locked_mono
                    already_covered = any(math.hypot(fx - vx, fy - vy) < 2.6 for vx, vy in visited_target_xys)
                    if d_lock > 1.8 and age_lock < 25.0 and not already_covered:
                        wp = compute_grid_bfs_next_waypoint(
                            m.data, int(m.info.width), int(m.info.height), float(m.info.resolution),
                            m_origin, (rx, ry), (fx, fy), obstacle_clearance_m=GO2_INFLATE_RADIUS_M,
                        )
                        if wp is not None:
                            self._frontier_bearing = _wrap_pi(math.atan2(wp[1] - ry, wp[0] - rx) - pose[2])
                            keep_locked = True
                        else:
                            # Never straight-line fall back when BFS finds no path!
                            occ_ff = _patch_occ_fraction(m_grid_arr, int(m.info.width), int(m.info.height), float(m.info.resolution), m_origin, (fx, fy))
                            self._frontier_blacklist.record_failure((fx, fy), now_mono, occ_ff)
                            self._frontier_xy = None
                            self._frontier_bearing = None
                            self._frontier_best_dist_m = 999.0

            if not keep_locked:
                res = find_best_frontier_bearing(
                    m.data,
                    int(m.info.width),
                    int(m.info.height),
                    float(m.info.resolution),
                    m_origin,
                    pose,
                    visited_bins=visit_counts,
                    visited_targets=visited_target_xys,
                    skipped_frontiers=skipped_f_xys,
                    blacklist=self._frontier_blacklist,
                    now_mono=now_mono,
                    current_goal_xy=cur_goal_xy,
                    return_waypoint=True,
                    preferred_lidar_bearing_rad=pref_ll_b,
                )
                wp_res: Optional[Tuple[float, float]] = res[3] if (res is not None and len(res) >= 4) else None
                with self._lock:
                    if res is None or wp_res is None:
                        self._frontier_bearing = None
                        self._frontier_xy = None
                        actively_advancing = (
                            (now_mono - self._last_reach_progress_mono) < 10.0
                            or self._last_logged_reason in ("VLM_CORRIDOR_CRUISE", "LONG_LIDAR_EXPLORE")
                        )
                        if actively_advancing:
                            self._no_frontier_since_mono = None
                        elif self._no_frontier_since_mono is None:
                            self._no_frontier_since_mono = now_mono
                            self._log_explorer_event({"event_type": "NO_FRONTIER", "reason": "NO_FRONTIER", "reach_m": round(self._max_dist_from_start, 2)})
                        if (
                            self._explore_strategy != "two_phase"
                            and not self._loop_return_active
                            and not self._loop_closed
                            and self._active_open_door is None
                            and self._max_dist_from_start >= args.loop_return_dist
                            and self._no_frontier_since_mono is not None
                            and (now_mono - self._no_frontier_since_mono) >= 10.0
                        ):
                            self._loop_return_active = True
                            self.get_logger().info(
                                f"[EXPLORE] All reachable frontiers & open doors mapped (reach {self._max_dist_from_start:.1f}m) "
                                "— returning to start via wall-free BFS path!"
                            )
                    else:
                        self._frontier_xy = (res[0], res[1])
                        self._frontier_bearing = _wrap_pi(math.atan2(wp_res[1] - ry, wp_res[0] - rx) - pose[2])
                        self._frontier_locked_mono = now_mono
                        self._frontier_best_dist_m = math.hypot(res[0] - rx, res[1] - ry)
                        self._frontier_avoid_hits = 0
                        self._no_frontier_since_mono = None

            # Two-phase state machine update & GAP_EXPLOIT dynamic BFS door pop
            if self._explore_strategy == "two_phase" and not self._pass2_queue:
                est_ret = self._update_explore_phase(pose, m, now_mono)
                with self._lock:
                    cur_phase = self._explore_phase
                    need_pop = (cur_phase == "GAP_EXPLOIT") and (self._active_open_door is None) and (not args.door_classify_only)
                    room_start = self._active_door_room_start_mono
                    has_frontier_now = self._frontier_xy is not None
                    leash = self._excursion_leash
                    soc_now = self._battery_soc_pct
                if leash is not None:
                    leash.update_pose((rx, ry))
                    rem_g = max(0.0, args.max_duration_sec - (now_mono - self._start_mono))
                    hit_why = leash.check_budget(now_mono, rem_global_sec=rem_g, est_return_sec=est_ret, battery_soc_pct=soc_now)
                    if hit_why is not None:
                        self._log_explorer_event({"event_type": "EXCURSION_BUDGET_HIT", "reason": "EXCURSION_BUDGET_HIT", "budget": hit_why})
                        self._log_explorer_event({"event_type": "ROOM_DONE", "reason": "ROOM_DONE", "door_xy": list(leash.door_xy)})
                        self.get_logger().info(f"[EXPLORE/LEASH] Excursion budget hit ({hit_why}) — returning through door!")
                        with self._lock:
                            self._active_door_room_start_mono = None
                            self._excursion_leash = None
                        room_start = None
                if need_pop and room_start is not None:
                    rem_time = max(0.0, args.max_duration_sec - (now_mono - self._start_mono))
                    per_door_cap = effective_per_door_cap_sec(rem_time, est_ret)
                    if (now_mono - room_start) >= per_door_cap or not has_frontier_now:
                        self._log_explorer_event({"event_type": "ROOM_DONE", "reason": "ROOM_DONE"})
                        with self._lock:
                            self._active_door_room_start_mono = None
                            self._excursion_leash = None
                        room_start = None
                if need_pop and room_start is None:
                    known_open_ids: Optional[Set[int]] = None
                    known_closed_xys: List[Tuple[float, float]] = []
                    if isinstance(vlm_scene, dict):
                        if "known_open_doors" in vlm_scene:
                            known_open_ids = {int(d["id"]) for d in (vlm_scene.get("known_open_doors") or []) if "id" in d}
                        for obj in vlm_scene.get("projected_objects") or []:
                            if str(obj.get("label", "")).lower() in ("door", "glass_door") and str(obj.get("state", "")).lower() == "closed" and obj.get("map_xy"):
                                known_closed_xys.append((float(obj["map_xy"][0]), float(obj["map_xy"][1])))

                    def _bfs_cost(start_xy_arg: Tuple[float, float], goal_xy_arg: Tuple[float, float]) -> Optional[float]:
                        if m is None:
                            return None
                        return compute_grid_bfs_path_length(
                            m.data,
                            int(m.info.width),
                            int(m.info.height),
                            float(m.info.resolution),
                            (float(m.info.origin.position.x), float(m.info.origin.position.y)),
                            start_xy_arg,
                            goal_xy_arg,
                        )

                    popped, pop_events = self._deferred_doors.pop_next(
                        (rx, ry),
                        now_mono,
                        known_open_ids=known_open_ids,
                        known_closed_xys=known_closed_xys,
                        path_cost_fn=_bfs_cost,
                    )
                    for ev in pop_events:
                        self._log_explorer_event(ev)
                    if popped is not None:
                        with self._lock:
                            self._active_open_door = popped
                            self._active_door_start_mono = now_mono
                            self._active_door_marked = True
                            self._door_avoid_hits = 0
                            self._active_door_approach_blocked_ticks = 0
                        self.get_logger().info(
                            f"[EXPLORE/EXPLOIT] Popped GAP #{popped['queue_id']} at "
                            f"({popped['door_xy'][0]:+.1f}, {popped['door_xy'][1]:+.1f}) — approaching & entering!"
                        )
            self._publish_explore_markers(pose)

        def _save_explore_targets(self) -> None:
            try:
                self._targets_yaml_path.parent.mkdir(parents=True, exist_ok=True)
                self._targets_yaml_path.write_text(
                    yaml.safe_dump({"targets": list(self._visited_targets)}, sort_keys=False),
                    encoding="utf-8",
                )
            except Exception:
                pass

        def _publish_explore_markers(self, pose: Tuple[float, float, float]) -> None:
            sub_exp = self.pub_explore_markers.get_subscription_count() > 0
            sub_fox = self.pub_foxglove_markers.get_subscription_count() > 0
            if not sub_exp and not sub_fox:
                return
            now = self.get_clock().now().to_msg()
            arr = MarkerArray()
            with self._lock:
                v_targets = list(self._visited_targets)
                active_door = dict(self._active_open_door) if self._active_open_door else None
                f_xy = self._frontier_xy
                pass2_n = len(self._pass2_queue)
                state_lbl = self._last_logged_reason or self._state
                cur_phase = self._explore_phase
                queued_doors = list(self._deferred_doors.queued_entries()) if self._explore_strategy == "two_phase" else []

            # 1. Visited Pass-1 covered regions (translucent 2.4m cyan discs + bold T1, T2, ... labels)
            for t in v_targets:
                tid = int(t["id"])
                tx, ty = float(t["x"]), float(t["y"])
                disc = Marker()
                disc.header.stamp = now
                disc.header.frame_id = "map"
                disc.ns = "explore_visited_regions"
                disc.id = tid
                disc.type = Marker.CYLINDER
                disc.action = Marker.ADD
                disc.pose.position.x, disc.pose.position.y, disc.pose.position.z = tx, ty, 0.02
                disc.pose.orientation.w = 1.0
                disc.scale.x, disc.scale.y, disc.scale.z = 2.40, 2.40, 0.02
                disc.color.r, disc.color.g, disc.color.b, disc.color.a = 0.15, 0.78, 1.0, 0.22
                arr.markers.append(disc)

                lbl = Marker()
                lbl.header.stamp = now
                lbl.header.frame_id = "map"
                lbl.ns = "explore_visited_labels"
                lbl.id = tid
                lbl.type = Marker.TEXT_VIEW_FACING
                lbl.action = Marker.ADD
                lbl.pose.position.x, lbl.pose.position.y, lbl.pose.position.z = tx, ty, 0.65
                lbl.pose.orientation.w = 1.0
                lbl.scale.z = 0.28
                lbl.color.r, lbl.color.g, lbl.color.b, lbl.color.a = 0.55, 0.96, 1.0, 1.0
                lbl.text = f"T{tid}"
                arr.markers.append(lbl)

            # 2. Active exploration target beacon + guidance line from Go2 (so Foxglove shows WHY Go2 is turning!)
            goal_xy = active_door["target_xy"] if active_door is not None else f_xy
            goal_kind = (
                "OPEN DOOR"
                if active_door is not None
                else ("PASS-2 TARGET" if pass2_n > 0 else "EXPLORE GOAL")
            )
            if goal_xy is not None:
                gx, gy = float(goal_xy[0]), float(goal_xy[1])
                beacon = Marker()
                beacon.header.stamp = now
                beacon.header.frame_id = "map"
                beacon.ns = "explore_active_goal"
                beacon.id = 1
                beacon.type = Marker.CYLINDER
                beacon.action = Marker.ADD
                beacon.pose.position.x, beacon.pose.position.y, beacon.pose.position.z = gx, gy, 0.35
                beacon.pose.orientation.w = 1.0
                beacon.scale.x, beacon.scale.y, beacon.scale.z = 0.42, 0.42, 0.70
                if active_door is not None:
                    beacon.color.r, beacon.color.g, beacon.color.b, beacon.color.a = 0.15, 1.0, 0.35, 0.85
                else:
                    beacon.color.r, beacon.color.g, beacon.color.b, beacon.color.a = 1.0, 0.82, 0.12, 0.85
                arr.markers.append(beacon)

                line = Marker()
                line.header.stamp = now
                line.header.frame_id = "map"
                line.ns = "explore_active_goal"
                line.id = 2
                line.type = Marker.LINE_STRIP
                line.action = Marker.ADD
                line.pose.orientation.w = 1.0
                line.scale.x = 0.04
                line.color.r, line.color.g, line.color.b, line.color.a = beacon.color.r, beacon.color.g, beacon.color.b, 0.85
                line.points = [Point(x=float(pose[0]), y=float(pose[1]), z=0.35), Point(x=gx, y=gy, z=0.35)]
                arr.markers.append(line)

                gtxt = Marker()
                gtxt.header.stamp = now
                gtxt.header.frame_id = "map"
                gtxt.ns = "explore_active_goal"
                gtxt.id = 3
                gtxt.type = Marker.TEXT_VIEW_FACING
                gtxt.action = Marker.ADD
                gtxt.pose.position.x, gtxt.pose.position.y, gtxt.pose.position.z = gx, gy, 0.95
                gtxt.pose.orientation.w = 1.0
                gtxt.scale.z = 0.24
                gtxt.color.r, gtxt.color.g, gtxt.color.b, gtxt.color.a = 1.0, 0.95, 0.40, 1.0
                gtxt.text = f"{goal_kind} ({gx:+.1f},{gy:+.1f})"
                arr.markers.append(gtxt)

            # 3. Deferred GAP #n markers in Foxglove (violet #a855f7, distinct from green/red doors & cyan T-discs)
            cur_qids: Set[int] = set()
            for qd in queued_doors:
                qid = int(qd["queue_id"])
                cur_qids.add(qid)
                qx, qy = float(qd["door_xy"][0]), float(qd["door_xy"][1])
                q_cyl = Marker()
                q_cyl.header.stamp = now
                q_cyl.header.frame_id = "map"
                q_cyl.ns = "explore_deferred_doors"
                q_cyl.id = qid * 2
                q_cyl.type = Marker.CYLINDER
                q_cyl.action = Marker.ADD
                q_cyl.pose.position.x, q_cyl.pose.position.y, q_cyl.pose.position.z = qx, qy, 0.28
                q_cyl.pose.orientation.w = 1.0
                q_cyl.scale.x, q_cyl.scale.y, q_cyl.scale.z = 0.45, 0.45, 0.56
                q_cyl.color.r, q_cyl.color.g, q_cyl.color.b, q_cyl.color.a = 0.66, 0.33, 0.97, 0.80
                arr.markers.append(q_cyl)

                q_txt = Marker()
                q_txt.header.stamp = now
                q_txt.header.frame_id = "map"
                q_txt.ns = "explore_deferred_doors"
                q_txt.id = qid * 2 + 1
                q_txt.type = Marker.TEXT_VIEW_FACING
                q_txt.action = Marker.ADD
                q_txt.pose.position.x, q_txt.pose.position.y, q_txt.pose.position.z = qx, qy, 0.88
                q_txt.pose.orientation.w = 1.0
                q_txt.scale.z = 0.24
                q_txt.color.r, q_txt.color.g, q_txt.color.b, q_txt.color.a = 0.85, 0.65, 1.0, 1.0
                q_txt.text = f"GAP #{qid}"
                arr.markers.append(q_txt)

            for stale_qid in sorted(self._prev_deferred_marker_ids - cur_qids):
                for mid in (stale_qid * 2, stale_qid * 2 + 1):
                    dm = Marker()
                    dm.header.stamp = now
                    dm.header.frame_id = "map"
                    dm.ns = "explore_deferred_doors"
                    dm.id = mid
                    dm.action = Marker.DELETE
                    arr.markers.append(dm)
            self._prev_deferred_marker_ids = cur_qids

            # 4. Live explorer state badge floating above Go2 (+ orange ESCAPE beacon when active)
            with self._lock:
                esc_anchor_m = self._escape_anchor_xy
            esc_m = Marker()
            esc_m.header.stamp = now
            esc_m.header.frame_id = "map"
            esc_m.ns = "explore_escape"
            esc_m.id = 1
            if esc_anchor_m is not None:
                esc_m.type = Marker.CYLINDER
                esc_m.action = Marker.ADD
                esc_m.pose.position.x, esc_m.pose.position.y, esc_m.pose.position.z = float(esc_anchor_m[0]), float(esc_anchor_m[1]), 0.35
                esc_m.pose.orientation.w = 1.0
                esc_m.scale.x, esc_m.scale.y, esc_m.scale.z = 0.45, 0.45, 0.70
                esc_m.color.r, esc_m.color.g, esc_m.color.b, esc_m.color.a = 1.0, 0.48, 0.0, 0.90
            else:
                esc_m.action = Marker.DELETE
            arr.markers.append(esc_m)

            phase_prefix = ""
            if self._explore_strategy == "two_phase":
                phase_tag = {"MACRO_EXPLORE": "MACRO", "GAP_EXPLOIT": "EXPLOIT", "LOOP_RETURN": "RETURN"}.get(cur_phase, cur_phase)
                phase_prefix = f"[{phase_tag}] "
            st_m = Marker()
            st_m.header.stamp = now
            st_m.header.frame_id = "map"
            st_m.ns = "explore_state"
            st_m.id = 1
            st_m.type = Marker.TEXT_VIEW_FACING
            st_m.action = Marker.ADD
            st_m.pose.position.x, st_m.pose.position.y, st_m.pose.position.z = float(pose[0]), float(pose[1]), 0.95
            st_m.pose.orientation.w = 1.0
            st_m.scale.z = 0.20
            st_m.color.r, st_m.color.g, st_m.color.b, st_m.color.a = 1.0, 1.0, 1.0, 0.95
            st_m.text = f"{phase_prefix}[{state_lbl}]"
            arr.markers.append(st_m)
            if sub_exp:
                self.pub_explore_markers.publish(arr)
            if sub_fox:
                self.pub_foxglove_markers.publish(arr)

        def _publish_twist(self, vx: float, vyaw: float) -> None:
            self._last_cmd_vel = (float(vx), float(vyaw))
            tw = Twist()
            if not args.dry_run:
                tw.linear.x = float(vx)
                tw.angular.z = float(vyaw)
            self.pub_cmd.publish(tw)

        def stop_robot(self) -> None:
            tw = Twist()
            for _ in range(5):
                self.pub_cmd.publish(tw)
                time.sleep(0.03)

        def _control_tick(self) -> None:
            now_mono = time.monotonic()
            now_unix = time.time()
            elapsed_total = now_mono - self._start_mono

            if elapsed_total >= args.max_duration_sec or self._loop_closed:
                if not self._done:
                    self._done = True
                    why_done = "global loop closed" if self._loop_closed else f"reached --max-duration-sec ({args.max_duration_sec:.0f}s)"
                    self.get_logger().info(f"[EXPLORE] Finished ({why_done}). Stopping cleanly.")
                    self._publish_twist(0.0, 0.0)
                    self._trigger_auto_save_if_configured()
                else:
                    self._publish_twist(0.0, 0.0)
                return

            if self._explore_strategy != "two_phase":
                if not self._loop_return_active and not self._loop_closed and self._max_dist_from_start >= args.loop_return_dist:
                    if elapsed_total >= 0.80 * args.max_duration_sec:
                        with self._lock:
                            self._loop_return_active = True
                            self._active_open_door = None
                        self.get_logger().info("[EXPLORE] 80% time budget reached — returning to start for global loop closure!")

            with self._lock:
                sectors = smooth_lidar_sectors(list(self._sector_hist))
                raw_scan = self._raw_scan
                scan_valid = self._scan_valid
                scan_age = now_mono - self._last_scan_mono if self._last_scan_mono > 0 else 999.0
                tilt_deg = self._tilt_deg
                act_vx, act_vyaw = self._actual_vel
                vlm_scene = dict(self._vlm_scene) if self._vlm_scene else None
                vlm_seq = self._vlm_seq
                frontier_b = self._frontier_bearing
                frontier_xy = self._frontier_xy
                start_xy = self._start_xy
                active_door = dict(self._active_open_door) if self._active_open_door else None
                loop_ret = self._loop_return_active
                max_reach = self._max_dist_from_start

            if scan_age > 1.5:
                self._publish_twist(0.0, 0.0)
                if (now_mono - self._last_log_mono) > 3.0:
                    self.get_logger().warning("[EXPLORE] Waiting for live /scan LiDAR data...")
                    self._last_log_mono = now_mono
                return

            pose = self._get_robot_pose()
            if should_close_loop_return(self._loop_return_active, self._loop_closed, (pose[0], pose[1]), start_xy):
                with self._lock:
                    self._loop_closed = True
                self._log_explorer_event({"event_type": "LOOP_RETURN", "reason": "LOOP_RETURN", "reach_m": round(self._max_dist_from_start, 2)})
                self._log_explorer_event({"event_type": "DONE", "reason": "DONE", "reach_m": round(self._max_dist_from_start, 2)})
                self._publish_twist(0.0, 0.0)
                return
            if self._explore_strategy == "two_phase":
                with self._lock:
                    m_phase = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                self._update_explore_phase(pose, m_phase, now_mono)
                with self._lock:
                    loop_ret = self._loop_return_active
                    active_door = dict(self._active_open_door) if self._active_open_door else None
            front_m = _sector_val(sectors, "front", 9.9)
            vlm_g = extract_vlm_guidance(vlm_scene, now_unix=now_unix)

            # Proprioceptive stuck/wedged detection (commanding motion for >=2.2s while actual body velocity ~0)
            if not args.dry_run:
                if self._recovery_phase:
                    if now_mono >= self._recovery_until_mono:
                        if self._recovery_phase == "backup":
                            self._recovery_phase = "turn"
                            self._recovery_until_mono = now_mono + 1.4
                        else:
                            self._recovery_phase = ""
                            self._latched_turn_dir = 0.0
                            self._latched_uturn = False
                            if args.vlm_sync:
                                self._request_vlm_scan(now_mono)
                else:
                    cmd_moving = abs(self._last_cmd_vel[0]) >= 0.24 or abs(self._last_cmd_vel[1]) >= 0.45
                    body_stuck = abs(act_vx) < 0.05 and abs(act_vyaw) < 0.10
                    if cmd_moving and body_stuck:
                        if self._stuck_since_mono is None:
                            self._stuck_since_mono = now_mono
                        elif (now_mono - self._stuck_since_mono) >= 2.0:
                            self._stuck_since_mono = None
                            with self._lock:
                                m_esc_s = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                            if self._trigger_map_escape(pose, m_esc_s, now_mono, reason="body_stalled", need_reverse=True) is None:
                                self._recovery_phase = "backup"
                                self._recovery_until_mono = now_mono + 1.2
                            self.get_logger().warning(
                                "[EXPLORE] Body wedged/stalled on obstacle (actual vel ~0) — executing map-guided escape!"
                            )
                    else:
                        self._stuck_since_mono = None

            # Compute doorway bearing (using unified wall-free BFS when >2.2m away so Go2 navigates around corners!)
            open_door_b: Optional[float] = None
            if active_door is not None:
                if active_door.get("needs_vlm_verify"):
                    app_xy = active_door.get("approach_xy") or active_door["door_xy"]
                    tx, ty = float(app_xy[0]), float(app_xy[1])
                else:
                    tx, ty = float(active_door["target_xy"][0]), float(active_door["target_xy"][1])
                if math.hypot(tx - pose[0], ty - pose[1]) > 2.2:
                    with self._lock:
                        m_door = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                    if m_door is not None:
                        d_wp = compute_grid_bfs_next_waypoint(
                            m_door.data, int(m_door.info.width), int(m_door.info.height), float(m_door.info.resolution),
                            (float(m_door.info.origin.position.x), float(m_door.info.origin.position.y)),
                            (pose[0], pose[1]), (tx, ty),
                        )
                        if d_wp is not None:
                            tx, ty = d_wp
                open_door_b = _wrap_pi(math.atan2(ty - pose[1], tx - pose[0]) - pose[2])

            doorway_gap: Optional[Dict[str, Any]] = None
            long_lidar_b: Optional[float] = None
            long_lidar_unexp: bool = False
            if raw_scan is not None and scan_valid:
                r_list, amin, ainc, rmin, rmax = raw_scan
                gap_target_b = open_door_b if open_door_b is not None else (
                    frontier_b if (frontier_b is not None and abs(frontier_b) <= 1.25) else 0.0
                )
                doorway_gap = analyze_doorway_gap_from_scan(
                    r_list,
                    amin,
                    ainc,
                    target_bearing_rad=gap_target_b,
                    range_min=rmin,
                    range_max=rmax,
                )
                # 3-scan median filter on bumper & narrow_front kills 1-frame trotting-paw/floor-bounce ghosts!
                self._bumper_hist.append(float(doorway_gap.get("front_bumper_dist_m", 6.0)))
                self._narrow_hist.append(float(doorway_gap.get("narrow_front_m", 6.0)))
                med_bumper = float(np.median(list(self._bumper_hist)))
                med_narrow = float(np.median(list(self._narrow_hist)))
                doorway_gap["front_bumper_dist_m"] = round(med_bumper, 3)
                doorway_gap["front_bumper_blocked"] = bool(med_bumper < (GO2_NOSE_X_M + GO2_FRONT_BUFFER_M))
                doorway_gap["narrow_front_m"] = round(med_narrow, 3)
                with self._lock:
                    vc_snap = dict(self._visit_counts)
                    vt_ll = [(float(t["x"]), float(t["y"])) for t in self._visited_targets]
                    m_ll = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                ll_min_depth = MACRO_CORRIDOR_MIN_RAY_M if (self._explore_strategy == "two_phase" and self._explore_phase == "MACRO_EXPLORE") else 2.2
                ll_kwargs: Dict[str, Any] = {
                    "robot_xy_yaw": pose,
                    "visit_counts": vc_snap,
                    "visited_targets": vt_ll,
                    "min_deep_depth_m": ll_min_depth,
                    "range_min": rmin,
                    "range_max": rmax,
                }
                if m_ll is not None:
                    ll_kwargs.update({
                        "grid_data": m_ll.data,
                        "width": int(m_ll.info.width),
                        "height": int(m_ll.info.height),
                        "resolution": float(m_ll.info.resolution),
                        "origin_xy": (float(m_ll.info.origin.position.x), float(m_ll.info.origin.position.y)),
                    })
                ll_res = find_longest_clear_lidar_bearing(
                    r_list, amin, ainc, return_unexplored_frac=True, **ll_kwargs
                )
                if ll_res is not None:
                    long_lidar_b = float(ll_res[0])
                    ll_depth = float(ll_res[1])
                    ll_unexp = float(ll_res[2]) if len(ll_res) >= 3 else 0.0
                    long_lidar_unexp = bool(ll_depth >= 3.5 and ll_unexp >= 0.45)
                    with self._lock:
                        self._preferred_lidar_bearing = long_lidar_b if long_lidar_unexp else None
                else:
                    with self._lock:
                        self._preferred_lidar_bearing = None

                # Approach-time LiDAR re-validation for popped GAP_EXPLOIT doors (within 2.0m of approach_xy)
                if (
                    self._explore_strategy == "two_phase"
                    and active_door is not None
                    and active_door.get("queue_id") is not None
                    and open_door_b is not None
                    and abs(open_door_b) <= 0.45
                ):
                    app_xy = active_door.get("approach_xy") or active_door["door_xy"]
                    if math.hypot(pose[0] - float(app_xy[0]), pose[1] - float(app_xy[1])) <= 2.0:
                        if (not doorway_gap.get("gap_found")) and float(doorway_gap.get("narrow_front_m", 6.0)) < 0.90:
                            self._active_door_approach_blocked_ticks += 1
                            if self._active_door_approach_blocked_ticks >= 3:
                                ev = self._deferred_doors.mark_failed(int(active_door["queue_id"]), "lidar_blocked")
                                if ev is not None:
                                    self._log_explorer_event(ev)
                                self.get_logger().info(
                                    f"[EXPLORE/EXPLOIT] GAP #{active_door['queue_id']} blocked on LiDAR approach — skipping!"
                                )
                                with self._lock:
                                    self._active_open_door = None
                                self._door_commit.reset()
                                active_door = None
                                open_door_b = None
                                self._active_door_approach_blocked_ticks = 0
                        else:
                            self._active_door_approach_blocked_ticks = 0

            # Single-tick precedence:
            # 1. Hard Safety Shields -> 2. Geometric Doorway Commit-Box -> 3. Furniture Guard -> 4. Tactical Command
            hard_safety_trig = ""
            if tilt_deg >= 15.0:
                hard_safety_trig = "tilt"
            elif not scan_valid:
                hard_safety_trig = "scan_invalid"
            elif doorway_gap is not None and bool(doorway_gap.get("front_bumper_blocked")):
                hard_safety_trig = "chin_bumper"
            elif vlm_g["hazard_stop"]:
                hard_safety_trig = "vlm_hazard"
            elif vlm_g["person_blocking"]:
                hard_safety_trig = "person"

            if active_door is not None and active_door.get("needs_vlm_verify"):
                scan_cons = 1.0
                if raw_scan is not None and scan_valid:
                    with self._lock:
                        m_cons = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                    if m_cons is not None:
                        r_c, amin_c, ainc_c, rmin_c, rmax_c = raw_scan
                        scan_cons = compute_scan_to_map_consistency(
                            r_c,
                            amin_c,
                            ainc_c,
                            pose,
                            m_cons.data,
                            int(m_cons.info.width),
                            int(m_cons.info.height),
                            float(m_cons.info.resolution),
                            (float(m_cons.info.origin.position.x), float(m_cons.info.origin.position.y)),
                            range_min=rmin_c,
                            range_max=rmax_c,
                        )
                v_res = self._door_verify.step(
                    active_door,
                    pose,
                    now_mono,
                    vlm_seq=vlm_seq,
                    vlm_guidance=vlm_g,
                    doorway_gap=doorway_gap,
                    scan_consistency=scan_cons,
                    loc_healthy=(scan_age <= 1.0),
                    vlm_available=True,
                    vlm_wait_timeout_sec=max(float(args.vlm_wait_timeout), 14.0),
                    hard_safety_trigger=hard_safety_trig,
                )
                vst = v_res["status"]
                v_reason = str(v_res.get("reason") or vst)
                if vst == "REQUEST_VLM":
                    cmd_msg = String()
                    cmd_msg.data = "__EXPLORE_SCAN__"
                    self.pub_vlm_cmd.publish(cmd_msg)
                    self._publish_twist(0.0, 0.0)
                    self._log_state_line(
                        f"{time.strftime('%H:%M:%S')} | {self._explore_phase:13s} | {v_reason:24s} | "
                        f"pose=({pose[0]:+.2f},{pose[1]:+.2f}) | door=({active_door['door_xy'][0]:+.2f},{active_door['door_xy'][1]:+.2f}) | vlm#{vlm_seq}"
                    )
                    if v_reason != self._last_logged_reason:
                        self.get_logger().info(
                            f"[EXPLORE/VERIFY] {v_reason} at door ({active_door['door_xy'][0]:+.1f}, {active_door['door_xy'][1]:+.1f}) — awaiting fresh VLM..."
                        )
                        self._last_logged_reason = v_reason
                    return
                if vst in ("ALIGNING", "WAITING_VLM", "SHIFTING_VIEW_2"):
                    cvx, cvyaw = v_res["cmd"]
                    self._publish_twist(cvx, cvyaw)
                    if v_reason != self._last_logged_reason or (now_mono - self._last_stage_log_mono) >= 1.5:
                        self._last_stage_log_mono = now_mono
                        self._log_state_line(
                            f"{time.strftime('%H:%M:%S')} | {self._explore_phase:13s} | {v_reason:24s} | "
                            f"pose=({pose[0]:+.2f},{pose[1]:+.2f}) | cmd=({cvx:+.2f},{cvyaw:+.2f}) | door=({active_door['door_xy'][0]:+.2f},{active_door['door_xy'][1]:+.2f}) | vlm#{vlm_seq}"
                        )
                        self._last_logged_reason = v_reason
                    return
                if vst == "PASS":
                    d_xy_p = tuple(active_door["door_xy"])
                    with self._lock:
                        if self._active_open_door is not None:
                            self._active_open_door["needs_vlm_verify"] = False
                            self._active_open_door["crossed_before"] = True
                    active_door["needs_vlm_verify"] = False
                    if active_door.get("job_id") is not None:
                        self._door_jobs.apply_vlm_fusion(
                            int(active_door["job_id"]),
                            lidar_clear=True,
                            vlm_state="open",
                            material=str(vlm_g.get("front_door_material", "solid")),
                        )
                    m_msg = String()
                    m_msg.data = json.dumps({
                        "command": "__MARK_OPEN_DOOR__",
                        "door_xy": [round(float(d_xy_p[0]), 3), round(float(d_xy_p[1]), 3)],
                        "approach_xy": [round(float(pose[0]), 3), round(float(pose[1]), 3)],
                    })
                    self.pub_vlm_cmd.publish(m_msg)
                    tx_p, ty_p = float(active_door["target_xy"][0]), float(active_door["target_xy"][1])
                    open_door_b = _wrap_pi(math.atan2(ty_p - pose[1], tx_p - pose[0]) - pose[2])
                    self.get_logger().info(
                        f"[EXPLORE/VERIFY] Door at ({d_xy_p[0]:+.1f}, {d_xy_p[1]:+.1f}) VERIFIED OPEN (scan_cons={scan_cons:.2f}) — entering!"
                    )
                elif vst in ("REJECT", "HOLD_RELOCALIZE", "DEFER") and not hard_safety_trig:
                    d_xy_r = tuple(active_door["door_xy"])
                    if vst == "REJECT":
                        if active_door.get("job_id") is not None:
                            self._door_jobs.apply_vlm_fusion(
                                int(active_door["job_id"]),
                                lidar_clear=bool(doorway_gap and doorway_gap.get("gap_found")),
                                vlm_state="closed",
                                material=("glass" if v_res.get("virtual_wall_kind") == "GLASS_CLOSED" else "solid"),
                            )
                        if active_door.get("queue_id") is not None:
                            ev = self._deferred_doors.mark_failed(
                                int(active_door["queue_id"]),
                                "reclassified_closed" if v_res.get("stamp_virtual_wall") else str(v_res["reason"]),
                            )
                            if ev is not None:
                                self._log_explorer_event(ev)
                        with self._lock:
                            self._entered_door_xys.append(d_xy_r)
                            self._active_open_door = None
                        self.get_logger().info(
                            f"[EXPLORE/VERIFY] Door at ({d_xy_r[0]:+.1f}, {d_xy_r[1]:+.1f}) REJECTED "
                            f"({v_res['reason']}, virtual_wall={v_res.get('virtual_wall_kind') or 'none'}) — skipping!"
                        )
                    else:
                        if active_door.get("queue_id") is not None:
                            _, ev = self._deferred_doors.record_attempt_failure(
                                int(active_door["queue_id"]), str(v_res["reason"]), now_mono
                            )
                            if ev is not None:
                                self._log_explorer_event(ev)
                        with self._lock:
                            self._skipped_doors.append((d_xy_r, now_mono + 25.0))
                            self._active_open_door = None
                        self.get_logger().info(
                            f"[EXPLORE/VERIFY] Door at ({d_xy_r[0]:+.1f}, {d_xy_r[1]:+.1f}) DEFERRED ({v_res['reason']})."
                        )
                    active_door = None
                    open_door_b = None
                    self._publish_twist(0.0, 0.0)
                    return
            else:
                self._door_verify.reset()

            in_door_commit = False
            commit_past_threshold = False
            if active_door is not None:
                d_xy = tuple(active_door["door_xy"])
                d_key = (int(round(d_xy[0])), int(round(d_xy[1])))
                d_norm = active_door.get("door_normal_yaw")
                if d_norm is None:
                    ref_xy = tuple(active_door.get("approach_xy") or pose[:2])
                    with self._lock:
                        m_norm = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                    if m_norm is not None:
                        d_norm = estimate_door_normal_yaw(
                            d_xy, ref_xy, m_norm.data, int(m_norm.info.width), int(m_norm.info.height),
                            float(m_norm.info.resolution),
                            (float(m_norm.info.origin.position.x), float(m_norm.info.origin.position.y)),
                        )
                    else:
                        d_norm = estimate_door_normal_yaw(d_xy, ref_xy)
                    active_door["door_normal_yaw"] = d_norm
                obs_dw = float(doorway_gap.get("gap_width_m", 0.90)) if (doorway_gap and doorway_gap.get("gap_found")) else float(active_door.get("door_width_m", 0.90))
                in_zone, _, _ = is_in_door_commit_zone(pose[:2], d_xy, d_norm, door_width_m=obs_dw)
                if in_zone and not self._door_commit.active and not hard_safety_trig:
                    self._door_commit.start(
                        d_xy, d_norm, pose[:2], now_mono, door_width_m=obs_dw,
                        prior_safety_aborts=self._door_safety_abort_counts.get(d_key, 0),
                    )
                if self._door_commit.active:
                    closed_flip_now = bool(vlm_g["closed_door_ahead"] or vlm_g.get("glass_door_ahead"))
                    in_door_commit, c_out, s_along = self._door_commit.update(
                        pose[:2], now_mono, safety_trigger=hard_safety_trig, closed_flip=closed_flip_now, front_m=front_m
                    )
                    commit_past_threshold = bool(in_door_commit and s_along > 0.0)
                    if c_out.startswith("safety_abort:"):
                        self._door_safety_abort_counts[d_key] = self._door_commit.safety_aborts
                        if self._explore_strategy == "two_phase" and active_door.get("queue_id") is not None:
                            _, ev = self._deferred_doors.record_safety_abort(
                                int(active_door["queue_id"]), c_out.split(":", 1)[1], now_mono
                            )
                            if ev is not None:
                                self._log_explorer_event(ev)
                        with self._lock:
                            if self._door_commit.safety_aborts >= MAX_SAFETY_ABORTS_PER_DOOR_COUNT:
                                self._entered_door_xys.append(d_xy)
                            else:
                                self._skipped_doors.append((d_xy, now_mono + DOOR_SAFETY_COOLDOWN_SEC))
                            self._active_open_door = None
                        active_door = None
                        open_door_b = None
                    elif c_out in ("reclassified_closed", "timeout_stall", "timeout_max"):
                        if self._explore_strategy == "two_phase" and active_door.get("queue_id") is not None:
                            _, ev = self._deferred_doors.record_attempt_failure(
                                int(active_door["queue_id"]), c_out, now_mono
                            )
                            if ev is not None:
                                self._log_explorer_event(ev)
                        with self._lock:
                            if c_out == "reclassified_closed":
                                self._entered_door_xys.append(d_xy)
                            else:
                                self._skipped_doors.append((d_xy, now_mono + 30.0))
                            self._active_open_door = None
                        active_door = None
                        open_door_b = None
                    elif c_out == "crossed":
                        if self._explore_strategy == "two_phase" and active_door.get("queue_id") is not None:
                            ev = self._deferred_doors.mark_entered(int(active_door["queue_id"]))
                            if ev is not None:
                                self._log_explorer_event(ev)
                            self._active_door_room_start_mono = now_mono
                        with self._lock:
                            self._entered_door_xys.append(d_xy)
                            self._active_open_door = None
                        active_door = None
                        open_door_b = None
            else:
                self._door_commit.reset()

            # VLM-Sync state transitions (defer AWAIT_VLM ONLY while DoorCommitTracker is committed!)
            in_door_squeeze = bool(in_door_commit)
            # Cancel backtrack immediately if Go2 is already facing an open hallway!
            if now_mono < self._backtrack_until_mono and front_m >= 1.50 and (
                doorway_gap is None or (not doorway_gap.get("front_bumper_blocked") and float(doorway_gap.get("narrow_front_m", front_m)) >= 1.80)
            ):
                self._backtrack_until_mono = 0.0
            backtrack_active = now_mono < self._backtrack_until_mono
            if args.vlm_sync and not self._recovery_phase and not backtrack_active:
                if self._state == "AWAIT_VLM":
                    if not self._scan_requested:
                        self._request_vlm_scan(now_mono)
                    got_reply = vlm_seq > self._await_seq_target
                    timed_out = (now_mono - self._await_start_mono) >= args.vlm_wait_timeout
                    if got_reply or timed_out:
                        self._state = "EXECUTE_STRIDE"
                        self._stride_start_mono = now_mono
                        self._stride_start_pose = pose
                        self._dwell_anchor_xy = (pose[0], pose[1])
                        self._dwell_since_mono = now_mono
                        self._stride_target_dist = plan_stride_distance_m(front_m, float(vlm_g["floor_area_frac"] or 0.0), args.stride_dist)
                        if timed_out and not got_reply:
                            self.get_logger().warning(f"[EXPLORE] VLM reply timed out after {args.vlm_wait_timeout:.1f}s — proceeding cautiously with LiDAR.")
                else:
                    if self._stride_start_pose is None:
                        self._stride_start_pose = pose
                    moved_m = math.hypot(pose[0] - self._stride_start_pose[0], pose[1] - self._stride_start_pose[1])
                    turned_deg = math.degrees(abs(_wrap_pi(pose[2] - self._stride_start_pose[2])))
                    stride_elapsed = now_mono - self._stride_start_mono
                    if abs(self._latched_turn_dir) < 0.5 and not in_door_squeeze and (
                        moved_m >= self._stride_target_dist
                        or turned_deg >= args.stride_turn_deg
                        or stride_elapsed >= args.stride_sec
                    ):
                        self._request_vlm_scan(now_mono)

            if abs(self._latched_turn_dir) > 0.5 and now_mono >= self._latch_until_mono:
                need_clear = max(args.clear_dist, 1.45) if self._latched_uturn else args.clear_dist
                if front_m >= need_clear:
                    was_uturn = self._latched_uturn
                    self._latched_turn_dir = 0.0
                    self._latched_uturn = False
                    # Only force a full VLM stop after a full dead-end U-turn (background VLM already runs continuously!)
                    if args.vlm_sync and was_uturn:
                        self._request_vlm_scan(now_mono)

            if vlm_g["person_blocking"]:
                if self._person_block_start_mono is None:
                    self._person_block_start_mono = now_mono
                person_sec = now_mono - self._person_block_start_mono
            else:
                self._person_block_start_mono = None
                person_sec = 0.0

            loop_bearing: Optional[float] = None
            if loop_ret and start_xy is not None:
                # Route home along wall-free /map hallways via BFS (NEVER aim straight through a wall!)
                with self._lock:
                    m_ret = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                home_wp = start_xy
                if m_ret is not None:
                    bfs_wp = compute_grid_bfs_next_waypoint(
                        m_ret.data, int(m_ret.info.width), int(m_ret.info.height), float(m_ret.info.resolution),
                        (float(m_ret.info.origin.position.x), float(m_ret.info.origin.position.y)),
                        (pose[0], pose[1]), start_xy,
                    )
                    if bfs_wp is not None:
                        home_wp = bfs_wp
                loop_bearing = _wrap_pi(math.atan2(home_wp[1] - pose[1], home_wp[0] - pose[0]) - pose[2])

            # Compute reverse steering toward our recent arrival breadcrumb when backtracking
            backtrack_steer = 0.0
            if backtrack_active:
                with self._lock:
                    trail = list(self._trail_xy)
                for bx, by in reversed(trail[:-1]):
                    if math.hypot(bx - pose[0], by - pose[1]) >= 0.55:
                        # Bearing to point directly behind tail (yaw + pi)
                        back_err = _wrap_pi(math.atan2(by - pose[1], bx - pose[0]) - _wrap_pi(pose[2] + math.pi))
                        backtrack_steer = -back_err  # reverse-driving yaw sign
                        break

            if (
                vlm_g["closed_door_ahead"]
                and not vlm_g.get("glass_door_ahead")
                and doorway_gap is not None
                and doorway_gap.get("gap_found")
                and float(doorway_gap.get("gap_width_m", 0.0)) >= GO2_MIN_DOOR_WIDTH_M
                and float(doorway_gap.get("narrow_front_m", 0.0)) >= 2.0
                and not doorway_gap.get("front_bumper_blocked")
                and (now_mono - getattr(self, "_last_door_override_log_mono", 0.0)) >= 3.0
            ):
                self._last_door_override_log_mono = now_mono
                self.get_logger().warning(
                    f"[EXPLORE] VLM close-up says door(closed), but LiDAR senses OPEN doorway "
                    f"(narrow={doorway_gap['narrow_front_m']:.2f}m, gap={doorway_gap['gap_width_m']:.2f}m) — continuing through!"
                )

            with self._lock:
                vt_snap = [(float(t["x"]), float(t["y"])) for t in self._visited_targets]
                vc_fwd_snap = dict(self._visit_counts)
            fwd_visited = any(
                math.hypot(pose[0] + d * math.cos(pose[2]) - vx_t, pose[1] + d * math.sin(pose[2]) - vy_t) < 2.4
                for d in (1.6, 2.8)
                for vx_t, vy_t in vt_snap
            ) or any(
                vc_fwd_snap.get((int(math.floor(pose[0] + d * math.cos(pose[2]))), int(math.floor(pose[1] + d * math.sin(pose[2])))), 0)
                >= VISITED_BIN_CORRIDOR_SUPPRESS_COUNT
                for d in (1.6, 2.8)
            )

            # Precedence 3: Single-boolean asymmetric FurnitureGuardState + live /go2/fused_map footprint & 3D overhead canopy guard
            narrow_now = float(doorway_gap["narrow_front_m"]) if (doorway_gap and "narrow_front_m" in doorway_gap) else front_m
            vlm_furn_raw = bool(vlm_g["furniture_blocking"])
            if isinstance(vlm_scene, dict) and isinstance(vlm_scene.get("pose"), dict):
                v_yaw_f = vlm_scene["pose"].get("yaw")
                if v_yaw_f is not None and abs(_wrap_pi(float(pose[2]) - float(v_yaw_f))) >= 0.45:
                    vlm_furn_raw = False
            eff_furn_blocked = self._furn_guard.update(
                vlm_furn_raw, narrow_now, front_m, float(vlm_g["floor_area_frac"] or 0.0)
            )
            with self._lock:
                m_fused_chk = self._fused_map_msg
                m_any_chk = m_fused_chk if m_fused_chk is not None else self._map_msg
                ov_blocked_now = self._overhead_blocked
                esc_anchor_now = self._escape_anchor_xy
                esc_until_now = self._escape_until_mono
            map_fp_blocked = False
            if m_fused_chk is not None and not in_door_commit:
                map_fp_blocked = is_fused_map_blocked_ahead(
                    m_fused_chk.data,
                    int(m_fused_chk.info.width),
                    int(m_fused_chk.info.height),
                    float(m_fused_chk.info.resolution),
                    (float(m_fused_chk.info.origin.position.x), float(m_fused_chk.info.origin.position.y)),
                    pose,
                )
            if ov_blocked_now and esc_anchor_now is None:
                esc_anchor_now = self._trigger_map_escape(pose, m_any_chk, now_mono, reason="overhead_tabletop", need_reverse=True, force=True)
                esc_until_now = now_mono + MAP_ESCAPE_MAX_SEC

            # Map-guided escape waypoint steering (routes Go2 cleanly back to wide-open space, then resumes exploration!)
            escape_bearing: Optional[float] = None
            if esc_anchor_now is not None:
                d_esc = math.hypot(esc_anchor_now[0] - pose[0], esc_anchor_now[1] - pose[1])
                if d_esc <= MAP_ESCAPE_ARRIVE_RADIUS_M or now_mono >= esc_until_now:
                    done_why = "arrived" if d_esc <= MAP_ESCAPE_ARRIVE_RADIUS_M else "timeout"
                    with self._lock:
                        self._escape_anchor_xy = None
                        self._dwell_anchor_xy = (pose[0], pose[1])
                        self._dwell_since_mono = now_mono
                    self._latched_turn_dir = 0.0
                    self._latched_uturn = False
                    self._log_explorer_event({"event_type": "MAP_ESCAPE_DONE", "reason": done_why})
                    self._log_state_line(f"{time.strftime('%H:%M:%S')} | EVENT=MAP_ESCAPE_DONE | reason={done_why} | pose=({pose[0]:+.2f},{pose[1]:+.2f})")
                    self.get_logger().info("[EXPLORE/ESCAPE] Reached open space — resuming autonomous exploration!")
                    if args.vlm_sync and done_why == "arrived":
                        self._request_vlm_scan(now_mono)
                else:
                    esc_wp = esc_anchor_now
                    if m_any_chk is not None:
                        e_bfs_wp = compute_grid_bfs_next_waypoint(
                            m_any_chk.data,
                            int(m_any_chk.info.width),
                            int(m_any_chk.info.height),
                            float(m_any_chk.info.resolution),
                            (float(m_any_chk.info.origin.position.x), float(m_any_chk.info.origin.position.y)),
                            (pose[0], pose[1]),
                            esc_anchor_now,
                        )
                        if e_bfs_wp is not None:
                            esc_wp = e_bfs_wp
                    escape_bearing = _wrap_pi(math.atan2(esc_wp[1] - pose[1], esc_wp[0] - pose[0]) - pose[2])

            # Precedence 4: Tactical exploration command
            vx, vyaw, reason = compute_slow_vlm_explore_cmd(
                sectors,
                tilt_deg,
                vlm_scene,
                frontier_b,
                awaiting_vlm=(args.vlm_sync and self._state == "AWAIT_VLM" and escape_bearing is None),
                scan_valid=scan_valid,
                now_unix=now_unix,
                max_vx=args.max_vx,
                max_vyaw=args.max_vyaw,
                stop_dist_m=args.stop_dist,
                clear_dist_m=args.clear_dist,
                backup_dist_m=args.backup_dist,
                turn_dir_hint=self._turn_dir_hint,
                latched_turn_dir=self._latched_turn_dir,
                latched_uturn=self._latched_uturn,
                person_blocked_sec=person_sec,
                open_door_bearing_rad=open_door_b,
                doorway_gap=doorway_gap,
                long_lidar_bearing_rad=long_lidar_b,
                loop_return_bearing_rad=loop_bearing,
                stuck_recovery_phase=self._recovery_phase,
                backtrack_active=backtrack_active,
                backtrack_steer_rad=backtrack_steer,
                robot_yaw_rad=pose[2],
                forward_is_visited=fwd_visited,
                furniture_blocked_override=eff_furn_blocked,
                commit_past_threshold=commit_past_threshold,
                furn_block_front_m=args.furn_block_front_m,
                map_footprint_blocked=map_fp_blocked,
                overhead_blocked=ov_blocked_now,
                escape_bearing_rad=escape_bearing,
                door_needs_verify=bool(active_door is not None and active_door.get("needs_vlm_verify")),
                long_lidar_unexplored=long_lidar_unexp,
            )

            if reason in ("LIDAR_BACKUP", "BACKTRACK_RETREAT") and not backtrack_active:
                # Commit a brief 0.9s reverse out of the furniture pocket before turning in open space
                self._backtrack_until_mono = now_mono + 0.9
                self._latched_turn_dir = 0.0
                self._latched_uturn = False
            elif reason in ("OPEN_DOOR_SQUEEZE", "OPEN_DOOR_SQUEEZE_TURN"):
                # Commit cleanly through the verified doorway threshold without AWAIT_VLM interrupting!
                self._door_squeeze_until_mono = now_mono + 2.5
                if now_mono >= self._latch_until_mono:
                    self._latched_turn_dir = 0.0
                    self._latched_uturn = False
            elif reason in ("LIDAR_AVOID_TURN", "VLM_CLOSED_DOOR_TURN", "VLM_FURNITURE_AVOID_TURN", "VLM_PERSON_BYPASS_TURN", "CORRIDOR_UTURN"):
                if abs(self._latched_turn_dir) < 0.5 and abs(vyaw) > 0.2:
                    self._latched_turn_dir = 1.0 if vyaw > 0 else -1.0
                    self._latched_uturn = reason == "CORRIDOR_UTURN"
                    self._latch_until_mono = now_mono + (args.uturn_sec if self._latched_uturn else args.min_turn_sec)
                    with self._lock:
                        self._frontier_avoid_hits += 1
                        if active_door is not None:
                            self._door_avoid_hits += 1
                            if self._door_avoid_hits >= DOOR_AVOID_DEFER_HITS and self._active_open_door is not None:
                                was_lidar_gap = self._active_open_door.get("source") == "lidar_doorway"
                                self._skipped_doors.append((self._active_open_door["door_xy"], now_mono + 60.0))
                                if was_lidar_gap:
                                    self._lidar_door_cooldown_until = now_mono + 15.0
                                self.get_logger().info(
                                    f"[EXPLORE] Temporarily deferred doorway at {self._active_open_door['door_xy']} for 60s after 2 avoids (preventing turn ping-pong)."
                                )
                                self._active_open_door = None
                                self._door_avoid_hits = 0
            # Hard failsafe against left/right turn ping-pong (4 yaw sign flips in <6s): force committed escape & skip frontier!
            if abs(vyaw) >= 0.40 and abs(vx) < 0.05:
                cur_sign = 1.0 if vyaw > 0 else -1.0
                if self._last_vyaw_sign != 0.0 and cur_sign != self._last_vyaw_sign:
                    self._yaw_flip_times.append(now_mono)
                self._last_vyaw_sign = cur_sign
                recent_flips = [t for t in self._yaw_flip_times if (now_mono - t) <= 6.0]
                if len(recent_flips) >= 4:
                    self._yaw_flip_times.clear()
                    with self._lock:
                        if self._active_open_door is not None:
                            self._skipped_doors.append((self._active_open_door["door_xy"], now_mono + 60.0))
                            self._active_open_door = None
                        m_pp = self._fused_map_msg if self._fused_map_msg is not None else self._map_msg
                    rear_ok = bool(doorway_gap.get("rear_clear", False)) if doorway_gap else (_sector_val(sectors, "rear") >= 0.75)
                    esc_pp = self._trigger_map_escape(pose, m_pp, now_mono, reason="yaw_ping_pong", need_reverse=(front_m < 0.70 and rear_ok))
                    if front_m < 0.70 and rear_ok:
                        self._backtrack_until_mono = now_mono + 0.85
                        self._latched_turn_dir = 0.0
                        vx, vyaw, reason = -0.24, 0.0, "BACKTRACK_RETREAT"
                    elif esc_pp is None:
                        esc_s = 1.0 if (_sector_val(sectors, "left") >= _sector_val(sectors, "right")) else -1.0
                        self._latched_turn_dir = esc_s
                        self._latched_uturn = True
                        self._latch_until_mono = now_mono + 1.8
                        vx, vyaw, reason = 0.0, esc_s * args.max_vyaw, "CORRIDOR_UTURN"
                    ts_pp = time.strftime("%H:%M:%S")
                    self.get_logger().warning(
                        f"[EXPLORE] [{ts_pp}] Left/right turn ping-pong (4 flips in <6s) — triggered escape!"
                    )
            elif abs(vx) >= 0.15:
                self._last_vyaw_sign = 0.0

            if abs(vyaw) > 0.25 and not self._recovery_phase:
                self._turn_dir_hint = 1.0 if vyaw > 0 else -1.0

            self._publish_twist(vx, vyaw)

            if reason != self._last_logged_reason or (now_mono - self._last_stage_log_mono) >= 1.0:
                self._last_stage_log_mono = now_mono
                el_s_log = int(max(0.0, now_mono - self._start_mono))
                dwell_s_log = round(max(0.0, now_mono - self._dwell_since_mono), 1) if self._dwell_since_mono > 0 else 0.0
                nf_log = round(float(doorway_gap["narrow_front_m"]), 2) if doorway_gap else round(front_m, 2)
                fp_pct_log = int(round(100.0 * float(vlm_g["floor_area_frac"] or 0.0)))
                f_log = f"({frontier_xy[0]:+.2f},{frontier_xy[1]:+.2f})" if frontier_xy else "none"
                d_log = f"({active_door['door_xy'][0]:+.2f},{active_door['door_xy'][1]:+.2f})" if active_door else "none"
                e_log = f"({esc_anchor_now[0]:+.2f},{esc_anchor_now[1]:+.2f})" if esc_anchor_now else "none"
                self._log_state_line(
                    f"{time.strftime('%H:%M:%S')} | +{el_s_log // 60:02d}:{el_s_log % 60:02d} | {self._explore_phase:13s} | "
                    f"{reason:24s} | pose=({pose[0]:+.2f},{pose[1]:+.2f},{math.degrees(pose[2]):+5.0f}deg) | "
                    f"cmd=({vx:+.2f},{vyaw:+.2f}) | front={front_m:.2f}m narrow={nf_log:.2f}m | floor={fp_pct_log:2d}% | "
                    f"dwell={dwell_s_log:4.1f}s | reach={max_reach:.1f}m | vlm#{vlm_seq} | "
                    f"frontier={f_log} | door={d_log} | esc={e_log} | map_fp={int(map_fp_blocked)} ovhd={int(ov_blocked_now)}"
                )
                try:
                    append_jsonl(
                        DEFAULT_STAGING_DIR / "explorer_events.jsonl",
                        {
                            "phase": self._explore_phase,
                            "reason": reason,
                            "pose_xy_yaw": [round(float(pose[0]), 2), round(float(pose[1]), 2), round(float(pose[2]), 3)],
                            "cmd_vx": round(float(vx), 3),
                            "cmd_vyaw": round(float(vyaw), 3),
                            "front_m": round(front_m, 3),
                            "narrow_front_m": round(float(doorway_gap["narrow_front_m"]), 3) if doorway_gap else None,
                            "gap_width_m": round(float(doorway_gap["gap_width_m"]), 3) if (doorway_gap and doorway_gap.get("gap_found")) else None,
                            "floor_area_frac": round(float(vlm_g["floor_area_frac"] or 0.0), 3),
                            "dwell_sec": dwell_s_log,
                            "reach_m": round(max_reach, 2),
                            "vlm_seq": vlm_seq,
                            "frontier_xy": [round(frontier_xy[0], 2), round(frontier_xy[1], 2)] if frontier_xy else None,
                            "open_door_xy": [round(active_door["door_xy"][0], 2), round(active_door["door_xy"][1], 2)] if active_door else None,
                            "escape_anchor_xy": [round(esc_anchor_now[0], 2), round(esc_anchor_now[1], 2)] if esc_anchor_now else None,
                            "map_footprint_blocked": bool(map_fp_blocked),
                            "overhead_blocked": bool(ov_blocked_now),
                            "loop_return": bool(loop_ret),
                        },
                    )
                except OSError:
                    pass

            if reason != self._last_logged_reason or (now_mono - self._last_log_mono) >= 3.0:
                f_str = f"frontier=({frontier_xy[0]:+.1f},{frontier_xy[1]:+.1f})" if frontier_xy else "frontier=none"
                d_str = f" | open_door=({active_door['door_xy'][0]:+.1f},{active_door['door_xy'][1]:+.1f})" if active_door else ""
                g_str = f" | gap={doorway_gap['gap_width_m']:.2f}m" if (doorway_gap and doorway_gap.get("gap_found") and active_door) else ""
                fp_pct = int(round(100.0 * float(vlm_g["floor_area_frac"] or 0.0)))
                el_s = int(max(0.0, now_mono - self._start_mono))
                dwell_s = int(max(0.0, now_mono - self._dwell_since_mono)) if self._dwell_since_mono > 0 else 0
                ts_clock = time.strftime("%H:%M:%S")
                self.get_logger().info(
                    f"[EXPLORE] [{ts_clock} | +{el_s // 60:02d}:{el_s % 60:02d} | dwell={dwell_s:02d}s] "
                    f"{reason:24s} | cmd=({vx:+.2f}m/s, {vyaw:+.2f}r/s) | "
                    f"front={front_m:.2f}m | floor={fp_pct}% | reach={max_reach:.1f}m | vlm#{vlm_seq} | {f_str}{d_str}{g_str}"
                    + (" [LOOP-RET]" if loop_ret else "")
                    + (" [DRY-RUN]" if args.dry_run else "")
                )
                self._last_logged_reason = reason
                self._last_log_mono = now_mono

    rclpy.init()
    node = Go2VLMExplorerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("Stopping Go2 autonomous explorer safely (sending zero /cmd_vel)...")
        node._save_explore_targets()
        node.stop_robot()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
