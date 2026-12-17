#!/usr/bin/env python3
"""Clean 3-State Live SLAM + Nav2 Autonomous Explorer for Unitree Go2.

Replaces reactive 15-rule /cmd_vel heuristics with standard Nav2 NavigateToPose
running directly on live `slam_toolbox` (/map + map->odom TF) and `go2_vlm_node`
(/go2/fused_map with semantic tables, chairs, open doors, and closed/glass door
virtual walls).

Top-level states (logged to console + /tmp/go2_active_run_logs/explorer_states.log):
  1. EXPLORE_FRONTIER      — Pick best reachable EXPLORE GOAL (x, y) via inflated
                             Dijkstra + T1..Tk coverage + far-LiDAR bonus and send
                             directly to Nav2 NavigateToPose.
  2. VERIFY_AND_ENTER_DOOR — For each queued side gap with unknown space behind it:
                             Nav2 drives to staging (0.95m in front, facing door) ->
                             pause for 1-2 fresh Qwen3-VL frames -> if OPEN & clear,
                             Nav2 drives 1.50m through doorway into the room (then
                             resumes EXPLORE_FRONTIER inside); if CLOSED/GLASS,
                             stamps a virtual wall on /go2/fused_map and skips.
  3. RETURN_HOME           — Only when all reachable frontiers & queued doors are
                             exhausted, OR battery < 5%, OR optional --max-duration-sec
                             (> 0; default 0 = unlimited until done or manual Ctrl+C).
                             Nav2 returns to start_xy and auto-saves the map.

Hard Safety Guards (always outrank Nav2):
  - IMU tilt >= 15 deg -> immediate Nav2 cancel + zero /cmd_vel
  - 3D overhead canopy (/go2/safety/overhead_obstacle) -> Nav2 cancel + short safe
    backup + blacklist current frontier so Go2 never crawls under low tables
  - Battery SoC < --min-battery-soc (default 5.0%) -> immediate RETURN_HOME
  - Clean Ctrl+C / SIGTERM -> Nav2 cancel + 5x zero /cmd_vel + optional map save
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "ros2_rviz") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "ros2_rviz"))

from vlm.belief_state import DoorBelief
from vlm.topology_belief_graph import (
    PLATEAU_DEFERRAL_MAX_SEC,
    PORTAL_BLOCKED,
    PORTAL_OPEN,
    PORTAL_UNCERTAIN,
    TopologicalBeliefGraph,
)
from vlm.exploration_core import (
    DeferredDoorQueue,
    DoorVerifyController,
    FrontierBlacklist,
    LidarOpeningTracker,
    analyze_doorway_gap_from_scan,
    compute_grid_bfs_path_length,
    compute_scan_to_map_consistency,
    extract_vlm_guidance,
    find_best_frontier_bearing,
    find_candidate_frontiers,
    find_unvisited_lidar_doorways,
    should_close_loop_return,
)
from vlm.sensor_context import CrossModalDisagreementEngine

# ---------------------------------------------------------------------------
# Pure-Python constants & helpers (unit-testable without ROS 2)
# ---------------------------------------------------------------------------
FRONTIER_ARRIVE_DIST_M = 0.60
FRONTIER_GOAL_TIMEOUT_SEC = 22.0
FRONTIER_NO_PROGRESS_SEC = 11.0
FRONTIER_NO_PROGRESS_MIN_M = 0.35
FRONTIER_MAPPED_CHECK_RADIUS_M = 0.85
FRONTIER_PULLBACK_M = 0.35
FRONTIER_FREE_CLEARANCE_M = 0.22
COVERAGE_PLATEAU_WINDOW_SEC = 75.0
COVERAGE_PLATEAU_WARMUP_SEC = 90.0
COVERAGE_PLATEAU_MIN_GAIN_M2 = 2.5
RECENT_ARRIVED_TTL_SEC = 120.0
RECENT_ARRIVED_RADIUS_M = 1.50
EXPLORER_VISIT_COST_K = 0.85
VLM_CHOOSER_WAIT_MAX_SEC = 2.0
VLM_CHOOSER_COOLDOWN_SEC = 10.0
HOME_ARRIVE_TOL_M = 1.60
READINESS_TIMEOUT_SEC = 45.0
MAX_RETURN_HOME_ABORTS = 8
RETURN_HOME_RECOVERY_ABORT_COUNT = 4
STUCK_ABORT_SAME_SPOT_M = 0.45
STUCK_ABORT_TRIGGER_COUNT = 2
FRONTIER_ABORTS_TO_DOORS = 4
VLM_DWELL_SPACING_M = 4.50
VLM_DWELL_MID_CORRIDOR_M = 6.00
VLM_DWELL_FRAME_TIMEOUT_SEC = 6.0
VLM_DWELL_MAX_TOTAL_SEC = 6.5
DOOR_POS_DEDUP_M = 1.80
MAX_PENDING_WALL_BREAK_DOORS = 4
DOOR_STAGING_DIST_M = 1.35
DOOR_STAGING_TOL_M = 1.05
DOOR_THROUGH_DIST_M = 1.50
DOOR_ENTER_ARRIVE_TOL_M = 0.65
DOOR_MAX_RETRIES = 2
DOOR_MAX_TILT_ABORTS = 2
DOOR_STAGING_TIMEOUT_SEC = 25.0
NO_FRONTIER_TRANSITION_SEC = 8.0
IMU_TILT_LIMIT_DEG = 15.0
OVERHEAD_BACKUP_SEC = 0.65
OVERHEAD_BACKUP_VX = -0.18
ESCAPE_STEP_SEC = 0.65
ESCAPE_STEP_VX = 0.20
VISITED_TARGET_SPACING_M = 2.50
GOAL_REPLAN_MIN_DIST_M = 0.70
DOOR_VLM_WAIT_TIMEOUT_SEC = 14.0
SCAN_CONSISTENCY_MIN_FOR_DOOR = 0.45
PERSON_YIELD_MAX_SEC = 3.0


def wrap_pi(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * float(yaw)
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quaternion_to_rpy(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def compute_door_staging_and_through(
    door_xy: Tuple[float, float],
    approach_xy: Optional[Tuple[float, float]],
    robot_xy: Tuple[float, float],
    *,
    staging_dist_m: float = DOOR_STAGING_DIST_M,
    through_dist_m: float = DOOR_THROUGH_DIST_M,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute (staging_x, staging_y, door_yaw) and (through_x, through_y, door_yaw).

    `door_yaw` points from the approach/corridor side INTO the room through `door_xy`.
    """
    dx_ref = float(door_xy[0]) - float(approach_xy[0] if approach_xy is not None else robot_xy[0])
    dy_ref = float(door_xy[1]) - float(approach_xy[1] if approach_xy is not None else robot_xy[1])
    norm = math.hypot(dx_ref, dy_ref)
    if norm < 1e-3:
        dx_ref = float(door_xy[0]) - float(robot_xy[0])
        dy_ref = float(door_xy[1]) - float(robot_xy[1])
        norm = max(1e-3, math.hypot(dx_ref, dy_ref))
    ux, uy = dx_ref / norm, dy_ref / norm
    door_yaw = math.atan2(uy, ux)
    staging = (
        float(door_xy[0]) - staging_dist_m * ux,
        float(door_xy[1]) - staging_dist_m * uy,
        door_yaw,
    )
    through = (
        float(door_xy[0]) + through_dist_m * ux,
        float(door_xy[1]) + through_dist_m * uy,
        door_yaw,
    )
    return staging, through


def pull_goal_into_free_space(
    grid_data: Optional[Sequence[int]],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    robot_xy: Tuple[float, float],
    *,
    pullback_m: float = FRONTIER_PULLBACK_M,
    clearance_m: float = FRONTIER_FREE_CLEARANCE_M,
) -> Tuple[float, float]:
    """Pull a frontier edge goal back into guaranteed obstacle-free space for Nav2.

    Raw frontier cells sit on the -1 unknown / inflated wall boundary where NavfnPlanner
    often fails to compute a legal path. Stepping pullback_m back toward the robot (with
    clearance_m from occupied >= 50 cells) gives Nav2 a clean, reachable free-space pose.
    """
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    if grid_data is None or width < 4 or height < 4 or resolution <= 0.0 or len(grid_data) < width * height:
        return (gx, gy)

    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    res = float(resolution)
    clear_cells = max(1, int(math.ceil(float(clearance_m) / res)))

    def _is_clear_free(wx: float, wy: float) -> bool:
        c = int(math.floor((wx - ox) / res))
        r = int(math.floor((wy - oy) / res))
        if not (clear_cells <= r < height - clear_cells and clear_cells <= c < width - clear_cells):
            return False
        if int(grid_data[r * width + c]) != 0:
            return False
        for dr in range(-clear_cells, clear_cells + 1):
            row_off = (r + dr) * width
            for dc in range(-clear_cells, clear_cells + 1):
                if int(grid_data[row_off + c + dc]) >= 50:
                    return False
        return True

    dx = float(robot_xy[0]) - gx
    dy = float(robot_xy[1]) - gy
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return (gx, gy)
    ux, uy = dx / dist, dy / dist

    # Try stepping back toward the robot along the approach vector first
    for step_d in (pullback_m, pullback_m + 0.25, pullback_m + 0.50, 0.35, 0.20, 0.0):
        if step_d >= dist - 0.30 and step_d > 0.0:
            continue
        cx, cy = gx + step_d * ux, gy + step_d * uy
        if _is_clear_free(cx, cy):
            return (round(cx, 3), round(cy, 3))

    # Fallback: search small neighborhood around the nominal pulled-back point
    base_d = min(pullback_m, max(0.0, dist - 0.35))
    bx, by = gx + base_d * ux, gy + base_d * uy
    best_pt: Optional[Tuple[float, float]] = None
    best_d2 = float("inf")
    for ang_deg in range(0, 360, 30):
        rad = math.radians(float(ang_deg))
        for r_off in (0.20, 0.40, 0.65):
            cx, cy = bx + r_off * math.cos(rad), by + r_off * math.sin(rad)
            if _is_clear_free(cx, cy):
                d2 = (cx - bx) ** 2 + (cy - by) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_pt = (round(cx, 3), round(cy, 3))
    return best_pt if best_pt is not None else (gx, gy)


def detect_doorway_frontier_through_pose(
    grid_data: Optional[Sequence[int]],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    raw_frontier_xy: Tuple[float, float],
    robot_xy: Tuple[float, float],
    *,
    push_through_m: float = 0.90,
) -> Optional[Tuple[float, float]]:
    """Detect if a frontier lies inside/at a narrow open doorway (0.60..1.50 m between jambs)
    and return a goal projected +push_through_m THROUGH the doorway into the next wing.

    Prevents pullback from trapping Go2 1.2 m *before* a connecting loop doorway!
    Returns None if the frontier is not a doorway bottleneck or forward cells are blocked.
    """
    if grid_data is None or width < 6 or height < 6 or resolution <= 0.0 or len(grid_data) < width * height:
        return None
    fx, fy = float(raw_frontier_xy[0]), float(raw_frontier_xy[1])
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    dx, dy = fx - rx, fy - ry
    dist = math.hypot(dx, dy)
    if dist < 0.40:
        return None
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    ox, oy = float(origin_xy[0]), float(origin_xy[1])

    def _cell_val(wx: float, wy: float) -> int:
        cc = int(math.floor((wx - ox) / resolution))
        rr = int(math.floor((wy - oy) / resolution))
        if 0 <= cc < width and 0 <= rr < height:
            return int(grid_data[rr * width + cc])
        return -1

    found_jambs = False
    for s_off in (0.0, -0.10, 0.10, -0.20, 0.20, -0.30, 0.30):
        bx, by = fx + s_off * ux, fy + s_off * uy
        left_wall: Optional[float] = None
        right_wall: Optional[float] = None
        for d_lat in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95):
            if left_wall is None and _cell_val(bx + d_lat * px, by + d_lat * py) >= 65:
                left_wall = d_lat
            if right_wall is None and _cell_val(bx - d_lat * px, by - d_lat * py) >= 65:
                right_wall = d_lat
        if left_wall is not None and right_wall is not None:
            gap_w = left_wall + right_wall
            if 0.60 <= gap_w <= 1.50:
                found_jambs = True
                lat_shift = 0.5 * (left_wall - right_wall)
                fx += lat_shift * px
                fy += lat_shift * py
                break

    if not found_jambs:
        return None

    best_through: Optional[Tuple[float, float]] = None
    step_d = max(0.10, resolution * 2.0)
    s = step_d
    while s <= push_through_m + 1e-6:
        tx, ty = fx + s * ux, fy + s * uy
        v = _cell_val(tx, ty)
        if v >= 65:
            break
        if _cell_val(tx + 0.18 * px, ty + 0.18 * py) >= 65 or _cell_val(tx - 0.18 * px, ty - 0.18 * py) >= 65:
            break
        best_through = (round(tx, 3), round(ty, 3))
        s += step_d
    return best_through


def is_goal_still_unmapped_frontier(
    grid_data: Optional[Sequence[int]],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    *,
    radius_m: float = FRONTIER_MAPPED_CHECK_RADIUS_M,
) -> bool:
    """Return True if any unknown (-1) cell still exists within radius_m of goal_xy."""
    if grid_data is None or width < 3 or height < 3 or resolution <= 0.0 or len(grid_data) < width * height:
        return True
    gx = int(round((float(goal_xy[0]) - float(origin_xy[0])) / float(resolution)))
    gy = int(round((float(goal_xy[1]) - float(origin_xy[1])) / float(resolution)))
    rad = max(1, int(round(float(radius_m) / float(resolution))))
    x0, x1 = max(0, gx - rad), min(width - 1, gx + rad)
    y0, y1 = max(0, gy - rad), min(height - 1, gy + rad)
    if x0 > x1 or y0 > y1:
        return False
    for r in range(y0, y1 + 1):
        row_off = r * width
        for c in range(x0, x1 + 1):
            if int(grid_data[row_off + c]) == -1:
                return True
    return False


def fuse_vlm_lidar_preferred_bearing(
    lidar_bearing_rad: Optional[float],
    robot_yaw: float,
    vlm_guidance: Optional[Dict[str, Any]],
    *,
    min_floor_area_frac: float = 0.18,
    strong_floor_area_frac: float = 0.26,
) -> Optional[float]:
    """Fuse Qwen3-VL navigable floor_path bearing with far-LiDAR bearing for frontier selection.

    - If VLM sees a clear open floor walkway (floor_area_frac >= 0.18), converts its local
      floor_path_bearing_rad into world frame (`robot_yaw + floor_path_bearing_rad`).
    - When both VLM floor_path and far-LiDAR exist and agree within 65 deg, computes a
      confidence-weighted circular average (true VLM + LiDAR sensor fusion!).
    - When VLM sees a strong open floor aisle (>= 0.26) while LiDAR points elsewhere (e.g.
      through chair legs), VLM's visual floor aisle takes priority.
    - Otherwise falls back cleanly to far-LiDAR bearing.
    """
    vg = vlm_guidance or {}
    vlm_world: Optional[float] = None
    area = float(vg.get("floor_area_frac", 0.0) or 0.0)
    fp_b = vg.get("floor_path_bearing_rad")
    if fp_b is not None and area >= float(min_floor_area_frac):
        vlm_world = wrap_pi(float(robot_yaw) + float(fp_b))

    if vlm_world is None:
        return lidar_bearing_rad
    if lidar_bearing_rad is None:
        return vlm_world

    diff = abs(wrap_pi(vlm_world - float(lidar_bearing_rad)))
    if diff <= math.radians(65.0):
        # Weighted circular mean (VLM weight scales with floor_area_frac in [0.45, 0.70])
        w_vlm = min(0.70, max(0.45, 0.35 + area))
        w_lid = 1.0 - w_vlm
        sx = w_vlm * math.cos(vlm_world) + w_lid * math.cos(float(lidar_bearing_rad))
        sy = w_vlm * math.sin(vlm_world) + w_lid * math.sin(float(lidar_bearing_rad))
        return wrap_pi(math.atan2(sy, sx))
    if area >= float(strong_floor_area_frac):
        return vlm_world
    return lidar_bearing_rad


def find_far_lidar_unknown_bearing(
    scan_ranges: Optional[Sequence[float]],
    angle_min: float,
    angle_inc: float,
    robot_yaw: float,
    *,
    min_far_range_m: float = 3.2,
) -> Optional[float]:
    """Return world-frame bearing of the longest clear LiDAR ray (>= min_far_range_m), or None."""
    if not scan_ranges or angle_inc == 0.0:
        return None
    best_r = 0.0
    best_idx = -1
    for i, r in enumerate(scan_ranges):
        if r is None or not math.isfinite(float(r)):
            continue
        rf = float(r)
        if rf > best_r and rf < 25.0:
            best_r = rf
            best_idx = i
    if best_idx < 0 or best_r < float(min_far_range_m):
        return None
    local_ang = float(angle_min) + best_idx * float(angle_inc)
    return wrap_pi(float(robot_yaw) + local_ang)


def compute_map_coverage_stats(
    grid_data: Optional[Sequence[int]],
    width: int,
    height: int,
    resolution: float,
) -> Dict[str, Any]:
    """Compute known free area (m^2), occupied area (m^2), and remaining unmapped frontier cells."""
    if grid_data is None or width < 3 or height < 3 or resolution <= 0.0 or len(grid_data) < width * height:
        return {"known_free_m2": 0.0, "known_occ_m2": 0.0, "frontier_cells": 0}
    grid = np.asarray(grid_data[: width * height], dtype=np.int16).reshape((height, width))
    free = grid == 0
    unknown = grid == -1
    occ = grid >= 50
    cell_area = float(resolution) * float(resolution)
    adj_unk = np.zeros_like(free)
    adj_unk[1:, :] |= unknown[:-1, :]
    adj_unk[:-1, :] |= unknown[1:, :]
    adj_unk[:, 1:] |= unknown[:, :-1]
    adj_unk[:, :-1] |= unknown[:, 1:]
    frontier_cells = int(np.count_nonzero(free & adj_unk))
    return {
        "known_free_m2": round(float(np.count_nonzero(free)) * cell_area, 2),
        "known_occ_m2": round(float(np.count_nonzero(occ)) * cell_area, 2),
        "frontier_cells": frontier_cells,
    }


def is_pose_inside_map_bounds(
    pose_xy: Tuple[float, float],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    margin_m: float = -0.45,
) -> bool:
    """Return True if pose_xy lies inside (or within front-LiDAR edge tolerance of) OccupancyGrid bounds."""
    if width < 4 or height < 4 or resolution <= 0.0:
        return False
    rx, ry = float(pose_xy[0]), float(pose_xy[1])
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    max_x = ox + width * resolution
    max_y = oy + height * resolution
    return (ox + margin_m) <= rx <= (max_x - margin_m) and (oy + margin_m) <= ry <= (max_y - margin_m)


def _point_to_segment_dist(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> Tuple[float, float]:
    """Return (distance_m, t_along_segment in [0, 1]) from point p to segment a->b."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    dx, dy = bx - ax, by - ay
    seg_sq = dx * dx + dy * dy
    if seg_sq < 1e-6:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_sq))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy), t


def _ray_crosses_glass_door(
    b: DoorBelief,
    robot_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    *,
    seg_tol_m: float = 1.25,
    goal_tol_m: float = 1.60,
) -> bool:
    """Return True if driving robot_xy -> goal_xy crosses into or behind a closed/glass door."""
    d_seg, t_seg = _point_to_segment_dist(b.xy, robot_xy, goal_xy)
    d_goal = math.hypot(b.xy[0] - float(goal_xy[0]), b.xy[1] - float(goal_xy[1]))
    if b.approach_xy is not None:
        nx = float(b.xy[0]) - float(b.approach_xy[0])
        ny = float(b.xy[1]) - float(b.approach_xy[1])
        nn = math.hypot(nx, ny)
        if nn > 1e-3:
            ux, uy = nx / nn, ny / nn
            # Positive along_n means goal lies on the far (glass-blocked) side of the door plane.
            along_n = (float(goal_xy[0]) - float(b.xy[0])) * ux + (float(goal_xy[1]) - float(b.xy[1])) * uy
            if d_seg <= seg_tol_m and 0.05 <= t_seg <= 1.0 and along_n > 0.10:
                return True
            if d_goal <= goal_tol_m and along_n >= -0.35:
                return True
            return False
    return (d_seg <= seg_tol_m and 0.05 <= t_seg <= 1.0) or d_goal <= goal_tol_m


def is_frontier_blocked_by_beliefs(
    cand: Dict[str, Any],
    robot_xy: Tuple[float, float],
    door_beliefs: Dict[str, DoorBelief],
    loc_conf: float,
    disagreement_engine: CrossModalDisagreementEngine,
    *,
    known_closed_xys: Optional[Sequence[Tuple[float, float]]] = None,
) -> bool:
    """Return True if a frontier is blocked by a confirmed glass/closed door belief or physical bump."""
    fxy = (float(cand["xy"][0]), float(cand["xy"][1]))
    for b in door_beliefs.values():
        is_confirmed_glass = b.p_glass >= 0.65 and int(b.n_vlm_obs) >= 2
        is_confirmed_closed = b.p_open <= 0.30 and int(b.n_vlm_obs) >= 2
        if not (is_confirmed_glass or is_confirmed_closed):
            dec = disagreement_engine.evaluate_door_belief(b, loc_conf)
            if dec.action not in ("TREAT_AS_WALL", "SKIP"):
                continue
        if _ray_crosses_glass_door(b, robot_xy, fxy, seg_tol_m=1.25, goal_tol_m=1.60):
            return True
    for cxy in known_closed_xys or ():
        if math.hypot(float(cxy[0]) - fxy[0], float(cxy[1]) - fxy[1]) <= 1.40:
            return True
    return False


def score_frontier_with_beliefs(
    cand: Dict[str, Any],
    robot_xy: Tuple[float, float],
    door_beliefs: Dict[str, DoorBelief],
    loc_conf: float,
    disagreement_engine: CrossModalDisagreementEngine,
    *,
    w_geo: float = 0.65,
    w_belief: float = 0.25,
    w_info: float = 0.10,
    vlm_choice: Optional[Dict[str, Any]] = None,
) -> float:
    """Combine geometric score, door-belief modifier, optional VLM-as-Chooser preference, and info gain.

    Security invariant: VLM preference is NEVER applied to a frontier blocked by a TREAT_AS_WALL/SKIP door.
    """
    geo_s = float(cand.get("geometric_score", 0.5))
    info_s = max(0.0, min(1.0, float(cand.get("info_gain", 0.0))))
    fxy = (float(cand["xy"][0]), float(cand["xy"][1]))

    belief_s = 0.5  # neutral when no door belief affects this frontier
    blocked_by_belief = False
    for b in door_beliefs.values():
        d_seg, t_seg = _point_to_segment_dist(b.xy, robot_xy, fxy)
        d_goal = math.hypot(b.xy[0] - fxy[0], b.xy[1] - fxy[1])
        if (d_seg <= 1.25 and 0.05 <= t_seg <= 1.0) or d_goal <= 1.60:
            dec = disagreement_engine.evaluate_door_belief(b, loc_conf)
            if dec.action in ("TREAT_AS_WALL", "SKIP"):
                belief_s = min(belief_s, -1.0)
                blocked_by_belief = True
            elif dec.action == "ENTER":
                belief_s = max(belief_s, 1.0)
            elif dec.action == "GET_ANOTHER_VIEW":
                belief_s = max(belief_s, 0.75)

    if isinstance(vlm_choice, dict) and vlm_choice.get("ok") and not blocked_by_belief:
        vlm_pref = 0.0
        try:
            if int(vlm_choice.get("choice", 0)) == int(cand.get("id", -1)):
                vlm_pref = max(0.0, min(1.0, float(vlm_choice.get("confidence", 0.0)))) * max(0.0, min(1.0, float(loc_conf)))
        except (TypeError, ValueError):
            vlm_pref = 0.0
        # Phase 5 formula: 0.60*geo + 0.30*vlm_pref (+ belief nudge) + 0.10*info_gain
        return 0.60 * geo_s + 0.30 * (vlm_pref + 0.25 * (belief_s - 0.5)) + 0.10 * info_s

    return float(w_geo) * geo_s + float(w_belief) * belief_s + float(w_info) * info_s


class Nav2ExplorerCore:
    """Pure-Python 3-state Nav2 autonomous explorer state machine (100% unit-testable).

    States:
      - EXPLORE_FRONTIER
      - VERIFY_AND_ENTER_DOOR (door_substate: STAGING | WAIT_VLM | ENTERING)
      - RETURN_HOME
      - DONE
    """

    def __init__(
        self,
        *,
        max_duration_sec: float = 0.0,
        min_battery_soc: float = 5.0,
        no_frontier_sec_threshold: float = NO_FRONTIER_TRANSITION_SEC,
        imu_tilt_limit_deg: float = IMU_TILT_LIMIT_DEG,
        frontier_arrive_dist_m: float = FRONTIER_ARRIVE_DIST_M,
        mode: str = "belief",
        enable_periodic_vlm_dwell: bool = False,
        glass_cancel_trigger_p: float = 0.65,
        glass_cancel_clear_p: float = 0.40,
        glass_cancel_min_vlm_obs: int = 2,
        glass_cancel_cooldown_sec: float = 3.0,
        readiness_timeout_sec: float = READINESS_TIMEOUT_SEC,
        home_arrive_tol_m: float = HOME_ARRIVE_TOL_M,
        max_return_home_aborts: int = MAX_RETURN_HOME_ABORTS,
        plateau_window_sec: float = COVERAGE_PLATEAU_WINDOW_SEC,
        plateau_min_gain_m2: float = COVERAGE_PLATEAU_MIN_GAIN_M2,
        enable_coverage_plateau: bool = True,
        enable_topo_graph: bool = False,
        loop_close_dwell_sec: float = 0.0,
    ) -> None:
        self.max_duration_sec = float(max_duration_sec)  # <= 0 means UNLIMITED
        self.min_battery_soc = float(min_battery_soc)
        self.no_frontier_sec_threshold = float(no_frontier_sec_threshold)
        self.imu_tilt_limit_deg = float(imu_tilt_limit_deg)
        self.frontier_arrive_dist_m = float(frontier_arrive_dist_m)
        self.mode: str = str(mode or "belief").strip().lower()
        self.enable_periodic_vlm_dwell: bool = bool(enable_periodic_vlm_dwell)
        self.glass_cancel_trigger_p: float = float(glass_cancel_trigger_p)
        self.glass_cancel_clear_p: float = float(glass_cancel_clear_p)
        self.glass_cancel_min_vlm_obs: int = int(glass_cancel_min_vlm_obs)
        self.glass_cancel_cooldown_sec: float = float(glass_cancel_cooldown_sec)
        self.readiness_timeout_sec: float = float(readiness_timeout_sec)
        self.home_arrive_tol_m: float = float(home_arrive_tol_m)
        self.max_return_home_aborts: int = int(max_return_home_aborts)
        self.plateau_window_sec: float = float(plateau_window_sec)
        self.plateau_min_gain_m2: float = float(plateau_min_gain_m2)
        self.enable_coverage_plateau: bool = bool(enable_coverage_plateau)
        self.enable_topo_graph: bool = bool(enable_topo_graph)
        self.loop_close_dwell_sec: float = max(0.0, float(loop_close_dwell_sec))
        self.start_yaw: Optional[float] = None
        self._loop_close_align_started_mono: Optional[float] = None
        self._loop_close_dwell_since_mono: Optional[float] = None
        self.topo_graph: TopologicalBeliefGraph = TopologicalBeliefGraph()
        self._return_hop_node_id: Optional[str] = None
        self._return_hop_aborts: int = 0
        self._return_hop_retry_clear: bool = False
        self._return_skipped_nodes: set = set()
        self._plateau_defer_since: Optional[float] = None
        self._blacklist_refresh_count: int = 0

        self._ready: bool = False
        self._readiness_wait_start_mono: Optional[float] = None
        self.completed_cleanly: bool = False
        self.final_dist_to_home_m: Optional[float] = None
        self._return_home_aborts: int = 0
        self._return_home_recovery_tried: bool = False
        self._return_home_offset_xy: Optional[Tuple[float, float]] = None
        self.last_coverage: Dict[str, Any] = {"known_free_m2": 0.0, "known_occ_m2": 0.0, "frontier_cells": 0}
        self._coverage_history: List[Tuple[float, float]] = []
        self._arrived_frontiers: List[Tuple[float, float, float]] = []
        self._last_progress_mono: float = 0.0
        self._last_progress_xy: Optional[Tuple[float, float]] = None
        self._vlm_frontier_choice: Optional[Dict[str, Any]] = None
        self._vlm_chooser_wait_since: Optional[float] = None
        self._vlm_chooser_last_req_mono: float = -1e9
        self._vlm_chooser_cands: List[Dict[str, Any]] = []

        self.door_beliefs: Dict[str, DoorBelief] = {}
        self.loc_conf: float = 1.0
        self.disagreement_engine = CrossModalDisagreementEngine()
        self._glass_cancel_latched_doors: set = set()
        self._last_glass_cancel_mono: float = -1e9
        self._door_relocalize_since_mono: Optional[float] = None
        self._door_relocalize_id: Optional[int] = None

        self.state: str = "EXPLORE_FRONTIER"
        self.door_substate: str = ""
        self.start_xy: Optional[Tuple[float, float]] = None
        self.start_mono: Optional[float] = None
        self.no_frontier_since_mono: Optional[float] = None

        self.active_goal_xy: Optional[Tuple[float, float]] = None
        self.active_raw_frontier_xy: Optional[Tuple[float, float]] = None
        self.active_goal_yaw: float = 0.0
        self.active_goal_kind: str = ""  # "frontier" | "door_staging" | "door_through" | "return_home"
        self.active_goal_sent_mono: float = 0.0
        self._goal_dispatch_pose_xy: Optional[Tuple[float, float]] = None
        self.nav_busy: bool = False

        self._last_pose_xy: Optional[Tuple[float, float]] = None
        self._last_abort_pose_xy: Optional[Tuple[float, float]] = None
        self._same_spot_aborts: int = 0
        self._consec_frontier_aborts: int = 0
        self._pending_pocket_escape: bool = False
        self._last_vlm_dwell_xy: Optional[Tuple[float, float]] = None
        self._vlm_dwell_active: bool = False
        self._vlm_dwell_target_seq: int = 0
        self._vlm_dwell_start_unix: float = 0.0
        self._vlm_dwell_frame_since: float = 0.0
        self._vlm_dwell_started_mono: float = 0.0
        self._vlm_dwell_extended: bool = False

        self.visited_targets: List[Tuple[float, float]] = []
        self.visited_bins: Counter = Counter()
        self.blacklist = FrontierBlacklist()
        self.door_queue = DeferredDoorQueue()
        self.door_verifier = DoorVerifyController(staging_tol_m=DOOR_STAGING_TOL_M)
        self.active_door: Optional[Dict[str, Any]] = None
        self.active_door_staging: Optional[Tuple[float, float, float]] = None
        self.active_door_through: Optional[Tuple[float, float, float]] = None
        self.active_door_staging_since: float = 0.0
        self._door_view_shift_done: bool = False
        self.return_reason: str = ""
        self.known_open_ids: Optional[set] = None
        self.known_closed_xys: List[Tuple[float, float]] = []
        self.person_yield_since_mono: Optional[float] = None
        self.frontiers_dispatched: int = 0
        self.frontiers_arrived: int = 0
        self.frontiers_blacklisted: int = 0
        self.last_status_banner: str = "EXPLORE_FRONTIER"

    def record_pose(self, pose_xy: Tuple[float, float], now_mono: float) -> Optional[Tuple[int, Tuple[float, float]]]:
        """Update start_xy, 1m visit bins, and T1..Tk visited targets."""
        rx, ry = float(pose_xy[0]), float(pose_xy[1])
        self._last_pose_xy = (rx, ry)
        if self.start_xy is None:
            self.start_xy = (rx, ry)
        if self.start_mono is None:
            self.start_mono = float(now_mono)
        if self._last_abort_pose_xy is not None:
            if math.hypot(rx - self._last_abort_pose_xy[0], ry - self._last_abort_pose_xy[1]) >= 0.50:
                self._same_spot_aborts = 0
                self._consec_frontier_aborts = 0
                self._last_abort_pose_xy = None
        bx, by = int(math.floor(rx)), int(math.floor(ry))
        self.visited_bins[(bx, by)] += 1
        if not self.visited_targets or all(
            math.hypot(rx - tx, ry - ty) >= VISITED_TARGET_SPACING_M for tx, ty in self.visited_targets
        ):
            self.visited_targets.append((rx, ry))
            return len(self.visited_targets), (rx, ry)
        return None

    def enqueue_door_candidate(
        self,
        door_xy: Tuple[float, float],
        approach_xy: Tuple[float, float],
        *,
        door_id: Optional[int] = None,
        gap_width_m: float = 1.0,
        door_normal_yaw: Optional[float] = None,
        source: str = "lidar_opening",
        now_mono: float = 0.0,
        missing_map_ratio: float = 0.6,
        needs_vlm_verify: bool = True,
    ) -> Optional[int]:
        """Queue a side opening/door for VLM verification + entry with strict position dedup & wall-break cap."""
        dx, dy = float(door_xy[0]), float(door_xy[1])
        # Strict position-only dedup regardless of normal jitter (prevents #2/#3, #23/#26 duplicates)
        existing = list(getattr(self.door_queue, "_entries", []))
        for e in existing:
            ex, ey = float(e["door_xy"][0]), float(e["door_xy"][1])
            if math.hypot(dx - ex, dy - ey) <= DOOR_POS_DEDUP_M:
                return None

        # Never queue a door/gap on top of a confirmed glass/closed door belief or physically bumped glass wall
        if self.mode != "baseline":
            for b in self.door_beliefs.values():
                if (
                    (b.p_glass >= self.glass_cancel_trigger_p and int(b.n_vlm_obs) >= self.glass_cancel_min_vlm_obs)
                    or (b.p_open <= 0.30 and int(b.n_vlm_obs) >= 2)
                ) and math.hypot(dx - b.xy[0], dy - b.xy[1]) <= 1.80:
                    return None
            for cx, cy in self.known_closed_xys:
                if math.hypot(dx - float(cx), dy - float(cy)) <= 1.60:
                    return None

        # Filter and cap noisy map_wall_break candidates so chair-leg gaps don't flood the queue
        if str(source) == "map_wall_break":
            w_m = float(gap_width_m)
            if not (0.72 <= w_m <= 1.35):
                return None
            pending_wb = sum(
                1
                for e in existing
                if e.get("status") == "queued" and str(e.get("source", "")) == "map_wall_break"
            )
            if pending_wb >= MAX_PENDING_WALL_BREAK_DOORS:
                return None

        staging, through = compute_door_staging_and_through((dx, dy), approach_xy, approach_xy)
        nyaw = float(door_normal_yaw) if door_normal_yaw is not None else float(staging[2])
        rec, ev = self.door_queue.enqueue(
            door_xy=(dx, dy),
            target_xy=(through[0], through[1]),
            approach_xy=(staging[0], staging[1]),
            door_normal_yaw=nyaw,
            door_id=door_id,
            door_width_m=float(gap_width_m),
            dist_m=math.hypot(dx - float(approach_xy[0]), dy - float(approach_xy[1])),
            reachable_at_queue=True,
            needs_vlm_verify=bool(needs_vlm_verify),
        )
        if rec is None or ev is None:
            return None
        rec["source"] = str(source)
        rec["missing_map_ratio"] = float(missing_map_ratio)
        return int(rec.get("queue_id", 0))

    def ingest_vlm_beliefs(self, scene_dict: Dict[str, Any]) -> None:
        """Ingest persistent DoorBeliefs and localization confidence from /go2/vlm/scene."""
        if not isinstance(scene_dict, dict):
            return
        if "loc_conf" in scene_dict:
            try:
                self.loc_conf = max(0.0, min(1.0, float(scene_dict["loc_conf"])))
            except (TypeError, ValueError):
                pass
        beliefs_raw = scene_dict.get("beliefs")
        if isinstance(beliefs_raw, dict):
            for d in beliefs_raw.get("doors") or []:
                if isinstance(d, dict) and d.get("door_id"):
                    b = DoorBelief.from_dict(d)
                    self.door_beliefs[b.door_id] = b
                    # Hysteresis clear: unlatch only when p_glass drops below clear threshold
                    if b.door_id in self._glass_cancel_latched_doors and b.p_glass <= self.glass_cancel_clear_p:
                        self._glass_cancel_latched_doors.discard(b.door_id)
                    if b.p_glass >= self.glass_cancel_trigger_p and int(b.n_vlm_obs) >= self.glass_cancel_min_vlm_obs:
                        self._purge_queued_doors_near(
                            b.xy,
                            1.80,
                            "belief_glass_wall",
                            preserve_open_below_p_glass=(None if b.p_glass >= 0.85 else True),
                        )
        f_choice = scene_dict.get("frontier_choice")
        if isinstance(f_choice, dict) and f_choice.get("ok"):
            self._vlm_frontier_choice = dict(f_choice)

    def _purge_queued_doors_near(
        self,
        xy: Tuple[float, float],
        radius_m: float,
        reason: str,
        *,
        preserve_open_below_p_glass: Optional[bool] = None,
    ) -> int:
        """Immediately fail any queued/active door entry within radius_m of a confirmed glass/closed barrier."""
        px, py = float(xy[0]), float(xy[1])
        purged = 0
        for e in list(getattr(self.door_queue, "_entries", [])):
            if e.get("status") not in ("queued", "active"):
                continue
            if preserve_open_below_p_glass and e.get("door_id") in self.known_open_ids:
                continue
            dxy = e.get("door_xy")
            if dxy is None or len(dxy) < 2:
                continue
            if math.hypot(float(dxy[0]) - px, float(dxy[1]) - py) <= float(radius_m):
                qid = int(e["queue_id"])
                self.door_queue.mark_failed(qid, str(reason))
                if self.active_door is not None and int(self.active_door.get("queue_id", -1)) == qid:
                    self.active_door = None
                    self.active_door_staging = None
                    self.active_door_through = None
                    self.active_door_staging_since = 0.0
                    self.door_substate = ""
                    self.door_verifier.reset()
                purged += 1
        return purged

    def _record_confirmed_glass_barrier(
        self,
        wall_xy: Tuple[float, float],
        approach_xy: Tuple[float, float],
        now_mono: float,
        reason: str = "physical_glass_bump",
    ) -> DoorBelief:
        """Persist a physically proven glass barrier in door_beliefs, known_closed_xys, door_queue, and topo_graph."""
        wx, wy = round(float(wall_xy[0]), 3), round(float(wall_xy[1]), 3)
        ax, ay = round(float(approach_xy[0]), 3), round(float(approach_xy[1]), 3)
        b = self._find_door_belief_near((wx, wy), radius_m=1.60)
        if b is None:
            did = f"glass_bump_{len(self.door_beliefs) + 1}"
            b = DoorBelief(door_id=did, xy=(wx, wy), approach_xy=(ax, ay))
            self.door_beliefs[did] = b
        else:
            b.approach_xy = (ax, ay)
        for _ in range(2):
            b.update(
                vlm_state="glass",
                vlm_conf=1.0,
                lidar_sees_gap=True,
                loc_conf=1.0,
                robot_xy=(ax, ay),
            )
        if all(math.hypot(wx - float(cx), wy - float(cy)) >= 0.50 for cx, cy in self.known_closed_xys):
            self.known_closed_xys.append((wx, wy))
        self._purge_queued_doors_near((wx, wy), 2.20, reason)
        self.blacklist.record_failure((wx, wy), float(now_mono))
        if self.mode != "baseline":
            self.topo_graph.sync_door_beliefs(self.door_beliefs, (ax, ay), float(now_mono))
        return b

    def _find_door_belief_near(self, xy: Tuple[float, float], radius_m: float = 1.60) -> Optional[DoorBelief]:
        px, py = float(xy[0]), float(xy[1])
        best: Optional[DoorBelief] = None
        best_d = float(radius_m)
        for b in self.door_beliefs.values():
            d = math.hypot(px - b.xy[0], py - b.xy[1])
            if d <= best_d:
                best_d = d
                best = b
        return best

    def ingest_vlm_scene_doors(
        self,
        vlm_scene: Optional[Dict[str, Any]],
        robot_xy: Tuple[float, float],
        now_mono: float,
    ) -> List[int]:
        """Sync known_open_doors & closed doors from /go2/vlm/scene into DeferredDoorQueue."""
        if not isinstance(vlm_scene, dict):
            return []
        added_ids: List[int] = []
        if "known_open_doors" in vlm_scene:
            open_list = vlm_scene.get("known_open_doors") or []
            self.known_open_ids = {int(d["id"]) for d in open_list if isinstance(d, dict) and "id" in d}
            for d in open_list:
                if not isinstance(d, dict):
                    continue
                pos = d.get("position_xy") or d.get("pos") or d.get("door_xy")
                if not pos or len(pos) < 2:
                    continue
                app = d.get("approach_xy") or d.get("approach_pos") or robot_xy
                did = int(d["id"]) if "id" in d else None
                qid = self.enqueue_door_candidate(
                    (float(pos[0]), float(pos[1])),
                    (float(app[0]), float(app[1])),
                    door_id=did,
                    gap_width_m=float(d.get("width_m", 1.0)),
                    source="vlm_open_door",
                    now_mono=now_mono,
                    needs_vlm_verify=True,
                )
                if qid is not None:
                    added_ids.append(qid)
        closed_list = vlm_scene.get("known_closed_doors") or []
        if closed_list:
            closed_pts: List[Tuple[float, float]] = []
            for c in closed_list:
                if not isinstance(c, dict):
                    continue
                cpos = c.get("position_xy") or c.get("pos") or c.get("door_xy")
                if cpos and len(cpos) >= 2:
                    closed_pts.append((float(cpos[0]), float(cpos[1])))
            self.known_closed_xys = closed_pts
        return added_ids

    def get_summary(self, now_mono: float) -> Dict[str, Any]:
        """Return a structured post-run coverage and door-lifecycle summary."""
        entries = list(getattr(self.door_queue, "_entries", []))
        entered = [e for e in entries if e.get("status") == "entered"]
        failed = [e for e in entries if e.get("status") == "failed"]
        queued = [e for e in entries if e.get("status") in ("queued", "active")]
        elapsed = (float(now_mono) - self.start_mono) if self.start_mono is not None else 0.0
        return {
            "state": self.state,
            "mode": self.mode,
            "return_reason": self.return_reason,
            "completed_cleanly": bool(self.completed_cleanly),
            "final_dist_to_home_m": self.final_dist_to_home_m,
            "return_home_aborts": int(self._return_home_aborts),
            "known_free_m2": float(self.last_coverage.get("known_free_m2", 0.0)),
            "known_occ_m2": float(self.last_coverage.get("known_occ_m2", 0.0)),
            "frontier_cells_remaining": int(self.last_coverage.get("frontier_cells", 0)),
            "elapsed_sec": round(elapsed, 1),
            "visited_targets_count": len(self.visited_targets),
            "visited_1m_bins": len(self.visited_bins),
            "frontiers_dispatched": self.frontiers_dispatched,
            "frontiers_arrived": self.frontiers_arrived,
            "frontiers_blacklisted": self.frontiers_blacklisted,
            "doors_total": len(entries),
            "doors_entered": len(entered),
            "doors_failed": len(failed),
            "doors_pending": len(queued),
            "door_outcomes": [
                {
                    "queue_id": e.get("queue_id"),
                    "door_xy": [round(float(e["door_xy"][0]), 2), round(float(e["door_xy"][1]), 2)],
                    "source": e.get("source", "unknown"),
                    "status": e.get("status"),
                    "fail_reason": e.get("fail_reason", ""),
                }
                for e in entries
            ],
        }

    def on_nav_result(
        self,
        status: str,
        now_mono: float,
        pose_xy: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Handle Nav2 NavigateToPose terminal result: 'SUCCEEDED' | 'ABORTED' | 'CANCELED'."""
        self.nav_busy = False
        kind = self.active_goal_kind
        goal_xy = self.active_goal_xy
        raw_xy = self.active_raw_frontier_xy
        self.active_goal_xy = None
        self.active_raw_frontier_xy = None
        self.active_goal_kind = ""
        cur_pose = pose_xy if pose_xy is not None else self._last_pose_xy

        if status == "SUCCEEDED":
            self._same_spot_aborts = 0
            self._consec_frontier_aborts = 0
            self._last_abort_pose_xy = None
            if kind == "return_home":
                self._return_hop_aborts = 0
                self._return_hop_retry_clear = False
                dist_h = (
                    math.hypot(cur_pose[0] - self.start_xy[0], cur_pose[1] - self.start_xy[1])
                    if (cur_pose is not None and self.start_xy is not None)
                    else 0.0
                )
                if dist_h <= self.home_arrive_tol_m:
                    if self.loop_close_dwell_sec > 0.0 and self._loop_close_dwell_since_mono is None:
                        return {"event": "RETURN_HOME_ARRIVED_WAIT_LOOP_CLOSE", "dist_to_home_m": round(dist_h, 2)}
                    self.state = "DONE"
                    self.final_dist_to_home_m = round(dist_h, 2)
                    self.completed_cleanly = self.return_reason in ("all_frontiers_and_doors_mapped", "coverage_plateau_mapped")
                    return {"event": "RETURN_HOME_ARRIVED", "dist_to_home_m": self.final_dist_to_home_m}
                if self.enable_topo_graph and self._return_hop_node_id is not None:
                    hop_done = self._return_hop_node_id
                    self._return_hop_node_id = None
                    return {"event": "RETURN_HOME_HOP_ARRIVED", "hop_node_id": hop_done, "dist_to_home_m": round(dist_h, 2)}
                return {"event": "RETURN_HOME_NOT_AT_HOME", "dist_to_home_m": round(dist_h, 2)}
            if kind == "door_staging" and self.state == "VERIFY_AND_ENTER_DOOR":
                self.door_substate = "WAIT_VLM"
                return {"event": "DOOR_STAGING_ARRIVED"}
            if kind == "door_view_shift" and self.state == "VERIFY_AND_ENTER_DOOR":
                self._door_view_shift_done = True
                return {"event": "DOOR_VIEW_SHIFT_ARRIVED"}
            if kind == "door_through" and self.state == "VERIFY_AND_ENTER_DOOR":
                if self.active_door is not None:
                    self.door_queue.mark_entered(int(self.active_door["queue_id"]))
                door_id = int(self.active_door["queue_id"]) if self.active_door else -1
                self.active_door = None
                self.active_door_staging = None
                self.active_door_through = None
                self.door_substate = ""
                self.door_verifier.reset()
                # Immediately explore the new room we just entered!
                self.state = "EXPLORE_FRONTIER"
                self.no_frontier_since_mono = None
                return {"event": "DOOR_ENTERED", "door_id": door_id}
            if kind == "frontier":
                elapsed_goal = float(now_mono) - float(self.active_goal_sent_mono)
                moved_m = (
                    math.hypot(cur_pose[0] - self._goal_dispatch_pose_xy[0], cur_pose[1] - self._goal_dispatch_pose_xy[1])
                    if (cur_pose is not None and self._goal_dispatch_pose_xy is not None)
                    else 999.0
                )
                # Prevent 0.3 s pullback-on-self spin loops: if Nav2 succeeded immediately without moving,
                # blacklist this frontier so Go2 moves on to the next unexplored region!
                if elapsed_goal < 2.0 and moved_m < 0.45 and goal_xy is not None:
                    self.blacklist.record_failure(goal_xy, float(now_mono))
                    if raw_xy is not None:
                        self.blacklist.record_failure(raw_xy, float(now_mono))
                    self.frontiers_blacklisted += 1
                    return {"event": "FRONTIER_ARRIVED_NO_PROGRESS_BLACKLISTED", "xy": goal_xy}
                self.frontiers_arrived += 1
                if goal_xy is not None:
                    self._arrived_frontiers.append((float(goal_xy[0]), float(goal_xy[1]), float(now_mono)))
                    if len(self._arrived_frontiers) > 40:
                        self._arrived_frontiers = self._arrived_frontiers[-40:]
            return {"event": "FRONTIER_ARRIVED"}

        # ABORTED or CANCELED
        if kind == "frontier" and goal_xy is not None and status == "ABORTED":
            # Blacklist both the pulled-back goal and raw frontier cell so we never retry either
            self.blacklist.record_failure(goal_xy, float(now_mono))
            if raw_xy is not None and math.hypot(raw_xy[0] - goal_xy[0], raw_xy[1] - goal_xy[1]) > 0.15:
                self.blacklist.record_failure(raw_xy, float(now_mono))
            self.frontiers_blacklisted += 1
            self._consec_frontier_aborts += 1
            if cur_pose is not None:
                if (
                    self._last_abort_pose_xy is not None
                    and math.hypot(cur_pose[0] - self._last_abort_pose_xy[0], cur_pose[1] - self._last_abort_pose_xy[1])
                    <= STUCK_ABORT_SAME_SPOT_M
                ):
                    self._same_spot_aborts += 1
                else:
                    self._same_spot_aborts = 1
                    self._last_abort_pose_xy = (float(cur_pose[0]), float(cur_pose[1]))
                if self._same_spot_aborts >= STUCK_ABORT_TRIGGER_COUNT:
                    self._pending_pocket_escape = True
                    self._same_spot_aborts = 0
            return {"event": "FRONTIER_BLACKLISTED", "xy": goal_xy}

        if kind == "door_view_shift" and self.state == "VERIFY_AND_ENTER_DOOR" and status == "ABORTED":
            # Even if Nav2 couldn't complete the lateral view shift, proceed directly to VLM View #2
            self._door_view_shift_done = True
            return {"event": "DOOR_VIEW_SHIFT_ABORTED_PROCEED_VLM"}

        if kind in ("door_staging", "door_through") and self.active_door is not None and status == "ABORTED":
            did = int(self.active_door["queue_id"])
            retries = int(self.active_door.get("retries", 0)) + 1
            self.active_door["retries"] = retries
            if retries >= DOOR_MAX_RETRIES:
                self.door_queue.mark_failed(did, f"nav_abort_{kind}")
                self.active_door = None
                self.active_door_staging = None
                self.active_door_through = None
                self.door_substate = ""
                self.door_verifier.reset()
                return {"event": "DOOR_FAILED", "door_id": did, "reason": f"nav_abort_{kind}"}
            # Re-attempt staging cleanly with a fresh staging timer
            self.door_substate = "STAGING"
            self.active_door_staging_since = float(now_mono)
            return {"event": "DOOR_RETRY", "door_id": did, "retries": retries}

        if kind == "return_home" and status == "ABORTED":
            self._return_home_aborts += 1
            if self.enable_topo_graph:
                self._return_hop_aborts += 1
                if self._return_hop_aborts == 1:
                    # Hop abort #1: clear costmaps, snap hop to free space, and retry once
                    self._return_hop_retry_clear = True
                elif self._return_hop_aborts >= 2 and self._return_hop_node_id is not None:
                    # Hop abort #2+: penalize edge so Dijkstra reroutes; on #3+ skip this node
                    if cur_pose is not None:
                        self.topo_graph.record_hop_failure(cur_pose, self._return_hop_node_id, float(now_mono))
                    if self._return_hop_aborts >= 3 and self._return_hop_node_id != self.topo_graph.home_node_id:
                        self._return_skipped_nodes.add(self._return_hop_node_id)
                        self._return_hop_aborts = 0
                    self._return_hop_node_id = None
            return {"event": "RETURN_HOME_ABORTED", "aborts": self._return_home_aborts}

        return {"event": f"NAV_{status}"}

    def step(
        self,
        *,
        pose: Tuple[float, float, float],
        now_mono: float,
        grid_data: Optional[Sequence[int]],
        grid_width: int,
        grid_height: int,
        grid_resolution: float,
        grid_origin_xy: Tuple[float, float],
        tilt_deg: float = 0.0,
        overhead_alert: bool = False,
        rear_blocked: bool = False,
        forward_stall: bool = False,
        forward_stall_reason: str = "glass_bump_stall",
        battery_soc: Optional[float] = None,
        vlm_seq: int = 0,
        vlm_capture_unix: Optional[float] = None,
        now_unix: Optional[float] = None,
        vlm_guidance: Optional[Dict[str, Any]] = None,
        pending_hold_count: int = 0,
        doorway_gap: Optional[Dict[str, Any]] = None,
        preferred_lidar_bearing_rad: Optional[float] = None,
        vlm_available: bool = True,
        scan_consistency: float = 1.0,
        tf_map_ok: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate one control tick and return the exact action for the ROS 2 node."""
        rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
        vg = vlm_guidance or {}

        if self.state == "DONE":
            self.last_status_banner = "DONE"
            return {"action": "DONE", "reason": self.return_reason or "mapping_complete"}

        # 0. READINESS GATE: never record start_xy or send goals before map->base_link TF
        #    and map bounds contain Go2! Times out cleanly instead of waiting forever.
        if not self._ready:
            has_map = (
                grid_data is not None
                and grid_width >= 4
                and grid_height >= 4
                and grid_resolution > 0.0
            )
            in_bounds = (
                has_map
                and is_pose_inside_map_bounds((rx, ry), grid_width, grid_height, grid_resolution, grid_origin_xy)
            )
            if bool(tf_map_ok) and in_bounds:
                self._ready = True
                if self.start_yaw is None:
                    self.start_yaw = float(ryaw)
            else:
                if self._readiness_wait_start_mono is None:
                    self._readiness_wait_start_mono = float(now_mono)
                waited = float(now_mono) - self._readiness_wait_start_mono
                if waited >= self.readiness_timeout_sec:
                    self.state = "DONE"
                    self.completed_cleanly = False
                    self.return_reason = "readiness_timeout"
                    self.last_status_banner = "READINESS_TIMEOUT"
                    return {
                        "action": "DONE",
                        "reason": f"readiness_timeout ({waited:.1f}s; tf_ok={bool(tf_map_ok)}, map={grid_width}x{grid_height}, in_bounds={in_bounds})",
                    }
                self.last_status_banner = "WAIT_MAP_AND_TF"
                return {
                    "action": "WAIT_READY",
                    "reason": f"WAIT_MAP_AND_TF ({waited:.1f}s; tf_ok={bool(tf_map_ok)}, map={grid_width}x{grid_height}, in_bounds={in_bounds})",
                }

        self.record_pose((rx, ry), now_mono)
        self.topo_graph.record_robot_pose((rx, ry), now_mono)
        if self.mode != "baseline" and self.door_beliefs:
            self.topo_graph.sync_door_beliefs(self.door_beliefs, (rx, ry), now_mono)
        if grid_data is not None and grid_width >= 3 and grid_height >= 3 and grid_resolution > 0.0:
            self.last_coverage = compute_map_coverage_stats(grid_data, grid_width, grid_height, grid_resolution)

        # 1. HARD SAFETY GUARDS (always outrank Nav2!)
        if abs(float(tilt_deg)) >= self.imu_tilt_limit_deg:
            self.nav_busy = False
            if self.state == "VERIFY_AND_ENTER_DOOR" and self.active_door is not None:
                tilts = int(self.active_door.get("tilt_aborts", 0)) + 1
                self.active_door["tilt_aborts"] = tilts
                if tilts >= DOOR_MAX_TILT_ABORTS:
                    self._fail_active_door("imu_tilt_limit")
            self.last_status_banner = f"IMU_TILT_GUARD ({tilt_deg:.1f}deg)"
            return {"action": "EMERGENCY_STOP", "reason": f"IMU_TILT_GUARD ({tilt_deg:.1f}deg)"}

        if overhead_alert:
            if self.active_goal_xy is not None and self.active_goal_kind == "frontier":
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                self.frontiers_blacklisted += 1
            if self.state == "VERIFY_AND_ENTER_DOOR" and self.active_door is not None:
                self._fail_active_door("overhead_canopy")
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_goal_kind = ""
            self.last_status_banner = "OVERHEAD_CANOPY_GUARD"
            return {"action": "OVERHEAD_ABORT", "reason": "OVERHEAD_CANOPY_GUARD", "escape_vx": OVERHEAD_BACKUP_VX}

        # 1a. PROPRIOCEPTIVE REAR CONTACT/STALL -> stop reversing, step FORWARD cleanly, and plan a new path!
        if rear_blocked:
            if self.active_goal_xy is not None and self.active_goal_kind == "frontier":
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                self.frontiers_blacklisted += 1
            if self.state == "VERIFY_AND_ENTER_DOOR" and self.active_door is not None:
                self._fail_active_door("rear_contact_stall")
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_goal_kind = ""
            self.last_status_banner = "REAR_BLOCKED_STEP_FWD"
            return {
                "action": "REAR_BLOCKED_REPLAN",
                "reason": "REAR_CONTACT_STALL_STEP_FWD",
                "escape_vx": ESCAPE_STEP_VX,
            }

        # 1b. PHYSICAL FORWARD STALL -> step BACKWARD cleanly and form a different route!
        #     (If front LiDAR was clear -> proves GLASS DOOR/WALL and stamps wide GLASS_CLOSED virtual wall!)
        if forward_stall:
            if self.active_goal_xy is not None and self.active_goal_kind == "frontier":
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                if self.active_raw_frontier_xy is not None:
                    self.blacklist.record_failure(self.active_raw_frontier_xy, float(now_mono))
                self.frontiers_blacklisted += 1
            is_glass = str(forward_stall_reason or "glass_bump_stall") == "glass_bump_stall"
            if self.state == "VERIFY_AND_ENTER_DOOR" and self.active_door is not None:
                self._fail_active_door("glass_bump" if is_glass else "front_legs_stall")
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_raw_frontier_xy = None
            self.active_goal_kind = ""
            if is_glass:
                wall_x = rx + 0.50 * math.cos(ryaw)
                wall_y = ry + 0.50 * math.sin(ryaw)
                # Immediately update local DoorBelief, purge queued doors (e.g. GAP #7), and block future frontiers
                self._record_confirmed_glass_barrier(
                    (wall_x, wall_y), (rx, ry), float(now_mono), reason="physical_glass_bump"
                )
                self.last_status_banner = "GLASS_BUMP_STEP_BACK"
                return {
                    "action": "GLASS_BUMP_PROVEN",
                    "reason": "PHYSICAL_GLASS_BARRIER_PROVEN",
                    "escape_vx": -ESCAPE_STEP_VX,
                    "mark_closed_door": {
                        "door_xy": [round(wall_x, 2), round(wall_y, 2)],
                        "approach_xy": [round(rx, 2), round(ry, 2)],
                        "kind": "GLASS_CLOSED",
                    },
                }
            self.last_status_banner = "FRONT_STALL_STEP_BACK"
            return {
                "action": "FRONT_STALL_ESCAPE",
                "reason": "FRONT_LEGS_STALL_STEP_BACK",
                "escape_vx": -ESCAPE_STEP_VX,
            }

        # 1c. BELIEF-DRIVEN MID-DRIVE GLASS DOOR CANCEL WITH HYSTERESIS
        # Triggers only when p_glass >= glass_cancel_trigger_p (0.65) AND n_vlm_obs >= 2,
        # latching until p_glass <= glass_cancel_clear_p (0.40) with a cooldown so a single noisy frame
        # never chatter-cancels Nav2 mid-drive!
        if (
            self.mode != "baseline"
            and self.state == "EXPLORE_FRONTIER"
            and self.active_goal_xy is not None
            and self.active_goal_kind == "frontier"
        ):
            for did_b, b in list(self.door_beliefs.items()):
                if did_b in self._glass_cancel_latched_doors and b.p_glass <= self.glass_cancel_clear_p:
                    self._glass_cancel_latched_doors.discard(did_b)
                if b.p_glass >= self.glass_cancel_trigger_p and b.n_vlm_obs >= self.glass_cancel_min_vlm_obs:
                    # Only cancel mid-drive if the glass door is actually nearby (<= 3.5 m ahead)
                    # AND the active goal crosses onto the glass-blocked side (not escaping down the corridor!).
                    dist_to_door = math.hypot(b.xy[0] - rx, b.xy[1] - ry)
                    if dist_to_door <= 3.5 and _ray_crosses_glass_door(
                        b, (rx, ry), self.active_goal_xy, seg_tol_m=1.15, goal_tol_m=1.50
                    ):
                        already_latched = did_b in self._glass_cancel_latched_doors
                        cooldown_ok = (float(now_mono) - self._last_glass_cancel_mono) >= self.glass_cancel_cooldown_sec
                        if (not already_latched) or cooldown_ok:
                            self._glass_cancel_latched_doors.add(did_b)
                            self._last_glass_cancel_mono = float(now_mono)
                            self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                            if self.active_raw_frontier_xy is not None:
                                self.blacklist.record_failure(self.active_raw_frontier_xy, float(now_mono))
                            self._purge_queued_doors_near(b.xy, 2.0, "belief_glass_wall")
                            self.frontiers_blacklisted += 1
                            self.nav_busy = False
                            self.active_goal_xy = None
                            self.active_raw_frontier_xy = None
                            self.active_goal_kind = ""
                            self.last_status_banner = "BELIEF_GLASS_WALL_CANCEL"
                            return {
                                "action": "GLASS_BARRIER_STOP",
                                "reason": f"BELIEF_GLASS_HYSTERESIS_CANCEL ({did_b}, p_glass={b.p_glass:.2f}, n={b.n_vlm_obs})",
                                "mark_closed_door": {
                                    "door_xy": [round(b.xy[0], 2), round(b.xy[1], 2)],
                                    "approach_xy": [round(rx, 2), round(ry, 2)],
                                    "kind": "GLASS_CLOSED",
                                },
                            }

        # 1c-legacy. ACTIVE VLM CLOSED / GLASS DOOR SHIELD DURING EXPLORE_FRONTIER (fallback when no DoorBelief yet)
        # When Qwen3-VL sees a closed or glass door ahead AND Go2's active frontier lies in that forward cone,
        # stop immediately, stamp a wide virtual wall on /go2/fused_map, blacklist that frontier, and reroute!
        if (
            self.mode != "baseline"
            and self.state == "EXPLORE_FRONTIER"
            and (vg.get("glass_door_ahead") or vg.get("closed_door_ahead"))
            and self.active_goal_xy is not None
            and self.active_goal_kind == "frontier"
            and not self.door_beliefs
        ):
            goal_bearing = wrap_pi(math.atan2(self.active_goal_xy[1] - ry, self.active_goal_xy[0] - rx) - ryaw)
            if abs(goal_bearing) <= math.radians(50.0):
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                self.frontiers_blacklisted += 1
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_goal_kind = ""
                est_d = 1.35 if vg.get("glass_door_ahead") else 1.50
                wall_x = rx + est_d * math.cos(ryaw)
                wall_y = ry + est_d * math.sin(ryaw)
                kind = "GLASS_CLOSED" if vg.get("glass_door_ahead") else "CLOSED_DOOR"
                self.last_status_banner = f"VLM_{kind}_SHIELD"
                return {
                    "action": "GLASS_BARRIER_STOP",
                    "reason": f"VLM_{kind}_AHEAD_REPLAN",
                    "mark_closed_door": {
                        "door_xy": [round(wall_x, 2), round(wall_y, 2)],
                        "approach_xy": [round(rx, 2), round(ry, 2)],
                        "kind": kind,
                    },
                }

        # 1d. LIVE VLM HAZARD STOP & DIRECT PERSON YIELD (disabled in baseline mode)
        if self.mode != "baseline" and vg.get("hazard_stop"):
            if self.active_goal_xy is not None and self.active_goal_kind == "frontier":
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                self.frontiers_blacklisted += 1
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_goal_kind = ""
            self.last_status_banner = "VLM_HAZARD_HOLD"
            return {"action": "VLM_HAZARD_HOLD", "reason": "VLM_HAZARD_STOP"}

        if self.mode != "baseline" and vg.get("person_blocking"):
            if self.person_yield_since_mono is None:
                self.person_yield_since_mono = float(now_mono)
            if (float(now_mono) - self.person_yield_since_mono) < PERSON_YIELD_MAX_SEC:
                self.nav_busy = False
                self.last_status_banner = "VLM_PERSON_YIELD"
                return {"action": "VLM_PERSON_YIELD", "reason": "VLM_PERSON_BLOCKING"}
        else:
            self.person_yield_since_mono = None

        # 1e. CONDITIONAL STUCK-IN-POCKET ESCAPE (ONLY after >= 2 same-spot Nav2 aborts/timeouts!)
        if self._pending_pocket_escape and self.state in ("EXPLORE_FRONTIER", "VERIFY_AND_ENTER_DOOR"):
            self._pending_pocket_escape = False
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_raw_frontier_xy = None
            self.active_goal_kind = ""
            self.last_status_banner = "STUCK_POCKET_ESCAPE"
            return {
                "action": "STUCK_POCKET_ESCAPE",
                "reason": "STUCK_POCKET_PULLBACK_TURN",
                "escape_vx": -0.18,
                "turn_sec": 1.10,
            }

        # 2. GLOBAL LOW-BATTERY RETURN (< 5% SoC) OR OPTIONAL TIME BUDGET (if > 0)
        if self.state != "RETURN_HOME":
            if battery_soc is not None and float(battery_soc) < self.min_battery_soc:
                self.return_reason = f"low_battery ({battery_soc:.1f}% < {self.min_battery_soc:.1f}%)"
                self._enter_return_home()
            elif self.max_duration_sec > 0.0 and self.start_mono is not None:
                elapsed = float(now_mono) - self.start_mono
                if elapsed >= self.max_duration_sec:
                    self.return_reason = f"max_duration ({elapsed:.0f}s >= {self.max_duration_sec:.0f}s)"
                    self._enter_return_home()

        # 3. STATE: RETURN_HOME (honest arrival check + 1 costmap-clear/offset recovery + abort cap)
        if self.state == "RETURN_HOME":
            dist_h = (
                math.hypot(rx - self.start_xy[0], ry - self.start_xy[1])
                if self.start_xy is not None
                else 0.0
            )
            if should_close_loop_return(True, False, (rx, ry), self.start_xy, close_radius_m=self.home_arrive_tol_m):
                # Optional final start_yaw alignment + stationary dwell so front-only L1 LiDAR
                # re-observes the start corridor and lets slam_toolbox snap loop closure before saving!
                if self.loop_close_dwell_sec > 0.0:
                    yaw_err = abs(wrap_pi((self.start_yaw if self.start_yaw is not None else ryaw) - ryaw))
                    if yaw_err > 0.45 and self._loop_close_dwell_since_mono is None:
                        if self._loop_close_align_started_mono is None:
                            self._loop_close_align_started_mono = float(now_mono)
                            self.active_goal_xy = (rx, ry)
                            self.active_goal_yaw = float(self.start_yaw if self.start_yaw is not None else ryaw)
                            self.active_goal_kind = "return_home"
                            self.nav_busy = True
                            return {
                                "action": "NAV_TO_POSE",
                                "kind": "return_home",
                                "xy": (rx, ry),
                                "yaw": self.active_goal_yaw,
                                "reason": f"LOOP_CLOSE_ALIGN_START_YAW (err={math.degrees(yaw_err):.0f}deg)",
                            }
                        if (float(now_mono) - self._loop_close_align_started_mono) < 6.0 and self.nav_busy:
                            return {
                                "action": "WAIT_NAV",
                                "reason": f"LOOP_CLOSE_ALIGN_WAIT (err={math.degrees(yaw_err):.0f}deg)",
                            }
                    if self._loop_close_dwell_since_mono is None:
                        self._loop_close_dwell_since_mono = float(now_mono)
                        self.nav_busy = False
                        self.active_goal_xy = None
                        self.active_goal_kind = ""
                        return {
                            "action": "CANCEL_NAV",
                            "reason": f"LOOP_CLOSE_DWELL_START ({self.loop_close_dwell_sec:.1f}s)",
                        }
                    dwelled = float(now_mono) - self._loop_close_dwell_since_mono
                    if dwelled < self.loop_close_dwell_sec:
                        return {
                            "action": "IDLE",
                            "reason": f"LOOP_CLOSE_DWELL ({dwelled:.1f}/{self.loop_close_dwell_sec:.1f}s)",
                        }
                self.state = "DONE"
                self.nav_busy = False
                self.final_dist_to_home_m = round(dist_h, 2)
                self.completed_cleanly = self.return_reason in ("all_frontiers_and_doors_mapped", "coverage_plateau_mapped")
                return {
                    "action": "DONE",
                    "reason": f"returned_home (dist_to_home={dist_h:.2f}m, {self.return_reason})",
                }
            if self._return_home_aborts >= self.max_return_home_aborts:
                self.state = "DONE"
                self.nav_busy = False
                self.final_dist_to_home_m = round(dist_h, 2)
                self.completed_cleanly = False
                return {
                    "action": "DONE",
                    "reason": (
                        f"incomplete_return_home_failed (dist_to_home={dist_h:.2f}m, "
                        f"aborts={self._return_home_aborts}, {self.return_reason})"
                    ),
                }
            if self.enable_topo_graph:
                if self._return_hop_retry_clear:
                    self._return_hop_retry_clear = False
                    self.nav_busy = False
                    return {
                        "action": "CLEAR_COSTMAPS_AND_RETRY_HOME",
                        "reason": f"RETURN_HOME_HOP_RETRY_CLEAR (aborts={self._return_home_aborts}, dist={dist_h:.2f}m)",
                    }
                if not self.nav_busy and self.start_xy is not None:
                    def _is_occ(xy_pt: Tuple[float, float]) -> bool:
                        if grid_data is None or grid_width < 4 or grid_height < 4 or grid_resolution <= 0.0:
                            return False
                        cc = int(math.floor((xy_pt[0] - grid_origin_xy[0]) / grid_resolution))
                        rr = int(math.floor((xy_pt[1] - grid_origin_xy[1]) / grid_resolution))
                        if 0 <= cc < grid_width and 0 <= rr < grid_height:
                            return int(grid_data[rr * grid_width + cc]) >= 65
                        return False

                    def _snap_free(xy_pt: Tuple[float, float], r_pt: Tuple[float, float]) -> Tuple[float, float]:
                        if grid_data is None or grid_width < 4 or grid_height < 4 or grid_resolution <= 0.0:
                            return xy_pt
                        return pull_goal_into_free_space(
                            grid_data,
                            grid_width,
                            grid_height,
                            grid_resolution,
                            grid_origin_xy,
                            xy_pt,
                            r_pt,
                            pullback_m=0.80,
                        )

                    hop = self.topo_graph.next_return_hop(
                        (rx, ry),
                        float(now_mono),
                        snap_fn=_snap_free,
                        is_occupied_fn=_is_occ,
                        exclude_nodes=self._return_skipped_nodes,
                    )
                    if hop is not None:
                        target_home = hop["xy"]
                        self._return_hop_node_id = str(hop["node_id"])
                        self.active_goal_xy = target_home
                        if self._return_hop_node_id == self.topo_graph.home_node_id and self.start_yaw is not None:
                            self.active_goal_yaw = float(self.start_yaw)
                        else:
                            self.active_goal_yaw = math.atan2(target_home[1] - ry, target_home[0] - rx)
                        self.active_goal_kind = "return_home"
                        self.nav_busy = True
                        return {
                            "action": "NAV_TO_POSE",
                            "kind": "return_home",
                            "xy": target_home,
                            "yaw": self.active_goal_yaw,
                            "hop_node_id": self._return_hop_node_id,
                            "reason": f"RETURN_HOME_HOP ({self._return_hop_node_id}, dist={dist_h:.2f}m, {self.return_reason})",
                        }
            if (
                self._return_home_aborts >= RETURN_HOME_RECOVERY_ABORT_COUNT
                and not self._return_home_recovery_tried
                and self.start_xy is not None
            ):
                self._return_home_recovery_tried = True
                self.nav_busy = False
                # Offset approach point pulled into free space toward robot so home-corner inflation doesn't block
                if grid_data is not None and grid_width >= 4 and grid_height >= 4 and grid_resolution > 0.0:
                    self._return_home_offset_xy = pull_goal_into_free_space(
                        grid_data,
                        grid_width,
                        grid_height,
                        grid_resolution,
                        grid_origin_xy,
                        self.start_xy,
                        (rx, ry),
                        pullback_m=0.85,
                    )
                else:
                    self._return_home_offset_xy = self.start_xy
                return {
                    "action": "CLEAR_COSTMAPS_AND_RETRY_HOME",
                    "reason": f"RETURN_HOME_RECOVERY_CLEAR_COSTMAPS (aborts={self._return_home_aborts}, dist={dist_h:.2f}m)",
                }
            if not self.nav_busy and self.start_xy is not None:
                target_home = self._return_home_offset_xy or self.start_xy
                self.active_goal_xy = target_home
                self.active_goal_yaw = (
                    float(self.start_yaw)
                    if self.start_yaw is not None
                    else math.atan2(target_home[1] - ry, target_home[0] - rx)
                )
                self.active_goal_kind = "return_home"
                self.nav_busy = True
                return {
                    "action": "NAV_TO_POSE",
                    "kind": "return_home",
                    "xy": target_home,
                    "yaw": self.active_goal_yaw,
                    "reason": f"RETURN_HOME (dist={dist_h:.2f}m, {self.return_reason})",
                }
            return {"action": "WAIT_NAV", "reason": f"RETURN_HOME (dist={dist_h:.2f}m, {self.return_reason})"}

        # 4. STATE: VERIFY_AND_ENTER_DOOR
        if self.state == "VERIFY_AND_ENTER_DOOR":
            self.last_status_banner = f"VERIFY_DOOR/{self.door_substate or 'POP'}"
            return self._step_door_state(
                pose=(rx, ry, ryaw),
                now_mono=float(now_mono),
                grid_data=grid_data,
                grid_width=grid_width,
                grid_height=grid_height,
                grid_resolution=grid_resolution,
                grid_origin_xy=grid_origin_xy,
                vlm_seq=int(vlm_seq),
                vlm_guidance=vg,
                doorway_gap=doorway_gap,
                vlm_available=vlm_available,
                scan_consistency=float(scan_consistency),
            )

        # 5. STATE: EXPLORE_FRONTIER
        self.last_status_banner = "EXPLORE_FRONTIER"
        return self._step_frontier_state(
            pose=(rx, ry, ryaw),
            now_mono=float(now_mono),
            grid_data=grid_data,
            grid_width=grid_width,
            grid_height=grid_height,
            grid_resolution=grid_resolution,
            grid_origin_xy=grid_origin_xy,
            preferred_lidar_bearing_rad=preferred_lidar_bearing_rad,
            vlm_seq=int(vlm_seq),
            vlm_capture_unix=vlm_capture_unix,
            now_unix=float(now_unix) if now_unix is not None else float(now_mono),
            pending_hold_count=int(pending_hold_count),
            vlm_available=bool(vlm_available),
        )

    def _fail_active_door(self, reason: str) -> None:
        if self.active_door is not None:
            self.door_queue.mark_failed(int(self.active_door["queue_id"]), str(reason))
        self.active_door = None
        self.active_door_staging = None
        self.active_door_through = None
        self.active_door_staging_since = 0.0
        self._door_view_shift_done = False
        self.door_substate = ""
        self.door_verifier.reset()

    def _enter_return_home(self) -> None:
        self.state = "RETURN_HOME"
        self.door_substate = ""
        self.active_door = None
        self.active_goal_xy = None
        self.active_goal_kind = ""
        self.nav_busy = False
        self.door_verifier.reset()

    def _step_frontier_state(
        self,
        *,
        pose: Tuple[float, float, float],
        now_mono: float,
        grid_data: Optional[Sequence[int]],
        grid_width: int,
        grid_height: int,
        grid_resolution: float,
        grid_origin_xy: Tuple[float, float],
        preferred_lidar_bearing_rad: Optional[float],
        vlm_seq: int = 0,
        vlm_capture_unix: Optional[float] = None,
        now_unix: float = 0.0,
        pending_hold_count: int = 0,
        vlm_available: bool = True,
    ) -> Dict[str, Any]:
        rx, ry, ryaw = pose
        if self._last_vlm_dwell_xy is None:
            self._last_vlm_dwell_xy = (rx, ry)

        # 0. Active real vlm_seq-synchronized VLM keyframe dwell (holds robot STILL until a STATIONARY Qwen3-VL frame finishes!)
        if self._vlm_dwell_active:
            frame_elapsed = float(now_mono) - self._vlm_dwell_frame_since
            total_elapsed = float(now_mono) - self._vlm_dwell_started_mono
            # Reject stale in-flight moving frames whose image was captured BEFORE Go2 came to a stop!
            is_stationary_frame = (vlm_capture_unix is None) or (float(vlm_capture_unix) >= self._vlm_dwell_start_unix)
            if int(vlm_seq) >= self._vlm_dwell_target_seq and not is_stationary_frame:
                # An old in-flight moving frame just finished — advance target_seq and request our truly stationary frame!
                self._vlm_dwell_target_seq = int(vlm_seq) + 1
                self._vlm_dwell_frame_since = float(now_mono)
                self.last_status_banner = "VLM_DWELL_STATIONARY"
                return {
                    "action": "VLM_KEYFRAME_DWELL",
                    "cancel_nav": False,
                    "request_vlm": True,
                    "reason": f"VLM_DWELL_SKIP_MOVING_FRAME (seq={vlm_seq} -> waiting stationary seq={self._vlm_dwell_target_seq})",
                }
            if int(vlm_seq) >= self._vlm_dwell_target_seq and is_stationary_frame:
                # 1 crisp stationary VLM frame arrived — resume Nav2 immediately (never freeze 16 s on noisy chair holds!)
                self._vlm_dwell_active = False
            elif frame_elapsed >= VLM_DWELL_FRAME_TIMEOUT_SEC or total_elapsed >= VLM_DWELL_MAX_TOTAL_SEC:
                self._vlm_dwell_active = False
            else:
                self.last_status_banner = f"VLM_DWELL_WAIT ({frame_elapsed:.1f}s)"
                return {
                    "action": "VLM_KEYFRAME_DWELL",
                    "cancel_nav": False,
                    "request_vlm": False,
                    "reason": f"VLM_KEYFRAME_DWELL_WAIT (seq={vlm_seq}/{self._vlm_dwell_target_seq}, {frame_elapsed:.1f}s)",
                }

        # Check if we should pause MID-CORRIDOR (only when legacy periodic dwell is explicitly enabled)
        dist_since_dwell = math.hypot(rx - self._last_vlm_dwell_xy[0], ry - self._last_vlm_dwell_xy[1])
        if self.enable_periodic_vlm_dwell and self.mode != "baseline" and vlm_available and self.nav_busy and dist_since_dwell >= VLM_DWELL_MID_CORRIDOR_M:
            self._last_vlm_dwell_xy = (rx, ry)
            self._vlm_dwell_active = True
            self._vlm_dwell_target_seq = int(vlm_seq) + 1
            self._vlm_dwell_start_unix = float(now_unix)
            self._vlm_dwell_frame_since = float(now_mono)
            self._vlm_dwell_started_mono = float(now_mono)
            self._vlm_dwell_extended = False
            # Pause Nav2 cleanly; we'll resume/re-dispatch immediately after VLM returns!
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_raw_frontier_xy = None
            self.active_goal_kind = ""
            self.last_status_banner = "VLM_DWELL_SCAN"
            return {
                "action": "VLM_KEYFRAME_DWELL",
                "cancel_nav": True,
                "request_vlm": True,
                "reason": f"VLM_KEYFRAME_DWELL_SCAN (mid_corridor={dist_since_dwell:.1f}m, seq->{self._vlm_dwell_target_seq})",
            }

        # 0b. Coverage-plateau auto-finish: stop wandering once new free area plateaus (< 2.5 m^2 over 60 s)
        cur_free_m2 = float(self.last_coverage.get("known_free_m2", 0.0))
        if cur_free_m2 > 0.0:
            self._coverage_history.append((float(now_mono), cur_free_m2))
            cutoff = float(now_mono) - (self.plateau_window_sec + 5.0)
            while self._coverage_history and self._coverage_history[0][0] < cutoff:
                self._coverage_history.pop(0)
            warmup_req = max(self.plateau_window_sec, COVERAGE_PLATEAU_WARMUP_SEC if self.plateau_window_sec >= 70.0 else self.plateau_window_sec)
            if (
                self.enable_coverage_plateau
                and self.start_mono is not None
                and (float(now_mono) - self.start_mono) >= warmup_req
                and len(self._coverage_history) >= 2
                and (float(now_mono) - self._coverage_history[0][0]) >= 0.90 * self.plateau_window_sec
                and (cur_free_m2 - self._coverage_history[0][1]) < self.plateau_min_gain_m2
                and self.door_queue.pending_count() == 0
            ):
                # Topological plateau deferral: if a reachable OPEN or high-VoI UNCERTAIN portal
                # still has unexplored area behind it, inspect/traverse it before finishing (capped at 60 s)!
                if self.enable_topo_graph:
                    has_portal, pinfo = self.topo_graph.has_unexplored_reachable_portal(
                        (rx, ry),
                        float(now_mono),
                        grid_data=grid_data,
                        grid_width=grid_width,
                        grid_height=grid_height,
                        grid_resolution=grid_resolution,
                        grid_origin_xy=grid_origin_xy,
                    )
                    if has_portal and pinfo is not None:
                        if self._plateau_defer_since is None:
                            self._plateau_defer_since = float(now_mono)
                        if (float(now_mono) - self._plateau_defer_since) < PLATEAU_DEFERRAL_MAX_SEC:
                            self.topo_graph.mark_portal_inspected(str(pinfo["node_id"]), float(now_mono))
                            self.enqueue_door_candidate(
                                tuple(pinfo["door_xy"]),
                                (rx, ry),
                                source="topo_voi_portal",
                                now_mono=float(now_mono),
                            )
                            if self.door_queue.pending_count() > 0:
                                self.state = "VERIFY_AND_ENTER_DOOR"
                                self.door_substate = ""
                                self.nav_busy = False
                                self.active_goal_xy = None
                                self.active_raw_frontier_xy = None
                                self.active_goal_kind = ""
                                return {
                                    "action": "CANCEL_NAV",
                                    "reason": f"TOPO_PLATEAU_DEFER_PORTAL ({pinfo['node_id']}, A_unk={pinfo.get('unknown_area_m2', 0)}m2)",
                                }
                self.return_reason = "coverage_plateau_mapped"
                self._enter_return_home()
                return {
                    "action": "CANCEL_NAV",
                    "reason": f"COVERAGE_PLATEAU_RETURN_HOME (gain={cur_free_m2 - self._coverage_history[0][1]:.1f}m2/{self.plateau_window_sec:.0f}s)",
                }

        # If Nav2 is already committed to a frontier goal, DO NOT ping-pong / preempt it!
        # Only pick a new frontier when: (a) arrived within arrive_dist_m, (b) raw frontier's
        # unknown cells are already mapped, (c) goal timed out (16s) or stalled (8s no progress), or (d) Nav2 returned SUCCEEDED/ABORTED.
        if self.nav_busy and self.active_goal_kind == "frontier" and self.active_goal_xy is not None:
            dist_to_cur = math.hypot(self.active_goal_xy[0] - rx, self.active_goal_xy[1] - ry)
            goal_age = float(now_mono) - self.active_goal_sent_mono
            if self._last_progress_xy is None or math.hypot(rx - self._last_progress_xy[0], ry - self._last_progress_xy[1]) >= FRONTIER_NO_PROGRESS_MIN_M:
                self._last_progress_xy = (rx, ry)
                self._last_progress_mono = float(now_mono)
            no_prog_age = float(now_mono) - self._last_progress_mono
            check_xy = self.active_raw_frontier_xy or self.active_goal_xy
            still_unmapped = is_goal_still_unmapped_frontier(
                grid_data, grid_width, grid_height, grid_resolution, grid_origin_xy, check_xy
            )
            if goal_age >= FRONTIER_GOAL_TIMEOUT_SEC or no_prog_age >= FRONTIER_NO_PROGRESS_SEC:
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                if self.active_raw_frontier_xy is not None:
                    self.blacklist.record_failure(self.active_raw_frontier_xy, float(now_mono))
                self.frontiers_blacklisted += 1
                self._consec_frontier_aborts += 1
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_raw_frontier_xy = None
                self.active_goal_kind = ""
                if no_prog_age >= FRONTIER_NO_PROGRESS_SEC:
                    return {"action": "CANCEL_NAV", "reason": f"FRONTIER_NO_PROGRESS_BLACKLIST ({no_prog_age:.1f}s)"}
            elif dist_to_cur <= self.frontier_arrive_dist_m or not still_unmapped:
                self.frontiers_arrived += 1
                self._arrived_frontiers.append((float(self.active_goal_xy[0]), float(self.active_goal_xy[1]), float(now_mono)))
                if len(self._arrived_frontiers) > 40:
                    self._arrived_frontiers = self._arrived_frontiers[-40:]
                self._consec_frontier_aborts = 0
                self._same_spot_aborts = 0
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_raw_frontier_xy = None
                self.active_goal_kind = ""
            else:
                self.no_frontier_since_mono = None
                return {"action": "WAIT_NAV", "reason": "EXPLORE_FRONTIER"}

        # In topological belief-graph mode, if Go2 is right next to a queued VLM-confirmed open door (<= 3.5 m),
        # inspect & enter it promptly instead of walking away for minutes!
        if self.enable_topo_graph and not self.nav_busy and self.door_queue.pending_count() > 0:
            for de in getattr(self.door_queue, "_entries", []):
                if de.get("status") == "queued" and de.get("source") in ("vlm_open_door", "topo_voi_portal"):
                    dxy = de.get("door_xy")
                    if dxy is not None and math.hypot(float(dxy[0]) - rx, float(dxy[1]) - ry) <= 3.5:
                        self.state = "VERIFY_AND_ENTER_DOOR"
                        self.door_substate = ""
                        self.nav_busy = False
                        self.active_goal_xy = None
                        self.active_raw_frontier_xy = None
                        self.active_goal_kind = ""
                        return {"action": "CANCEL_NAV", "reason": "NEARBY_OPEN_DOOR_SWITCH_TO_VERIFY"}

        # Earlier door exploitation: if >= 4 consecutive frontiers aborted and queued doors exist,
        # switch cleanly to VERIFY_AND_ENTER_DOOR instead of wasting minutes retrying unreachable goals!
        if self._consec_frontier_aborts >= FRONTIER_ABORTS_TO_DOORS and self.door_queue.pending_count() > 0:
            self._consec_frontier_aborts = 0
            self.state = "VERIFY_AND_ENTER_DOOR"
            self.door_substate = ""
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_raw_frontier_xy = None
            self.active_goal_kind = ""
            return {"action": "CANCEL_NAV", "reason": "FRONTIER_ABORTS_SWITCH_TO_DOORS"}

        # Between frontiers: real vlm_seq-synchronized keyframe dwell (only when legacy periodic dwell is explicitly enabled)
        if self.enable_periodic_vlm_dwell and self.mode != "baseline" and vlm_available and dist_since_dwell >= VLM_DWELL_SPACING_M:
            self._last_vlm_dwell_xy = (rx, ry)
            self._vlm_dwell_active = True
            self._vlm_dwell_target_seq = int(vlm_seq) + 1
            self._vlm_dwell_start_unix = float(now_unix)
            self._vlm_dwell_frame_since = float(now_mono)
            self._vlm_dwell_started_mono = float(now_mono)
            self._vlm_dwell_extended = False
            self.last_status_banner = "VLM_DWELL_SCAN"
            return {
                "action": "VLM_KEYFRAME_DWELL",
                "cancel_nav": True,
                "request_vlm": True,
                "reason": f"VLM_KEYFRAME_DWELL_SCAN (dist={dist_since_dwell:.1f}m, seq->{self._vlm_dwell_target_seq})",
            }

        # Prune expired recently-arrived frontiers (anti-loop spatial memory)
        self._arrived_frontiers = [
            (ax, ay, am) for (ax, ay, am) in self._arrived_frontiers if (float(now_mono) - am) <= RECENT_ARRIVED_TTL_SEC
        ]

        # Phase 5: If waiting for bounded-async VLM frontier choice (<= 2.0 s on near-ties), check reply or timeout
        if self._vlm_chooser_wait_since is not None:
            wait_elapsed = float(now_mono) - self._vlm_chooser_wait_since
            got_choice = self._vlm_frontier_choice is not None
            if not got_choice and wait_elapsed < VLM_CHOOSER_WAIT_MAX_SEC:
                return {"action": "IDLE", "reason": f"VLM_CHOOSER_WAIT ({wait_elapsed:.1f}s)"}
            self._vlm_chooser_wait_since = None

        best = None
        if grid_data is not None and grid_width >= 3 and grid_height >= 3 and grid_resolution > 0.0:
            cands = find_candidate_frontiers(
                grid_data,
                grid_width,
                grid_height,
                grid_resolution,
                grid_origin_xy,
                (rx, ry, ryaw),
                max_candidates=5,
                min_dist_m=1.4,
                max_dist_m=40.0,
                visited_bins=self.visited_bins,
                visited_targets=self.visited_targets,
                blacklist=self.blacklist,
                now_mono=now_mono,
                visit_cost_k=EXPLORER_VISIT_COST_K,
                current_goal_xy=None,
                preferred_lidar_bearing_rad=(None if self.mode == "baseline" else preferred_lidar_bearing_rad),
            )
            # Spatial anti-loop filter: suppress frontiers within 1.5 m of recently arrived spots (when alternatives exist)
            if cands and self._arrived_frontiers:
                fresh_cands = [
                    c
                    for c in cands
                    if all(
                        math.hypot(c["xy"][0] - ax, c["xy"][1] - ay) >= RECENT_ARRIVED_RADIUS_M
                        for ax, ay, _ in self._arrived_frontiers
                    )
                ]
                if fresh_cands:
                    cands = fresh_cands

            if cands:
                # Phase 5: bounded-async VLM-as-Chooser ONLY on near-ties (within 15% geo score) with 10 s cooldown
                if (
                    self.mode == "vlm_chooser"
                    and vlm_available
                    and len(cands) >= 2
                    and self._vlm_frontier_choice is None
                    and abs(float(cands[0]["geometric_score"]) - float(cands[1]["geometric_score"])) <= 0.15
                    and (float(now_mono) - self._vlm_chooser_last_req_mono) >= VLM_CHOOSER_COOLDOWN_SEC
                ):
                    self._vlm_chooser_last_req_mono = float(now_mono)
                    self._vlm_chooser_wait_since = float(now_mono)
                    self._vlm_chooser_cands = list(cands)
                    compact = [
                        {
                            "id": int(c["id"]),
                            "bearing_deg": round(math.degrees(float(c["bearing"])), 1),
                            "dist_m": round(float(c["bfs_dist"]), 1),
                            "info_gain": round(float(c["info_gain"]), 2),
                            "desc": f"frontier at {math.degrees(float(c['bearing'])):+.0f}deg, {float(c['bfs_dist']):.1f}m",
                        }
                        for c in cands[:4]
                    ]
                    return {
                        "action": "REQUEST_VLM_CHOICE",
                        "candidates": compact,
                        "explored_summary": f"mapped={cur_free_m2:.0f}m2, visited_regions={len(self.visited_targets)}",
                        "reason": f"VLM_CHOOSER_TIEBREAK ({len(compact)} cands)",
                    }

                if self.mode == "baseline":
                    top = cands[0]
                    best = (float(top["xy"][0]), float(top["xy"][1]), float(top["bearing"]))
                else:
                    # Hard-filter candidates whose path crosses a confirmed glass/closed door belief
                    # so Go2 never keeps dispatching goals straight back into a proven glass barrier!
                    unblocked_cands = [
                        c
                        for c in cands
                        if not is_frontier_blocked_by_beliefs(
                            c,
                            (rx, ry),
                            self.door_beliefs,
                            self.loc_conf,
                            self.disagreement_engine,
                            known_closed_xys=self.known_closed_xys,
                        )
                    ]
                    if unblocked_cands:
                        use_choice = self._vlm_frontier_choice if self.mode == "vlm_chooser" else None
                        self._vlm_frontier_choice = None
                        scored = sorted(
                            unblocked_cands,
                            key=lambda c: score_frontier_with_beliefs(
                                c,
                                (rx, ry),
                                self.door_beliefs,
                                self.loc_conf,
                                self.disagreement_engine,
                                vlm_choice=use_choice,
                            ),
                            reverse=True,
                        )
                        top = scored[0]
                        best = (float(top["xy"][0]), float(top["xy"][1]), float(top["bearing"]))
                    else:
                        for c in cands:
                            self.blacklist.record_failure((float(c["xy"][0]), float(c["xy"][1])), float(now_mono))
                        self.frontiers_blacklisted += len(cands)
                        best = None

        if best is None:
            if self.no_frontier_since_mono is None:
                self.no_frontier_since_mono = now_mono
            elapsed_nf = now_mono - self.no_frontier_since_mono
            if (
                elapsed_nf >= 4.0
                and elapsed_nf < self.no_frontier_sec_threshold
                and self.frontiers_blacklisted > 0
                and self._blacklist_refresh_count < 2
                and len(getattr(self.blacklist, "entries", [])) > 0
            ):
                self._blacklist_refresh_count += 1
                self.blacklist.entries.clear()
                self._arrived_frontiers.clear()
                self.no_frontier_since_mono = None
                return {"action": "IDLE", "reason": f"REFRESH_TRANSIENT_BLACKLIST ({self._blacklist_refresh_count})"}
            if elapsed_nf >= self.no_frontier_sec_threshold:
                if self.door_queue.pending_count() > 0:
                    self.state = "VERIFY_AND_ENTER_DOOR"
                    self.door_substate = ""
                    self.nav_busy = False
                    self.active_goal_xy = None
                    self.active_raw_frontier_xy = None
                    self.active_goal_kind = ""
                    return {"action": "CANCEL_NAV", "reason": "SWITCH_TO_DOOR_QUEUE"}
                if int(self.last_coverage.get("frontier_cells", 0)) > 0 and self.frontiers_blacklisted > 0:
                    self.return_reason = "frontiers_exhausted_by_nav_aborts"
                else:
                    self.return_reason = "all_frontiers_and_doors_mapped"
                self._enter_return_home()
                return {"action": "CANCEL_NAV", "reason": f"SWITCH_RETURN_HOME ({self.return_reason})"}
            return {"action": "WAIT_NAV" if self.nav_busy else "IDLE", "reason": f"NO_FRONTIER_WAIT ({elapsed_nf:.1f}s)"}

        # Valid reachable frontier exists:
        # 1) If in topological-graph mode and this frontier is an open doorway bottleneck (0.60..1.50 m between jambs)
        #    NOT blocked by a closed/glass DoorBelief, push +0.90 m THROUGH the doorway into the next wing!
        # 2) Otherwise pull 0.35 m into free space so Nav2 never fails on edge cells.
        self.no_frontier_since_mono = None
        raw_fx, raw_fy = float(best[0]), float(best[1])
        through_pt: Optional[Tuple[float, float]] = None
        if self.enable_topo_graph:
            near_b = self._find_door_belief_near((raw_fx, raw_fy), radius_m=1.50)
            blocked_by_door = near_b is not None and (
                (near_b.p_glass >= 0.65 and near_b.n_vlm_obs >= 2)
                or (near_b.p_open <= 0.30 and near_b.n_vlm_obs >= 2)
            )
            if not blocked_by_door:
                through_pt = detect_doorway_frontier_through_pose(
                    grid_data,
                    grid_width,
                    grid_height,
                    grid_resolution,
                    grid_origin_xy,
                    (raw_fx, raw_fy),
                    (rx, ry),
                    push_through_m=0.90,
                )
        if through_pt is not None:
            safe_fx, safe_fy = through_pt
            goal_reason = "EXPLORE_THROUGH_DOORWAY"
        else:
            safe_fx, safe_fy = pull_goal_into_free_space(
                grid_data,
                grid_width,
                grid_height,
                grid_resolution,
                grid_origin_xy,
                (raw_fx, raw_fy),
                (rx, ry),
            )
            goal_reason = "EXPLORE_FRONTIER"
        # If pullback landed right on top of Go2 (< 0.45 m), blacklist this unreachable edge frontier
        # immediately instead of dispatching a 0.3 s no-op goal to Nav2!
        if math.hypot(safe_fx - rx, safe_fy - ry) < 0.45:
            self.blacklist.record_failure((raw_fx, raw_fy), float(now_mono))
            self.blacklist.record_failure((safe_fx, safe_fy), float(now_mono))
            self.frontiers_blacklisted += 1
            return {"action": "IDLE", "reason": "FRONTIER_PULLBACK_ON_SELF_BLACKLISTED"}

        goal_yaw = math.atan2(safe_fy - ry, safe_fx - rx)
        self.active_raw_frontier_xy = (raw_fx, raw_fy)
        self.active_goal_xy = (safe_fx, safe_fy)
        self.active_goal_yaw = goal_yaw
        self.active_goal_kind = "frontier"
        self.active_goal_sent_mono = float(now_mono)
        self._goal_dispatch_pose_xy = (rx, ry)
        self._last_progress_xy = (rx, ry)
        self._last_progress_mono = float(now_mono)
        self.nav_busy = True
        self.frontiers_dispatched += 1
        return {
            "action": "NAV_TO_POSE",
            "kind": "frontier",
            "xy": (safe_fx, safe_fy),
            "raw_xy": (raw_fx, raw_fy),
            "yaw": goal_yaw,
            "reason": goal_reason,
        }

    def _step_door_state(
        self,
        *,
        pose: Tuple[float, float, float],
        now_mono: float,
        grid_data: Optional[Sequence[int]],
        grid_width: int,
        grid_height: int,
        grid_resolution: float,
        grid_origin_xy: Tuple[float, float],
        vlm_seq: int,
        vlm_guidance: Dict[str, Any],
        doorway_gap: Optional[Dict[str, Any]],
        vlm_available: bool,
        scan_consistency: float = 1.0,
    ) -> Dict[str, Any]:
        rx, ry, ryaw = pose

        # 1. Pop next pending door using true BFS path-cost ordering & live semantic re-validation
        if self.active_door is None:
            path_cost_fn = None
            if grid_data is not None and grid_width >= 4 and grid_height >= 4 and grid_resolution > 0.0:
                path_cost_fn = lambda a, b: compute_grid_bfs_path_length(
                    grid_data, grid_width, grid_height, grid_resolution, grid_origin_xy, a, b
                )
            popped, _ = self.door_queue.pop_next(
                (rx, ry),
                now_mono,
                known_open_ids=self.known_open_ids,
                known_closed_xys=self.known_closed_xys,
                path_cost_fn=path_cost_fn,
            )
            if popped is None:
                # Queue exhausted — check if any frontiers remain, else RETURN_HOME
                self.state = "EXPLORE_FRONTIER"
                self.door_substate = ""
                return {"action": "IDLE", "reason": "DOOR_QUEUE_EMPTY"}
            self.active_door = popped
            self._door_view_shift_done = False
            self.door_verifier.reset()
            d_xy = (float(popped["door_xy"][0]), float(popped["door_xy"][1]))
            app_xy = popped.get("approach_xy")
            staging, through = compute_door_staging_and_through(d_xy, app_xy, (rx, ry))
            if grid_data is not None and grid_width >= 4 and grid_height >= 4 and grid_resolution > 0.0:
                sx_safe, sy_safe = pull_goal_into_free_space(
                    grid_data,
                    grid_width,
                    grid_height,
                    grid_resolution,
                    grid_origin_xy,
                    (staging[0], staging[1]),
                    (rx, ry),
                    pullback_m=0.0,
                    clearance_m=FRONTIER_FREE_CLEARANCE_M,
                )
                staging = (sx_safe, sy_safe, staging[2])
            self.active_door_staging = staging
            self.active_door_through = through
            self.active_door_staging_since = float(now_mono)
            self.door_substate = "STAGING"
            self.nav_busy = False

        door = self.active_door
        did = int(door["queue_id"])
        d_xy = (float(door["door_xy"][0]), float(door["door_xy"][1]))
        staging = self.active_door_staging or (rx, ry, ryaw)
        through = self.active_door_through or (d_xy[0], d_xy[1], ryaw)

        # 2. Substate STAGING: let Nav2 drive cleanly to staging pose facing the door (distance-scaled timeout)
        if self.door_substate == "STAGING":
            dist_st_init = math.hypot(staging[0] - rx, staging[1] - ry)
            eff_staging_timeout = min(45.0, max(DOOR_STAGING_TIMEOUT_SEC, dist_st_init / 0.20 + 8.0))
            if self.active_door_staging_since > 0.0 and (float(now_mono) - self.active_door_staging_since) >= eff_staging_timeout:
                self._fail_active_door("staging_timeout")
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_goal_kind = ""
                # Track repeated same-spot staging timeouts so Go2 pulls out if trapped in lethal/tight space!
                if (
                    self._last_abort_pose_xy is not None
                    and math.hypot(rx - self._last_abort_pose_xy[0], ry - self._last_abort_pose_xy[1])
                    <= STUCK_ABORT_SAME_SPOT_M
                ):
                    self._same_spot_aborts += 1
                else:
                    self._same_spot_aborts = 1
                    self._last_abort_pose_xy = (rx, ry)
                if self._same_spot_aborts >= STUCK_ABORT_TRIGGER_COUNT:
                    self._pending_pocket_escape = True
                    self._same_spot_aborts = 0
                return {"action": "CANCEL_NAV", "reason": f"DOOR_{did}_STAGING_TIMEOUT"}
            d_stg = math.hypot(staging[0] - rx, staging[1] - ry)
            if d_stg <= DOOR_STAGING_TOL_M and abs(wrap_pi(staging[2] - ryaw)) <= 0.35:
                self.door_substate = "WAIT_VLM"
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_goal_kind = ""
                return {"action": "CANCEL_NAV", "reason": f"DOOR_{did}_AT_STAGING"}
            if not self.nav_busy or self.active_goal_kind != "door_staging":
                self.active_goal_xy = (staging[0], staging[1])
                self.active_goal_yaw = staging[2]
                self.active_goal_kind = "door_staging"
                self.nav_busy = True
                return {
                    "action": "NAV_TO_POSE",
                    "kind": "door_staging",
                    "xy": (staging[0], staging[1]),
                    "yaw": staging[2],
                    "door_id": did,
                    "reason": f"DOOR_{did}_STAGING",
                }
            return {"action": "WAIT_NAV", "reason": f"DOOR_{did}_STAGING"}

        # 3. Substate WAIT_VLM: first consult Level 3 Disagreement+Belief Reasoner, then DoorVerifyController ("get another view")
        if self.door_substate == "WAIT_VLM":
            if self.mode != "baseline":
                door_belief = self._find_door_belief_near(d_xy)
                if door_belief is not None:
                    eff_loc_conf = min(float(self.loc_conf), max(0.0, min(1.0, float(scan_consistency))))
                    gap_flag = (
                        bool(
                            doorway_gap.get("gap_found", doorway_gap.get("has_gap", False))
                            or (
                                doorway_gap.get("valid_scan", True)
                                and not doorway_gap.get("front_bumper_blocked")
                                and float(doorway_gap.get("narrow_front_m", 0.0)) >= 1.50
                            )
                        )
                        if isinstance(doorway_gap, dict)
                        else None
                    )
                    dec = self.disagreement_engine.evaluate_door_belief(
                        door_belief,
                        eff_loc_conf,
                        lidar_sees_gap=gap_flag,
                    )
                    if dec.action == "RELOCALIZE_FIRST":
                        if self._door_relocalize_id != did or self._door_relocalize_since_mono is None:
                            self._door_relocalize_id = did
                            self._door_relocalize_since_mono = float(now_mono)
                        if (float(now_mono) - self._door_relocalize_since_mono) < 8.0:
                            self.last_status_banner = f"DOOR_{did}_RELOCALIZE"
                            return {
                                "action": "WAIT_VLM",
                                "door_id": did,
                                "reason": f"DOOR_{did}_RELOCALIZE_FIRST ({dec.reason})",
                            }
                        # Bounded 8.0 s relocalize cap elapsed: fall through to 2-view DoorVerifyController
                        self._door_relocalize_since_mono = None
                    else:
                        self._door_relocalize_since_mono = None
                    if dec.action == "TREAT_AS_WALL":
                        self.door_queue.mark_failed(did, "belief_glass_wall")
                        self.active_door = None
                        self.active_door_staging = None
                        self.active_door_through = None
                        self.door_substate = ""
                        self.door_verifier.reset()
                        return {
                            "action": "DOOR_REJECTED",
                            "door_id": did,
                            "reason": f"DOOR_{did}_TREAT_AS_WALL ({dec.reason})",
                            "mark_closed_door": {
                                "door_xy": list(d_xy),
                                "approach_xy": [staging[0], staging[1]],
                                "kind": "GLASS_CLOSED",
                            },
                        }
                    if dec.action == "SKIP":
                        self.door_queue.mark_failed(did, "belief_closed_door")
                        self.active_door = None
                        self.active_door_staging = None
                        self.active_door_through = None
                        self.door_substate = ""
                        self.door_verifier.reset()
                        return {
                            "action": "DOOR_REJECTED",
                            "door_id": did,
                            "reason": f"DOOR_{did}_SKIP ({dec.reason})",
                            "mark_closed_door": {
                                "door_xy": list(d_xy),
                                "approach_xy": [staging[0], staging[1]],
                                "kind": "CLOSED_DOOR",
                            },
                        }
                    if dec.action == "ENTER":
                        self.door_substate = "ENTERING"
                        self.active_goal_xy = (through[0], through[1])
                        self.active_goal_yaw = through[2]
                        self.active_goal_kind = "door_through"
                        self.nav_busy = True
                        return {
                            "action": "NAV_TO_POSE",
                            "kind": "door_through",
                            "xy": (through[0], through[1]),
                            "yaw": through[2],
                            "door_id": did,
                            "mark_open_door": {"door_xy": list(d_xy), "approach_xy": [staging[0], staging[1]]},
                            "reason": f"DOOR_{did}_BELIEF_ENTER ({dec.reason})",
                        }
                    # GET_ANOTHER_VIEW / APPROACH_SLOWLY -> fall through to DoorVerifyController!

            # Ensure DoorVerifyController knows staging pose is already satisfied
            if self._door_view_shift_done:
                self._door_view_shift_done = False
                if self.door_verifier.phase == "SHIFT_VIEW_2":
                    self.door_verifier.phase = "WAIT_VIEW_2"
                elif self.door_verifier.phase == "ALIGN_HEADING":
                    self.door_verifier.phase = "WAIT_VIEW_1"
                self.door_verifier.await_seq_target = int(vlm_seq)
                self.door_verifier.wait_start_mono = float(now_mono)
                return {
                    "action": "REQUEST_VLM",
                    "door_id": did,
                    "reason": f"DOOR_{did}_VIEW_SHIFT_QUERY_VLM",
                }
            door_for_verify = dict(door)
            door_for_verify["approach_xy"] = (staging[0], staging[1])
            res = self.door_verifier.step(
                door_for_verify,
                (rx, ry, ryaw),
                now_mono,
                vlm_seq=vlm_seq,
                vlm_guidance=vlm_guidance,
                doorway_gap=doorway_gap,
                scan_consistency=float(scan_consistency),
                loc_healthy=(float(scan_consistency) >= SCAN_CONSISTENCY_MIN_FOR_DOOR),
                vlm_available=vlm_available,
                vlm_wait_timeout_sec=DOOR_VLM_WAIT_TIMEOUT_SEC,
            )
            st = str(res.get("status", ""))
            if st == "APPROACHING":
                self.door_substate = "STAGING"
                return {"action": "IDLE", "reason": f"DOOR_{did}_RESTAGE"}
            if st in ("ALIGNING", "SHIFTING", "SHIFTING_VIEW_2"):
                if self.nav_busy and self.active_goal_kind == "door_view_shift":
                    if (float(now_mono) - float(self.active_goal_sent_mono)) < 4.5:
                        return {"action": "WAIT_NAV", "reason": str(res.get("reason", f"DOOR_{did}_VIEW_SHIFT"))}
                    # Timed out waiting on view shift -> advance directly to VLM query instead of stalling!
                    self.nav_busy = False
                    self.active_goal_xy = None
                    self.active_goal_kind = ""
                    self.door_verifier.phase = "WAIT_VIEW_2" if st == "SHIFTING_VIEW_2" else "WAIT_VIEW_1"
                    self.door_verifier.await_seq_target = int(vlm_seq)
                    self.door_verifier.wait_start_mono = float(now_mono)
                    return {
                        "action": "REQUEST_VLM",
                        "door_id": did,
                        "reason": f"DOOR_{did}_VIEW_SHIFT_TIMEOUT_QUERY_VLM",
                    }
                cmd = res.get("cmd") or (0.0, 0.0)
                door_yaw_v = math.atan2(float(d_xy[1]) - ry, float(d_xy[0]) - rx)
                if st == "SHIFTING_VIEW_2":
                    # Shift 0.40 m laterally + rotate 0.45 rad (> Nav2 0.35 rad yaw_goal_tolerance!)
                    # so Nav2 genuinely moves to a distinct 2nd viewpoint instead of instant no-op SUCCEEDED.
                    lat_yaw = door_yaw_v + (math.pi / 2.0)
                    tx = float(staging[0]) + 0.40 * math.cos(lat_yaw)
                    ty = float(staging[1]) + 0.40 * math.sin(lat_yaw)
                    if grid_data is not None and grid_width >= 4 and grid_height >= 4 and grid_resolution > 0.0:
                        tx, ty = pull_goal_into_free_space(
                            grid_data,
                            grid_width,
                            grid_height,
                            grid_resolution,
                            grid_origin_xy,
                            (tx, ty),
                            (rx, ry),
                            pullback_m=0.0,
                            clearance_m=FRONTIER_FREE_CLEARANCE_M,
                        )
                    tyaw = wrap_pi(door_yaw_v + 0.45)
                else:
                    tx, ty, tyaw = float(staging[0]), float(staging[1]), door_yaw_v
                self.active_goal_xy = (tx, ty)
                self.active_goal_yaw = tyaw
                self.active_goal_kind = "door_view_shift"
                self.active_goal_sent_mono = float(now_mono)
                self.nav_busy = True
                return {
                    "action": "CMD_VEL",
                    "vx": float(cmd[0]),
                    "vyaw": float(cmd[1]),
                    "target_pose": (tx, ty, tyaw),
                    "reason": str(res.get("reason", f"DOOR_{did}_ALIGN")),
                }
            if st in ("REQUEST_VLM", "WAITING", "WAITING_VLM"):
                return {
                    "action": "REQUEST_VLM" if st == "REQUEST_VLM" else "WAIT_VLM",
                    "door_id": did,
                    "reason": str(res.get("reason", f"DOOR_{did}_WAIT_VLM")),
                }
            if st == "PASS":
                self.door_substate = "ENTERING"
                self.active_goal_xy = (through[0], through[1])
                self.active_goal_yaw = through[2]
                self.active_goal_kind = "door_through"
                self.nav_busy = True
                return {
                    "action": "NAV_TO_POSE",
                    "kind": "door_through",
                    "xy": (through[0], through[1]),
                    "yaw": through[2],
                    "door_id": did,
                    "mark_open_door": {"door_xy": list(d_xy), "approach_xy": [staging[0], staging[1]]},
                    "reason": f"DOOR_{did}_VERIFIED_OPEN_ENTER",
                }
            # REJECT or DEFER
            reason = str(res.get("reason", "vlm_rejected"))
            stamp = bool(res.get("stamp_virtual_wall", False))
            vw_kind = str(res.get("virtual_wall_kind", "CLOSED_DOOR"))
            self.door_queue.mark_failed(did, reason)
            self.active_door = None
            self.active_door_staging = None
            self.active_door_through = None
            self.door_substate = ""
            self.door_verifier.reset()
            out: Dict[str, Any] = {"action": "DOOR_REJECTED", "door_id": did, "reason": f"DOOR_{did}_{reason}"}
            if stamp:
                out["mark_closed_door"] = {
                    "door_xy": list(d_xy),
                    "approach_xy": [staging[0], staging[1]],
                    "kind": vw_kind,
                }
            return out

        # 4. Substate ENTERING: Nav2 driving 1.5m through verified open doorway
        if self.door_substate == "ENTERING":
            if math.hypot(through[0] - rx, through[1] - ry) <= DOOR_ENTER_ARRIVE_TOL_M:
                self.door_queue.mark_entered(did)
                self.active_door = None
                self.active_door_staging = None
                self.active_door_through = None
                self.door_substate = ""
                self.door_verifier.reset()
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_goal_kind = ""
                self.state = "EXPLORE_FRONTIER"
                self.no_frontier_since_mono = None
                return {"action": "CANCEL_NAV", "reason": f"DOOR_{did}_ENTERED_EXPLORE_ROOM"}
            if not self.nav_busy:
                self.active_goal_xy = (through[0], through[1])
                self.active_goal_yaw = through[2]
                self.active_goal_kind = "door_through"
                self.nav_busy = True
                return {
                    "action": "NAV_TO_POSE",
                    "kind": "door_through",
                    "xy": (through[0], through[1]),
                    "yaw": through[2],
                    "door_id": did,
                    "reason": f"DOOR_{did}_ENTERING",
                }
            return {"action": "WAIT_NAV", "reason": f"DOOR_{did}_ENTERING"}

        return {"action": "IDLE", "reason": "DOOR_IDLE"}


# ---------------------------------------------------------------------------
# ROS 2 Node Wrapper
# ---------------------------------------------------------------------------
def _run_ros2_node(args: argparse.Namespace) -> None:
    import rclpy
    from geometry_msgs.msg import Point, PoseStamped
    from nav2_msgs.action import NavigateToPose
    try:
        from nav2_msgs.srv import ClearEntireCostmap  # type: ignore
    except Exception:
        ClearEntireCostmap = None
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, LaserScan
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener
    from visualization_msgs.msg import Marker, MarkerArray

    try:
        from unitree_go.msg import LowState  # type: ignore
    except Exception:
        LowState = None

    class Go2Nav2ExplorerNode(Node):
        def __init__(self) -> None:
            super().__init__("go2_nav2_explorer")
            self.args = args
            self._lock = threading.Lock()

            self.core = Nav2ExplorerCore(
                max_duration_sec=float(args.max_duration_sec),
                min_battery_soc=float(args.min_battery_soc),
                mode=str(getattr(args, "mode", "belief")),
                enable_periodic_vlm_dwell=False,
                enable_topo_graph=bool(getattr(args, "enable_topo_graph", False)),
                loop_close_dwell_sec=2.5,
            )
            self._safety_escape_active: bool = False
            self.opening_tracker = LidarOpeningTracker()

            # Sensor caches
            self._grid_data: Optional[List[int]] = None
            self._grid_w: int = 0
            self._grid_h: int = 0
            self._grid_res: float = 0.05
            self._grid_origin: Tuple[float, float] = (0.0, 0.0)
            self._using_fused_map: bool = False

            self._scan_ranges: Optional[List[float]] = None
            self._scan_angle_min: float = 0.0
            self._scan_angle_inc: float = 0.0
            self._odom_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self._tilt_deg: float = 0.0
            self._overhead_alert_until: float = 0.0
            self._escape_until: float = 0.0
            self._escape_vx: float = 0.0
            self._escape_turn_until: float = 0.0
            self._escape_turn_vyaw: float = 0.0
            self._rear_blocked_until: float = 0.0
            self._forward_stall_until: float = 0.0
            self._forward_stall_reason: str = "glass_bump_stall"
            self._battery_soc: Optional[float] = None
            self._vlm_seq: int = 0
            self._vlm_guidance: Dict[str, Any] = {}
            self._vlm_last_mono: float = 0.0
            self._last_map_door_scan_mono: float = 0.0
            self._last_log_mono: float = 0.0
            self._last_reason: str = ""
            self._map_saved: bool = False
            self._summary_written: bool = False

            # Active Nav2 goal handle
            self._nav_goal_handle: Any = None
            self._nav_goal_seq: int = 0

            # Per-state log file
            log_dir = Path("/tmp/go2_active_run_logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            self._state_log_path = log_dir / "explorer_states.log"
            self._state_log_fp = open(self._state_log_path, "a", encoding="utf-8")
            self._write_state_log(
                f"=== SESSION START (Nav2 Explorer | max_dur={args.max_duration_sec:.0f}s "
                f"| min_bat={args.min_battery_soc:.1f}% | dry_run={args.dry_run}) ==="
            )

            # TF2
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)

            # QoS profiles
            map_qos = QoSProfile(
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            sensor_qos = QoSProfile(
                durability=DurabilityPolicy.VOLATILE,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
            )

            # Subscriptions
            self.create_subscription(OccupancyGrid, "/go2/fused_map", self._on_fused_map, map_qos)
            self.create_subscription(OccupancyGrid, "/map", self._on_raw_map, map_qos)
            self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos)
            self.create_subscription(Imu, "/go2/imu", self._on_imu, sensor_qos)
            self.create_subscription(Odometry, "/go2/odom", self._on_odom, 10)
            self.create_subscription(String, "/go2/vlm/scene", self._on_vlm_scene, 10)
            self.create_subscription(String, "/go2/safety/status", self._on_safety_status, 10)
            self.create_subscription(String, "/go2/safety/overhead_obstacle", self._on_overhead, 10)
            self.create_subscription(String, "/go2/safety/rear_blocked", self._on_rear_blocked, 10)
            self.create_subscription(String, "/go2/safety/forward_stall", self._on_forward_stall, 10)
            if LowState is not None:
                self.create_subscription(LowState, "/lf/lowstate", self._on_lowstate, sensor_qos)

            # Publishers & Nav2 ActionClient (GOALS ONLY — NEVER publishes /cmd_vel!)
            # Note: publish visualization arrow to /go2/explorer/goal_pose (NOT /goal_pose, which
            # bt_navigator subscribes to and would cause duplicate goal preemption!)
            # Mirror all Foxglove markers onto BOTH /go2/explore/markers AND /go2/aruco_markers
            # (the topic displayed by go2_foxglove_layout.json)!
            self.pub_goal_pose = self.create_publisher(PoseStamped, "/go2/explorer/goal_pose", 10)
            self.pub_vlm_cmd = self.create_publisher(String, "/go2/vlm/command", 10)
            self.pub_pocket_escape = self.create_publisher(String, "/go2/safety/pocket_escape", 10)
            self._pocket_escape_seq: int = 0
            self.pub_markers = self.create_publisher(MarkerArray, "/go2/explore/markers", 10)
            self.pub_foxglove_markers = self.create_publisher(MarkerArray, "/go2/aruco_markers", 10)
            self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
            self.clear_local_cli = (
                self.create_client(ClearEntireCostmap, "local_costmap/clear_entirely_local_costmap")
                if ClearEntireCostmap is not None
                else None
            )
            self.clear_global_cli = (
                self.create_client(ClearEntireCostmap, "global_costmap/clear_entirely_global_costmap")
                if ClearEntireCostmap is not None
                else None
            )
            self._logged_ready: bool = False

            # Main 2 Hz decision loop + 1 Hz Foxglove markers
            self.create_timer(0.5, self._control_tick)
            self.create_timer(1.0, self._publish_markers)

            dur_txt = "UNLIMITED (until done or Ctrl+C)" if args.max_duration_sec <= 0 else f"{args.max_duration_sec:.0f}s"
            self.get_logger().info(
                f"Go2 Nav2 Live-SLAM Explorer active (duration={dur_txt}, "
                f"min_battery={args.min_battery_soc:.1f}%, dry_run={args.dry_run}). "
                "Press Ctrl+C anytime to stop safely."
            )

        def _write_state_log(self, line: str) -> None:
            ts = time.strftime("%H:%M:%S")
            try:
                self._state_log_fp.write(f"[{ts}] {line}\n")
                self._state_log_fp.flush()
            except Exception:
                pass

        # ---- Sensor callbacks ----
        def _on_fused_map(self, msg: OccupancyGrid) -> None:
            with self._lock:
                self._using_fused_map = True
                self._grid_data = list(msg.data)
                self._grid_w = int(msg.info.width)
                self._grid_h = int(msg.info.height)
                self._grid_res = float(msg.info.resolution)
                self._grid_origin = (float(msg.info.origin.position.x), float(msg.info.origin.position.y))

        def _on_raw_map(self, msg: OccupancyGrid) -> None:
            with self._lock:
                if self._using_fused_map:
                    return
                self._grid_data = list(msg.data)
                self._grid_w = int(msg.info.width)
                self._grid_h = int(msg.info.height)
                self._grid_res = float(msg.info.resolution)
                self._grid_origin = (float(msg.info.origin.position.x), float(msg.info.origin.position.y))

        def _on_scan(self, msg: LaserScan) -> None:
            with self._lock:
                self._scan_ranges = list(msg.ranges)
                self._scan_angle_min = float(msg.angle_min)
                self._scan_angle_inc = float(msg.angle_increment)

        def _on_imu(self, msg: Imu) -> None:
            r, p, _ = quaternion_to_rpy(msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w)
            tilt = max(abs(math.degrees(r)), abs(math.degrees(p)))
            with self._lock:
                self._tilt_deg = tilt

        def _on_odom(self, msg: Odometry) -> None:
            q = msg.pose.pose.orientation
            _, _, yaw = quaternion_to_rpy(q.x, q.y, q.z, q.w)
            with self._lock:
                self._odom_pose = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y), yaw)

        def _on_safety_status(self, msg: String) -> None:
            try:
                obj = json.loads(msg.data or "{}")
                with self._lock:
                    self._safety_escape_active = bool(obj.get("escape_active", False))
            except Exception:
                pass

        def _on_overhead(self, msg: String) -> None:
            try:
                obj = json.loads(msg.data or "{}")
                if obj.get("blocked", False):
                    with self._lock:
                        self._overhead_alert_until = time.monotonic() + 1.0
            except Exception:
                pass

        def _on_rear_blocked(self, msg: String) -> None:
            try:
                obj = json.loads(msg.data or "{}")
                if obj.get("blocked", False):
                    with self._lock:
                        self._rear_blocked_until = time.monotonic() + 1.2
            except Exception:
                pass

        def _on_forward_stall(self, msg: String) -> None:
            try:
                obj = json.loads(msg.data or "{}")
                if obj.get("stalled", False):
                    with self._lock:
                        self._forward_stall_until = time.monotonic() + 1.2
                        self._forward_stall_reason = str(obj.get("reason") or "glass_bump_stall")
            except Exception:
                pass

        def _on_lowstate(self, msg: Any) -> None:
            try:
                soc = float(msg.bms_state.soc)
                if 0.0 < soc <= 100.0:
                    with self._lock:
                        self._battery_soc = soc
            except Exception:
                pass

        def _on_vlm_scene(self, msg: String) -> None:
            try:
                obj = json.loads(msg.data or "{}")
            except Exception:
                return
            with self._lock:
                self._vlm_seq += 1
                self._vlm_last_mono = time.monotonic()
                self._vlm_guidance = obj

        def _get_pose(self) -> Tuple[Tuple[float, float, float], bool]:
            try:
                tf = self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
                tr = tf.transform.translation
                rot = tf.transform.rotation
                _, _, yaw = quaternion_to_rpy(rot.x, rot.y, rot.z, rot.w)
                return (float(tr.x), float(tr.y), yaw), True
            except Exception:
                with self._lock:
                    return self._odom_pose, False

        def _clear_both_costmaps(self) -> None:
            if ClearEntireCostmap is None:
                return
            for cli in (self.clear_local_cli, self.clear_global_cli):
                if cli is not None and cli.service_is_ready():
                    try:
                        cli.call_async(ClearEntireCostmap.Request())
                    except Exception:
                        pass

        # ---- Nav2 helpers (GOALS + CANCEL ONLY; go2_safety_monitor owns /cmd_vel) ----
        def _cancel_nav(self) -> None:
            if self._nav_goal_handle is not None:
                try:
                    self._nav_goal_handle.cancel_goal_async()
                except Exception:
                    pass
                self._nav_goal_handle = None

        def _send_nav_goal(self, xy: Tuple[float, float], yaw: float, kind: str) -> None:
            qx, qy, qz, qw = yaw_to_quaternion(yaw)
            ps = PoseStamped()
            ps.header.frame_id = "map"
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.pose.position.x = float(xy[0])
            ps.pose.position.y = float(xy[1])
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            self.pub_goal_pose.publish(ps)

            if self.args.dry_run:
                return

            if not self.nav_client.wait_for_server(timeout_sec=0.5):
                self.get_logger().warn("[NAV2] Waiting for /navigate_to_pose action server...")
                self.core.nav_busy = False
                return

            self._cancel_nav()
            self._nav_goal_seq += 1
            seq_id = self._nav_goal_seq
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = ps
            send_fut = self.nav_client.send_goal_async(goal_msg)
            send_fut.add_done_callback(lambda fut, sid=seq_id: self._on_nav_goal_response(fut, sid))

        def _on_nav_goal_response(self, fut: Any, seq_id: int) -> None:
            if seq_id != self._nav_goal_seq:
                return
            try:
                gh = fut.result()
            except Exception as exc:
                self.get_logger().warn(f"[NAV2] Goal dispatch error: {exc}")
                self.core.on_nav_result("ABORTED", time.monotonic())
                return
            if gh is None or not gh.accepted:
                self.get_logger().warn("[NAV2] Goal REJECTED by server.")
                self.core.on_nav_result("ABORTED", time.monotonic())
                return
            self._nav_goal_handle = gh
            res_fut = gh.get_result_async()
            res_fut.add_done_callback(lambda rf, sid=seq_id: self._on_nav_result(rf, sid))

        def _on_nav_result(self, fut: Any, seq_id: int) -> None:
            if seq_id != self._nav_goal_seq:
                return
            self._nav_goal_handle = None
            status_str = "ABORTED"
            try:
                res = fut.result()
                # action_msgs.msg.GoalStatus: SUCCEEDED=4, CANCELED=5, ABORTED=6
                code = int(getattr(res, "status", 6))
                if code == 4:
                    status_str = "SUCCEEDED"
                elif code == 5:
                    status_str = "CANCELED"
                else:
                    status_str = "ABORTED"
            except Exception:
                status_str = "ABORTED"
            pose_now, _ = self._get_pose()
            ev = self.core.on_nav_result(status_str, time.monotonic(), pose_xy=(pose_now[0], pose_now[1]))
            msg = f"[NAV2-RESULT] status={status_str} -> {ev}"
            self.get_logger().info(msg)
            self._write_state_log(msg)

        def _trigger_vlm_command(self, payload: Any) -> None:
            m = String()
            m.data = json.dumps(payload) if isinstance(payload, dict) else str(payload)
            self.pub_vlm_cmd.publish(m)

        def _save_map_if_configured(self) -> None:
            if self._map_saved or not self.args.auto_save_map:
                return
            self._map_saved = True
            save_script = REPO_ROOT / "scripts" / "save_go2_map.sh"
            if save_script.exists():
                self.get_logger().info(f"[MAP-SAVE] Saving autonomous map to maps/{self.args.auto_save_map}...")
                try:
                    subprocess.run(
                        [str(save_script), str(self.args.auto_save_map)],
                        cwd=str(REPO_ROOT),
                        timeout=25,
                        check=False,
                    )
                except Exception as exc:
                    self.get_logger().error(f"[MAP-SAVE] Failed: {exc}")

        # ---- Main 2 Hz control loop ----
        def _control_tick(self) -> None:
            now = time.monotonic()
            pose, tf_map_ok = self._get_pose()

            with self._lock:
                grid_data = self._grid_data
                gw, gh, gres, gorig = self._grid_w, self._grid_h, self._grid_res, self._grid_origin
                scan_ranges = self._scan_ranges
                ang_min, ang_inc = self._scan_angle_min, self._scan_angle_inc
                tilt_deg = self._tilt_deg
                overhead_alert = now < self._overhead_alert_until
                rear_blocked = now < self._rear_blocked_until
                forward_stall = now < self._forward_stall_until
                fwd_stall_reason = self._forward_stall_reason
                if rear_blocked:
                    self._rear_blocked_until = 0.0
                if forward_stall:
                    self._forward_stall_until = 0.0
                battery_soc = self._battery_soc
                vlm_seq = self._vlm_seq
                vlm_guidance = dict(self._vlm_guidance)
                vlm_avail = (now - self._vlm_last_mono) < 25.0 if self._vlm_last_mono > 0 else True
                safety_escaping = bool(self._safety_escape_active)

            # While standalone go2_safety_monitor executes a bounded guarded escape, keep Nav2 cancelled
            if safety_escaping:
                self._cancel_nav()
                return

            # 1) Continuous side-opening detection from live LiDAR -> DeferredDoorQueue (disabled in baseline mode)
            if self.core.mode != "baseline" and scan_ranges is not None and ang_inc != 0.0:
                try:
                    candidates = self.opening_tracker.update(
                        scan_ranges,
                        ang_min,
                        ang_inc,
                        pose,
                        now_mono=now,
                    )
                    for cand in candidates or []:
                        dxy = cand.get("door_xy")
                        if dxy is not None:
                            did = self.core.enqueue_door_candidate(
                                (float(dxy[0]), float(dxy[1])),
                                (pose[0], pose[1]),
                                gap_width_m=float(cand.get("width_m", 1.0)),
                                door_normal_yaw=cand.get("normal_yaw"),
                                source="lidar_opening",
                                now_mono=now,
                            )
                            if did is not None:
                                log_line = (
                                    f"[DOOR-QUEUE] Queued GAP #{did} (lidar_opening) at ({dxy[0]:+.2f}, {dxy[1]:+.2f}) "
                                    f"w={float(cand.get('width_m', 1.0)):.2f}m"
                                )
                                self.get_logger().info(log_line)
                                self._write_state_log(log_line)
                except Exception:
                    pass

            # 2) Periodic map wall-break door detection (DISABLED in baseline mode; GATED in belief mode
            #    behind live LiDAR doorway gap or nearby VLM door belief to eliminate phantom wall breaks!)
            if (
                self.core.mode != "baseline"
                and grid_data is not None
                and gw >= 16
                and gh >= 16
                and (now - self._last_map_door_scan_mono) >= 2.0
            ):
                self._last_map_door_scan_mono = now
                try:
                    entered_xys = [
                        tuple(e["door_xy"])
                        for e in getattr(self.core.door_queue, "_entries", [])
                        if e.get("status") == "entered"
                    ]
                    map_door = find_unvisited_lidar_doorways(
                        grid_data,
                        gw,
                        gh,
                        gres,
                        gorig,
                        pose,
                        visited_bins=set(self.core.visited_bins.keys()),
                        entered_door_xys=entered_xys,
                    )
                    if map_door and map_door.get("door_xy"):
                        dxy = (float(map_door["door_xy"][0]), float(map_door["door_xy"][1]))
                        has_belief = self.core._find_door_belief_near(dxy, radius_m=1.80) is not None
                        live_gap_chk = (
                            analyze_doorway_gap_from_scan(scan_ranges, ang_min, ang_inc)
                            if (scan_ranges is not None and ang_inc != 0.0)
                            else None
                        )
                        has_lidar_gap = bool(
                            live_gap_chk and live_gap_chk.get("gap_found", live_gap_chk.get("has_gap", False))
                        )
                        if has_belief or has_lidar_gap:
                            did = self.core.enqueue_door_candidate(
                                dxy,
                                (pose[0], pose[1]),
                                gap_width_m=float(map_door.get("width_m", 1.0)),
                                source="map_wall_break",
                                now_mono=now,
                            )
                            if did is not None:
                                log_line = (
                                    f"[DOOR-QUEUE] Queued GAP #{did} (map_wall_break, gated) at ({dxy[0]:+.2f}, {dxy[1]:+.2f}) "
                                    f"w={float(map_door.get('width_m', 1.0)):.2f}m"
                                )
                                self.get_logger().info(log_line)
                                self._write_state_log(log_line)
                except Exception:
                    pass

            # 3) VLM beliefs, loc_conf, known_open_doors & closed-door re-validation sync (skipped in baseline mode)
            if vlm_guidance and self.core.mode != "baseline":
                try:
                    self.core.ingest_vlm_beliefs(vlm_guidance)
                    added_vlm = self.core.ingest_vlm_scene_doors(vlm_guidance, (pose[0], pose[1]), now)
                    for qid in added_vlm:
                        log_line = f"[DOOR-QUEUE] Queued GAP #{qid} (vlm_open_door) from Qwen3-VL scene!"
                        self.get_logger().info(log_line)
                        self._write_state_log(log_line)
                except Exception:
                    pass

            lidar_pref_bearing = find_far_lidar_unknown_bearing(scan_ranges, ang_min, ang_inc, pose[2])
            parsed_vlm = extract_vlm_guidance(vlm_guidance, time.time()) if vlm_guidance else {}
            pref_bearing = fuse_vlm_lidar_preferred_bearing(lidar_pref_bearing, pose[2], parsed_vlm)
            door_target_bearing = 0.0
            if self.core.active_door is not None:
                ad_xy = self.core.active_door.get("door_xy")
                if ad_xy is not None and len(ad_xy) >= 2:
                    door_target_bearing = wrap_pi(
                        math.atan2(float(ad_xy[1]) - pose[1], float(ad_xy[0]) - pose[0]) - pose[2]
                    )
            live_door_gap = (
                analyze_doorway_gap_from_scan(
                    scan_ranges, ang_min, ang_inc, target_bearing_rad=door_target_bearing
                )
                if (scan_ranges is not None and ang_inc != 0.0)
                else None
            )
            scan_cons = 1.0
            if scan_ranges is not None and ang_inc != 0.0 and grid_data is not None and gw >= 4 and gh >= 4:
                try:
                    scan_cons = compute_scan_to_map_consistency(
                        scan_ranges, ang_min, ang_inc, pose, grid_data, gw, gh, gres, gorig
                    )
                except Exception:
                    scan_cons = 1.0

            now_unix = time.time()
            vlm_cap_unix: Optional[float] = None
            if isinstance(vlm_guidance, dict) and vlm_guidance.get("timestamp"):
                try:
                    vlm_cap_unix = float(vlm_guidance["timestamp"]) - float(vlm_guidance.get("latency_ms", 0.0)) / 1000.0
                except Exception:
                    vlm_cap_unix = None

            out = self.core.step(
                pose=pose,
                now_mono=now,
                grid_data=grid_data,
                grid_width=gw,
                grid_height=gh,
                grid_resolution=gres,
                grid_origin_xy=gorig,
                tilt_deg=tilt_deg,
                overhead_alert=overhead_alert,
                rear_blocked=rear_blocked,
                forward_stall=forward_stall,
                forward_stall_reason=fwd_stall_reason,
                battery_soc=battery_soc,
                vlm_seq=vlm_seq,
                vlm_capture_unix=vlm_cap_unix,
                now_unix=now_unix,
                vlm_guidance=parsed_vlm,
                pending_hold_count=int(vlm_guidance.get("pending_hold_count", 0)) if isinstance(vlm_guidance, dict) else 0,
                doorway_gap=live_door_gap,
                preferred_lidar_bearing_rad=pref_bearing,
                vlm_available=vlm_avail,
                scan_consistency=scan_cons,
                tf_map_ok=tf_map_ok,
            )

            if self.core._ready and not self._logged_ready and self.core.start_xy is not None:
                self._logged_ready = True
                rline = (
                    f"[READY] start_pose=({self.core.start_xy[0]:+.2f}, {self.core.start_xy[1]:+.2f}, "
                    f"{math.degrees(pose[2]):+.1f}deg) inside map {gw}x{gh}@{gres:.2f}m "
                    f"origin=({gorig[0]:+.2f},{gorig[1]:+.2f}) mode={self.core.mode}"
                )
                self.get_logger().info(rline)
                self._write_state_log(rline)

            act = str(out.get("action", "IDLE"))
            reason = str(out.get("reason", ""))

            # Execute action (GOALS + CANCEL ONLY — go2_safety_monitor owns /cmd_vel and bounded escapes!)
            if act in ("EMERGENCY_STOP", "OVERHEAD_ABORT", "REAR_BLOCKED_REPLAN"):
                self._cancel_nav()
            elif act == "STUCK_POCKET_ESCAPE":
                self._cancel_nav()
                self._clear_both_costmaps()
                # Pick clearer LiDAR side (+1 left, -1 right) and hand off 3-phase turn-first escape to go2_safety_monitor
                pref_dir = 1
                if scan_ranges is not None and ang_inc != 0.0:
                    try:
                        left_d, right_d = [], []
                        for i, r in enumerate(scan_ranges):
                            rv = float(r)
                            if not math.isfinite(rv) or rv < 0.15 or rv > 10.0:
                                continue
                            a = wrap_pi(ang_min + i * ang_inc)
                            if 0.35 <= a <= 1.55:
                                left_d.append(rv)
                            elif -1.55 <= a <= -0.35:
                                right_d.append(rv)
                        l_med = sorted(left_d)[len(left_d) // 2] if left_d else 0.0
                        r_med = sorted(right_d)[len(right_d) // 2] if right_d else 0.0
                        pref_dir = 1 if l_med >= r_med else -1
                    except Exception:
                        pref_dir = 1
                self._pocket_escape_seq += 1
                pmsg = String()
                pmsg.data = json.dumps({"seq": self._pocket_escape_seq, "prefer_dir": pref_dir})
                self.pub_pocket_escape.publish(pmsg)
            elif act in ("GLASS_BUMP_PROVEN", "FRONT_STALL_ESCAPE", "GLASS_BARRIER_STOP"):
                self._cancel_nav()
                if out.get("mark_closed_door"):
                    payload = {"command": "__mark_closed_door__", **out["mark_closed_door"]}
                    self._trigger_vlm_command(payload)
                if act in ("GLASS_BUMP_PROVEN", "GLASS_BARRIER_STOP"):
                    self._clear_both_costmaps()
            elif act == "VLM_KEYFRAME_DWELL":
                if out.get("cancel_nav"):
                    self._cancel_nav()
                if out.get("request_vlm"):
                    self._trigger_vlm_command("__EXPLORE_SCAN__")
            elif act in ("VLM_HAZARD_HOLD", "VLM_PERSON_YIELD", "CANCEL_NAV"):
                self._cancel_nav()
            elif act == "NAV_TO_POSE":
                if out.get("mark_open_door"):
                    payload = {"command": "__mark_open_door__", **out["mark_open_door"]}
                    self._trigger_vlm_command(payload)
                self._send_nav_goal(tuple(out["xy"]), float(out["yaw"]), str(out.get("kind", "frontier")))
            elif act == "CMD_VEL":
                # Goals-only explorer: convert DoorVerifyController view-shift/align into a distinct Nav2 pose
                tp = out.get("target_pose")
                if tp is not None and len(tp) >= 3:
                    self._send_nav_goal((float(tp[0]), float(tp[1])), float(tp[2]), "door_view_shift")
                elif self.core.active_door_staging is not None:
                    sx, sy, syaw = self.core.active_door_staging
                    self._send_nav_goal((sx, sy), syaw, "door_view_shift")
            elif act == "REQUEST_VLM":
                self._cancel_nav()
                self._trigger_vlm_command("__EXPLORE_SCAN__")
            elif act == "REQUEST_VLM_CHOICE":
                payload = {
                    "command": "__rank_frontiers__",
                    "candidates": out.get("candidates", []),
                    "explored_summary": out.get("explored_summary", ""),
                }
                self._trigger_vlm_command(payload)
            elif act == "DOOR_REJECTED":
                if out.get("mark_closed_door"):
                    payload = {"command": "__mark_closed_door__", **out["mark_closed_door"]}
                    self._trigger_vlm_command(payload)
            elif act == "CLEAR_COSTMAPS_AND_RETRY_HOME":
                self._cancel_nav()
                self._clear_both_costmaps()
            elif act == "DONE":
                self._cancel_nav()
                dist_txt = (
                    f"{self.core.final_dist_to_home_m:.2f}m"
                    if self.core.final_dist_to_home_m is not None
                    else "n/a"
                )
                cov_m2 = float(self.core.last_coverage.get("known_free_m2", 0.0))
                done_line = (
                    f"[DONE] Autonomous mapping finished: {reason} | "
                    f"completed_cleanly={self.core.completed_cleanly} | dist_to_home={dist_txt} | cov={cov_m2:.1f}m2"
                )
                self.get_logger().info(done_line)
                self._write_state_log(done_line)
                self._save_map_if_configured()
                rclpy.shutdown()
                return

            # Clean human-readable logging on state/reason change or every 3s
            if reason != self._last_reason or (now - self._last_log_mono) >= 3.0:
                self._last_reason = reason
                self._last_log_mono = now
                g_txt = (
                    f"({self.core.active_goal_xy[0]:+.1f},{self.core.active_goal_xy[1]:+.1f})"
                    if self.core.active_goal_xy is not None
                    else "none"
                )
                bat_txt = f"{battery_soc:.0f}%" if battery_soc is not None else "n/a"
                elapsed = (now - self.core.start_mono) if self.core.start_mono else 0.0
                fp_frac = parsed_vlm.get("floor_path_area_frac") if isinstance(parsed_vlm, dict) else None
                if fp_frac is None and isinstance(vlm_guidance, dict) and isinstance(vlm_guidance.get("floor_path"), dict):
                    fp_frac = vlm_guidance["floor_path"].get("area_frac")
                fp_txt = f"{float(fp_frac) * 100.0:.0f}%" if isinstance(fp_frac, (int, float)) else "--"
                lm_n = int((vlm_guidance or {}).get("num_landmarks", 0)) if isinstance(vlm_guidance, dict) else 0
                cov_m2 = float(self.core.last_coverage.get("known_free_m2", 0.0))
                line = (
                    f"[NAV2] +{int(elapsed//60):02d}:{int(elapsed%60):02d} | state={self.core.state}"
                    f"{('/' + self.core.door_substate) if self.core.door_substate else ''} "
                    f"| act={act} | goal={g_txt} | cov={cov_m2:.1f}m2 | T={len(self.core.visited_targets)} "
                    f"| doors_q={self.core.door_queue.pending_count()} | vlm=fp:{fp_txt}/lm:{lm_n} "
                    f"| bat={bat_txt} | {reason}"
                )
                self.get_logger().info(line)
                self._write_state_log(line)

        def _write_summary(self) -> None:
            if self._summary_written:
                return
            self._summary_written = True
            summary = self.core.get_summary(time.monotonic())
            summary_path = Path("/tmp/go2_active_run_logs/explorer_summary.json")
            try:
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            except Exception:
                pass
            banner = (
                f"[SUMMARY] elapsed={summary['elapsed_sec']}s | state={summary['state']} "
                f"| T_regions={summary['visited_targets_count']} | bins_1m={summary['visited_1m_bins']} "
                f"| frontiers(sent={summary['frontiers_dispatched']}, ok={summary['frontiers_arrived']}, "
                f"blk={summary['frontiers_blacklisted']}) "
                f"| doors(total={summary['doors_total']}, entered={summary['doors_entered']}, "
                f"failed={summary['doors_failed']}, pending={summary['doors_pending']})"
            )
            self.get_logger().info(banner)
            self._write_state_log(banner)

        def _publish_markers(self) -> None:
            ma = MarkerArray()
            now_msg = self.get_clock().now().to_msg()
            pose, tf_map_ok = self._get_pose()

            # 1. Cyan T1..Tk visited target discs + floating labels (exact Foxglove namespaces)
            for idx, (tx, ty) in enumerate(self.core.visited_targets[-50:], start=1):
                md = Marker()
                md.header.frame_id = "map"
                md.header.stamp = now_msg
                md.ns = "explore_visited_regions"
                md.id = idx
                md.type = Marker.CYLINDER
                md.action = Marker.ADD
                md.pose.position.x = float(tx)
                md.pose.position.y = float(ty)
                md.pose.position.z = 0.02
                md.pose.orientation.w = 1.0
                md.scale.x = 2.4
                md.scale.y = 2.4
                md.scale.z = 0.03
                md.color.r = 0.20
                md.color.g = 0.78
                md.color.b = 0.98
                md.color.a = 0.22
                ma.markers.append(md)

                lbl = Marker()
                lbl.header.frame_id = "map"
                lbl.header.stamp = now_msg
                lbl.ns = "explore_visited_labels"
                lbl.id = idx
                lbl.type = Marker.TEXT_VIEW_FACING
                lbl.action = Marker.ADD
                lbl.pose.position.x = float(tx)
                lbl.pose.position.y = float(ty)
                lbl.pose.position.z = 0.35
                lbl.pose.orientation.w = 1.0
                lbl.scale.z = 0.35
                lbl.color.r = 1.0
                lbl.color.g = 1.0
                lbl.color.b = 1.0
                lbl.color.a = 0.95
                lbl.text = f"T{idx}"
                ma.markers.append(lbl)

            # 2. Active EXPLORE GOAL yellow beacon + connecting line + floating text label
            beacon = Marker()
            beacon.header.frame_id = "map"
            beacon.header.stamp = now_msg
            beacon.ns = "explore_active_goal"
            beacon.id = 0

            line = Marker()
            line.header.frame_id = "map"
            line.header.stamp = now_msg
            line.ns = "explore_active_goal"
            line.id = 1

            gtxt = Marker()
            gtxt.header.frame_id = "map"
            gtxt.header.stamp = now_msg
            gtxt.ns = "explore_active_goal"
            gtxt.id = 2

            if self.core.active_goal_xy is not None:
                gx, gy = float(self.core.active_goal_xy[0]), float(self.core.active_goal_xy[1])
                beacon.type = Marker.CYLINDER
                beacon.action = Marker.ADD
                beacon.pose.position.x = gx
                beacon.pose.position.y = gy
                beacon.pose.position.z = 0.45
                beacon.pose.orientation.w = 1.0
                beacon.scale.x = 0.36
                beacon.scale.y = 0.36
                beacon.scale.z = 0.90
                beacon.color.r = 1.0
                beacon.color.g = 0.85
                beacon.color.b = 0.10
                beacon.color.a = 0.92

                line.type = Marker.LINE_STRIP
                line.action = Marker.ADD
                line.pose.orientation.w = 1.0
                line.scale.x = 0.06
                line.color.r = 1.0
                line.color.g = 0.85
                line.color.b = 0.10
                line.color.a = 0.85
                p0 = Point(x=float(pose[0]), y=float(pose[1]), z=0.18)
                p1 = Point(x=gx, y=gy, z=0.18)
                line.points = [p0, p1]

                gtxt.type = Marker.TEXT_VIEW_FACING
                gtxt.action = Marker.ADD
                gtxt.pose.position.x = gx
                gtxt.pose.position.y = gy
                gtxt.pose.position.z = 1.15
                gtxt.pose.orientation.w = 1.0
                gtxt.scale.z = 0.32
                gtxt.color.r = 1.0
                gtxt.color.g = 0.92
                gtxt.color.b = 0.25
                gtxt.color.a = 1.0
                kind_lbl = {
                    "frontier": "EXPLORE GOAL",
                    "door_staging": "DOOR STAGING",
                    "door_through": "DOOR ENTRY",
                    "return_home": "RETURN HOME",
                }.get(self.core.active_goal_kind, "NAV2 GOAL")
                gtxt.text = f"{kind_lbl} ({gx:+.1f},{gy:+.1f})"
            else:
                beacon.action = Marker.DELETE
                line.action = Marker.DELETE
                gtxt.action = Marker.DELETE
            ma.markers.extend([beacon, line, gtxt])

            # 3. Color-coded Deferred / Queued Door markers (orange=queued, yellow=active, green=entered, red=failed)
            color_map = {
                "queued": (1.0, 0.55, 0.05),
                "active": (1.0, 0.92, 0.10),
                "entered": (0.15, 0.90, 0.30),
                "failed": (0.95, 0.20, 0.20),
            }
            for e in list(getattr(self.core.door_queue, "_entries", []))[-30:]:
                qid = int(e.get("queue_id", 0))
                dx, dy = float(e["door_xy"][0]), float(e["door_xy"][1])
                st = str(e.get("status", "queued"))
                cr, cg, cb = color_map.get(st, (1.0, 0.55, 0.05))

                qc = Marker()
                qc.header.frame_id = "map"
                qc.header.stamp = now_msg
                qc.ns = "explore_deferred_doors"
                qc.id = qid * 2
                qc.type = Marker.CYLINDER
                qc.action = Marker.ADD
                qc.pose.position.x = dx
                qc.pose.position.y = dy
                qc.pose.position.z = 0.55
                qc.pose.orientation.w = 1.0
                qc.scale.x = 0.28
                qc.scale.y = 0.28
                qc.scale.z = 1.10
                qc.color.r = cr
                qc.color.g = cg
                qc.color.b = cb
                qc.color.a = 0.80
                ma.markers.append(qc)

                qt = Marker()
                qt.header.frame_id = "map"
                qt.header.stamp = now_msg
                qt.ns = "explore_deferred_doors"
                qt.id = qid * 2 + 1
                qt.type = Marker.TEXT_VIEW_FACING
                qt.action = Marker.ADD
                qt.pose.position.x = dx
                qt.pose.position.y = dy
                qt.pose.position.z = 1.30
                qt.pose.orientation.w = 1.0
                qt.scale.z = 0.28
                qt.color.r = cr
                qt.color.g = cg
                qt.color.b = cb
                qt.color.a = 1.0
                fr = str(e.get("fail_reason", ""))
                qt.text = f"GAP #{qid} [{st}{(':' + fr) if fr else ''}]"
                ma.markers.append(qt)

            # 4. Floating Robot State Banner above Go2
            st_m = Marker()
            st_m.header.frame_id = "map"
            st_m.header.stamp = now_msg
            st_m.ns = "explore_state"
            st_m.id = 0
            st_m.type = Marker.TEXT_VIEW_FACING
            st_m.action = Marker.ADD
            st_m.pose.position.x = float(pose[0])
            st_m.pose.position.y = float(pose[1])
            st_m.pose.position.z = 1.05
            st_m.pose.orientation.w = 1.0
            st_m.scale.z = 0.28
            st_m.color.r = 0.95
            st_m.color.g = 0.98
            st_m.color.b = 1.0
            st_m.color.a = 0.95
            st_m.text = f"[NAV2: {self.core.last_status_banner}]"
            ma.markers.append(st_m)

            self.pub_markers.publish(ma)
            self.pub_foxglove_markers.publish(ma)

        def shutdown_safely(self) -> None:
            self._cancel_nav()
            self._write_summary()
            self._write_state_log("=== SESSION SHUTDOWN (Nav2 canceled; safety monitor zeros /cmd_vel) ===")
            try:
                self._state_log_fp.close()
            except Exception:
                pass
            self._save_map_if_configured()

    rclpy.init()
    node = Go2Nav2ExplorerNode()

    def _sig_handler(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("[STOP] Ctrl+C received — canceling Nav2 goal and zeroing /cmd_vel...")
    finally:
        node.shutdown_safely()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clean 3-State Live SLAM + Nav2 Autonomous Explorer for Unitree Go2")
    p.add_argument(
        "--max-duration-sec",
        type=float,
        default=0.0,
        help="Optional max exploration time in seconds (default 0 = UNLIMITED until floor is mapped or Ctrl+C).",
    )
    p.add_argument(
        "--min-battery-soc",
        type=float,
        default=5.0,
        help="Return home immediately when Go2 battery SoC drops below this percentage (default 5.0%%).",
    )
    p.add_argument(
        "--auto-save-map",
        type=str,
        default="",
        help="If set, automatically runs scripts/save_go2_map.sh <name> on completion or Ctrl+C.",
    )
    p.add_argument(
        "--mode",
        choices=("baseline", "belief", "vlm_chooser"),
        default="belief",
        help="Exploration mode: 'baseline' (pure SLAM+Nav2), 'belief' (Level 1-3 belief+disagreement), or 'vlm_chooser' (+safe VLM candidate ranking).",
    )
    p.add_argument(
        "--enable-topo-graph",
        dest="enable_topo_graph",
        action="store_true",
        default=False,
        help="Enable online TopologicalBeliefGraph (walked-waypoint multi-hop RETURN_HOME, portal hysteresis rerouting, VoI inspection, plateau deferral).",
    )
    p.add_argument(
        "--no-topo-graph",
        dest="enable_topo_graph",
        action="store_false",
        help="Disable TopologicalBeliefGraph (default for unconfounded baseline/belief arms).",
    )
    p.add_argument(
        "--params-file",
        type=str,
        default=str(REPO_ROOT / "ros2_rviz" / "go2_explorer_params.yaml"),
        help="Path to YAML parameter file for explorer & belief thresholds.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and log Nav2 goals without dispatching motion commands.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    _run_ros2_node(args)


if __name__ == "__main__":
    main()
