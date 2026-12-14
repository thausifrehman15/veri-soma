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

from ros2_rviz.go2_vlm_explorer import (
    DeferredDoorQueue,
    DoorVerifyController,
    FrontierBlacklist,
    LidarOpeningTracker,
    analyze_doorway_gap_from_scan,
    compute_grid_bfs_path_length,
    compute_scan_to_map_consistency,
    extract_vlm_guidance,
    find_best_frontier_bearing,
    find_unvisited_lidar_doorways,
    should_close_loop_return,
)

# ---------------------------------------------------------------------------
# Pure-Python constants & helpers (unit-testable without ROS 2)
# ---------------------------------------------------------------------------
FRONTIER_ARRIVE_DIST_M = 0.90
FRONTIER_GOAL_TIMEOUT_SEC = 22.0
FRONTIER_MAPPED_CHECK_RADIUS_M = 0.85
FRONTIER_PULLBACK_M = 0.55
FRONTIER_FREE_CLEARANCE_M = 0.25
STUCK_ABORT_SAME_SPOT_M = 0.45
STUCK_ABORT_TRIGGER_COUNT = 2
FRONTIER_ABORTS_TO_DOORS = 4
VLM_DWELL_SPACING_M = 4.50
VLM_DWELL_MID_CORRIDOR_M = 6.00
VLM_DWELL_FRAME_TIMEOUT_SEC = 6.0
VLM_DWELL_MAX_TOTAL_SEC = 6.5
DOOR_POS_DEDUP_M = 1.80
MAX_PENDING_WALL_BREAK_DOORS = 4
DOOR_STAGING_DIST_M = 0.95
DOOR_STAGING_TOL_M = 1.05
DOOR_THROUGH_DIST_M = 1.50
DOOR_ENTER_ARRIVE_TOL_M = 0.65
DOOR_MAX_RETRIES = 2
DOOR_MAX_TILT_ABORTS = 2
DOOR_STAGING_TIMEOUT_SEC = 14.0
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
    ) -> None:
        self.max_duration_sec = float(max_duration_sec)  # <= 0 means UNLIMITED
        self.min_battery_soc = float(min_battery_soc)
        self.no_frontier_sec_threshold = float(no_frontier_sec_threshold)
        self.imu_tilt_limit_deg = float(imu_tilt_limit_deg)
        self.frontier_arrive_dist_m = float(frontier_arrive_dist_m)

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
            "return_reason": self.return_reason,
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
                self.state = "DONE"
                return {"event": "RETURN_HOME_ARRIVED"}
            if kind == "door_staging" and self.state == "VERIFY_AND_ENTER_DOOR":
                self.door_substate = "WAIT_VLM"
                return {"event": "DOOR_STAGING_ARRIVED"}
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
                self.frontiers_arrived += 1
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
            # Re-attempt staging cleanly
            self.door_substate = "STAGING"
            return {"event": "DOOR_RETRY", "door_id": did, "retries": retries}

        if kind == "return_home" and status == "ABORTED":
            # Keep trying or finish safely if close
            return {"event": "RETURN_HOME_ABORTED"}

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
    ) -> Dict[str, Any]:
        """Evaluate one control tick and return the exact action for the ROS 2 node."""
        rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
        self.record_pose((rx, ry), now_mono)
        vg = vlm_guidance or {}

        if self.state == "DONE":
            self.last_status_banner = "DONE"
            return {"action": "DONE", "reason": self.return_reason or "mapping_complete"}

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
                self.frontiers_blacklisted += 1
            is_glass = str(forward_stall_reason or "glass_bump_stall") == "glass_bump_stall"
            if self.state == "VERIFY_AND_ENTER_DOOR" and self.active_door is not None:
                self._fail_active_door("glass_bump" if is_glass else "front_legs_stall")
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_goal_kind = ""
            if is_glass:
                wall_x = rx + 0.50 * math.cos(ryaw)
                wall_y = ry + 0.50 * math.sin(ryaw)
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

        # 1c. ACTIVE VLM CLOSED / GLASS DOOR SHIELD DURING EXPLORE_FRONTIER
        # When Qwen3-VL sees a closed or glass door ahead AND Go2's active frontier lies in that forward cone,
        # stop immediately, stamp a wide virtual wall on /go2/fused_map, blacklist that frontier, and reroute!
        if (
            self.state == "EXPLORE_FRONTIER"
            and (vg.get("glass_door_ahead") or vg.get("closed_door_ahead"))
            and self.active_goal_xy is not None
            and self.active_goal_kind == "frontier"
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

        # 1d. LIVE VLM HAZARD STOP & DIRECT PERSON YIELD (pauses Nav2 cleanly when lane is blocked)
        if vg.get("hazard_stop"):
            if self.active_goal_xy is not None and self.active_goal_kind == "frontier":
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                self.frontiers_blacklisted += 1
            self.nav_busy = False
            self.active_goal_xy = None
            self.active_goal_kind = ""
            self.last_status_banner = "VLM_HAZARD_HOLD"
            return {"action": "VLM_HAZARD_HOLD", "reason": "VLM_HAZARD_STOP"}

        if vg.get("person_blocking"):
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

        # 3. STATE: RETURN_HOME
        if self.state == "RETURN_HOME":
            if should_close_loop_return(True, False, (rx, ry), self.start_xy, close_radius_m=1.5):
                self.state = "DONE"
                self.nav_busy = False
                return {"action": "DONE", "reason": f"returned_home ({self.return_reason})"}
            if not self.nav_busy and self.start_xy is not None:
                self.active_goal_xy = self.start_xy
                self.active_goal_yaw = math.atan2(self.start_xy[1] - ry, self.start_xy[0] - rx)
                self.active_goal_kind = "return_home"
                self.nav_busy = True
                return {
                    "action": "NAV_TO_POSE",
                    "kind": "return_home",
                    "xy": self.start_xy,
                    "yaw": self.active_goal_yaw,
                    "reason": f"RETURN_HOME ({self.return_reason})",
                }
            return {"action": "WAIT_NAV", "reason": f"RETURN_HOME ({self.return_reason})"}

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

        # Check if we should pause MID-CORRIDOR (>= 4.0 m traveled since last VLM dwell) to mark tables/chairs/doors
        dist_since_dwell = math.hypot(rx - self._last_vlm_dwell_xy[0], ry - self._last_vlm_dwell_xy[1])
        if vlm_available and self.nav_busy and dist_since_dwell >= VLM_DWELL_MID_CORRIDOR_M:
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

        # If Nav2 is already committed to a frontier goal, DO NOT ping-pong / preempt it!
        # Only pick a new frontier when: (a) arrived within arrive_dist_m, (b) raw frontier's
        # unknown cells are already mapped, (c) goal timed out (45s), or (d) Nav2 returned SUCCEEDED/ABORTED.
        if self.nav_busy and self.active_goal_kind == "frontier" and self.active_goal_xy is not None:
            dist_to_cur = math.hypot(self.active_goal_xy[0] - rx, self.active_goal_xy[1] - ry)
            goal_age = float(now_mono) - self.active_goal_sent_mono
            check_xy = self.active_raw_frontier_xy or self.active_goal_xy
            still_unmapped = is_goal_still_unmapped_frontier(
                grid_data, grid_width, grid_height, grid_resolution, grid_origin_xy, check_xy
            )
            if goal_age >= FRONTIER_GOAL_TIMEOUT_SEC:
                self.blacklist.record_failure(self.active_goal_xy, float(now_mono))
                if self.active_raw_frontier_xy is not None:
                    self.blacklist.record_failure(self.active_raw_frontier_xy, float(now_mono))
                self.frontiers_blacklisted += 1
                self._consec_frontier_aborts += 1
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_raw_frontier_xy = None
                self.active_goal_kind = ""
            elif dist_to_cur <= self.frontier_arrive_dist_m or not still_unmapped:
                self.frontiers_arrived += 1
                self._consec_frontier_aborts = 0
                self._same_spot_aborts = 0
                self.nav_busy = False
                self.active_goal_xy = None
                self.active_raw_frontier_xy = None
                self.active_goal_kind = ""
            else:
                self.no_frontier_since_mono = None
                return {"action": "WAIT_NAV", "reason": "EXPLORE_FRONTIER"}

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

        # Between frontiers: real vlm_seq-synchronized keyframe dwell every 3.5 m!
        if vlm_available and dist_since_dwell >= VLM_DWELL_SPACING_M:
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

        best = None
        if grid_data is not None and grid_width >= 3 and grid_height >= 3 and grid_resolution > 0.0:
            best = find_best_frontier_bearing(
                grid_data,
                grid_width,
                grid_height,
                grid_resolution,
                grid_origin_xy,
                (rx, ry, ryaw),
                min_dist_m=1.4,
                max_dist_m=40.0,
                visited_bins=self.visited_bins,
                visited_targets=self.visited_targets,
                blacklist=self.blacklist,
                now_mono=now_mono,
                current_goal_xy=None,
                preferred_lidar_bearing_rad=preferred_lidar_bearing_rad,
            )

        if best is None:
            if self.no_frontier_since_mono is None:
                self.no_frontier_since_mono = now_mono
            elapsed_nf = now_mono - self.no_frontier_since_mono
            if elapsed_nf >= self.no_frontier_sec_threshold:
                if self.door_queue.pending_count() > 0:
                    self.state = "VERIFY_AND_ENTER_DOOR"
                    self.door_substate = ""
                    self.nav_busy = False
                    self.active_goal_xy = None
                    self.active_raw_frontier_xy = None
                    self.active_goal_kind = ""
                    return {"action": "CANCEL_NAV", "reason": "SWITCH_TO_DOOR_QUEUE"}
                self.return_reason = "all_frontiers_and_doors_mapped"
                self._enter_return_home()
                return {"action": "CANCEL_NAV", "reason": "ALL_MAPPED_RETURN_HOME"}
            return {"action": "WAIT_NAV" if self.nav_busy else "IDLE", "reason": f"NO_FRONTIER_WAIT ({elapsed_nf:.1f}s)"}

        # Valid reachable frontier exists — pull 0.55m into guaranteed free space so Nav2 never fails on edge cells!
        self.no_frontier_since_mono = None
        raw_fx, raw_fy = float(best[0]), float(best[1])
        safe_fx, safe_fy = pull_goal_into_free_space(
            grid_data,
            grid_width,
            grid_height,
            grid_resolution,
            grid_origin_xy,
            (raw_fx, raw_fy),
            (rx, ry),
        )
        goal_yaw = math.atan2(raw_fy - ry, raw_fx - rx)
        self.active_raw_frontier_xy = (raw_fx, raw_fy)
        self.active_goal_xy = (safe_fx, safe_fy)
        self.active_goal_yaw = goal_yaw
        self.active_goal_kind = "frontier"
        self.active_goal_sent_mono = float(now_mono)
        self.nav_busy = True
        self.frontiers_dispatched += 1
        return {
            "action": "NAV_TO_POSE",
            "kind": "frontier",
            "xy": (safe_fx, safe_fy),
            "raw_xy": (raw_fx, raw_fy),
            "yaw": goal_yaw,
            "reason": "EXPLORE_FRONTIER",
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
            self.door_verifier.reset()
            d_xy = (float(popped["door_xy"][0]), float(popped["door_xy"][1]))
            app_xy = popped.get("approach_xy")
            staging, through = compute_door_staging_and_through(d_xy, app_xy, (rx, ry))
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

        # 2. Substate STAGING: let Nav2 drive cleanly to staging pose facing the door (with 22s timeout)
        if self.door_substate == "STAGING":
            if self.active_door_staging_since > 0.0 and (float(now_mono) - self.active_door_staging_since) >= DOOR_STAGING_TIMEOUT_SEC:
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

        # 3. Substate WAIT_VLM: pause cleanly and run DoorVerifyController (1-2 fresh VLM frames)
        if self.door_substate == "WAIT_VLM":
            # Ensure DoorVerifyController knows staging pose is already satisfied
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
                cmd = res.get("cmd") or (0.0, 0.0)
                return {
                    "action": "CMD_VEL",
                    "vx": float(cmd[0]),
                    "vyaw": float(cmd[1]),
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
    from geometry_msgs.msg import Point, PoseStamped, Twist
    from nav2_msgs.action import NavigateToPose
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
            )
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
            self.create_subscription(String, "/go2/safety/overhead_obstacle", self._on_overhead, 10)
            self.create_subscription(String, "/go2/safety/rear_blocked", self._on_rear_blocked, 10)
            self.create_subscription(String, "/go2/safety/forward_stall", self._on_forward_stall, 10)
            if LowState is not None:
                self.create_subscription(LowState, "/lf/lowstate", self._on_lowstate, sensor_qos)

            # Publishers & Nav2 ActionClient
            # Note: publish visualization arrow to /go2/explorer/goal_pose (NOT /goal_pose, which
            # bt_navigator subscribes to and would cause duplicate goal preemption!)
            # Mirror all Foxglove markers onto BOTH /go2/explore/markers AND /go2/aruco_markers
            # (the topic displayed by go2_foxglove_layout.json)!
            self.pub_cmd_vel = self.create_publisher(Twist, "/cmd_vel", 10)
            self.pub_goal_pose = self.create_publisher(PoseStamped, "/go2/explorer/goal_pose", 10)
            self.pub_vlm_cmd = self.create_publisher(String, "/go2/vlm/command", 10)
            self.pub_markers = self.create_publisher(MarkerArray, "/go2/explore/markers", 10)
            self.pub_foxglove_markers = self.create_publisher(MarkerArray, "/go2/aruco_markers", 10)
            self.nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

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

        def _get_pose(self) -> Tuple[float, float, float]:
            try:
                tf = self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
                tr = tf.transform.translation
                rot = tf.transform.rotation
                _, _, yaw = quaternion_to_rpy(rot.x, rot.y, rot.z, rot.w)
                return (float(tr.x), float(tr.y), yaw)
            except Exception:
                with self._lock:
                    return self._odom_pose

        # ---- Nav2 helpers ----
        def _publish_zero_cmd(self, count: int = 1) -> None:
            msg = Twist()
            for _ in range(max(1, count)):
                self.pub_cmd_vel.publish(msg)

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
            pose_now = self._get_pose()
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
            pose = self._get_pose()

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

            # Execute brief symmetric pull-off step (forward after rear hit; backward after front/glass/overhead/pocket hit)
            if now < self._escape_until:
                if not self.args.dry_run:
                    vx_esc = float(self._escape_vx)
                    # Guard forward pull-off against front LiDAR obstacle (< 0.55 m)
                    if vx_esc > 0.0 and scan_ranges is not None and ang_inc != 0.0:
                        n_r = len(scan_ranges)
                        mid = int(round((0.0 - ang_min) / max(1e-6, abs(ang_inc))))
                        hw = max(3, int(round(math.radians(20.0) / max(1e-6, abs(ang_inc)))))
                        vals = [
                            float(r)
                            for r in scan_ranges[max(0, mid - hw) : min(n_r, mid + hw + 1)]
                            if math.isfinite(float(r)) and float(r) >= 0.15
                        ]
                        if vals and min(vals) < 0.55:
                            vx_esc = 0.0
                    t = Twist()
                    t.linear.x = vx_esc
                    self.pub_cmd_vel.publish(t)
                return

            # Follow pocket pull-back with a clean in-place turn toward the clearer side
            if now < self._escape_turn_until:
                if not self.args.dry_run:
                    t = Twist()
                    t.angular.z = float(self._escape_turn_vyaw)
                    self.pub_cmd_vel.publish(t)
                return

            # 1) Continuous side-opening detection from live LiDAR -> DeferredDoorQueue
            if scan_ranges is not None and ang_inc != 0.0:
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

            # 2) Periodic map wall-break door detection (catches doors passed while turning)
            if (
                grid_data is not None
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
                        dxy = map_door["door_xy"]
                        did = self.core.enqueue_door_candidate(
                            (float(dxy[0]), float(dxy[1])),
                            (pose[0], pose[1]),
                            gap_width_m=float(map_door.get("width_m", 1.0)),
                            source="map_wall_break",
                            now_mono=now,
                        )
                        if did is not None:
                            log_line = (
                                f"[DOOR-QUEUE] Queued GAP #{did} (map_wall_break) at ({dxy[0]:+.2f}, {dxy[1]:+.2f}) "
                                f"w={float(map_door.get('width_m', 1.0)):.2f}m"
                            )
                            self.get_logger().info(log_line)
                            self._write_state_log(log_line)
                except Exception:
                    pass

            # 3) VLM known_open_doors & closed-door re-validation sync
            if vlm_guidance:
                try:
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
            live_door_gap = (
                analyze_doorway_gap_from_scan(scan_ranges, ang_min, ang_inc)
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
            )

            act = str(out.get("action", "IDLE"))
            reason = str(out.get("reason", ""))

            # Execute action
            if act == "EMERGENCY_STOP":
                self._cancel_nav()
                self._publish_zero_cmd(3)
            elif act == "OVERHEAD_ABORT":
                self._cancel_nav()
                self._publish_zero_cmd(2)
                self._escape_vx = float(out.get("escape_vx", OVERHEAD_BACKUP_VX))
                self._escape_until = now + OVERHEAD_BACKUP_SEC
            elif act in ("GLASS_BUMP_PROVEN", "FRONT_STALL_ESCAPE", "GLASS_BARRIER_STOP"):
                self._cancel_nav()
                self._publish_zero_cmd(2)
                if out.get("mark_closed_door"):
                    payload = {"command": "__mark_closed_door__", **out["mark_closed_door"]}
                    self._trigger_vlm_command(payload)
                if out.get("escape_vx"):
                    self._escape_vx = float(out["escape_vx"])
                    self._escape_until = now + ESCAPE_STEP_SEC
            elif act == "REAR_BLOCKED_REPLAN":
                self._cancel_nav()
                self._publish_zero_cmd(1)
                if out.get("escape_vx"):
                    self._escape_vx = float(out["escape_vx"])
                    self._escape_until = now + ESCAPE_STEP_SEC
            elif act == "STUCK_POCKET_ESCAPE":
                self._cancel_nav()
                self._publish_zero_cmd(2)
                self._escape_vx = float(out.get("escape_vx", -0.18))
                self._escape_until = now + ESCAPE_STEP_SEC
                # Choose clearer left (+0.65) vs right (-0.65) side from live LiDAR
                turn_sign = 1.0
                if scan_ranges is not None and ang_inc != 0.0:
                    left_vals: List[float] = []
                    right_vals: List[float] = []
                    for i, r in enumerate(scan_ranges):
                        rf = float(r)
                        if not math.isfinite(rf) or rf < 0.15 or rf > 12.0:
                            continue
                        a = wrap_pi(ang_min + i * ang_inc)
                        if 0.35 <= a <= 1.80:
                            left_vals.append(rf)
                        elif -1.80 <= a <= -0.35:
                            right_vals.append(rf)
                    l_avg = float(np.mean(left_vals)) if left_vals else 0.0
                    r_avg = float(np.mean(right_vals)) if right_vals else 0.0
                    turn_sign = 1.0 if l_avg >= r_avg else -1.0
                self._escape_turn_vyaw = 0.65 * turn_sign
                self._escape_turn_until = self._escape_until + float(out.get("turn_sec", 1.10))
            elif act == "VLM_KEYFRAME_DWELL":
                if out.get("cancel_nav"):
                    self._cancel_nav()
                self._publish_zero_cmd(2)
                if out.get("request_vlm"):
                    self._trigger_vlm_command("__EXPLORE_SCAN__")
            elif act in ("VLM_HAZARD_HOLD", "VLM_PERSON_YIELD", "CANCEL_NAV"):
                self._cancel_nav()
                self._publish_zero_cmd(1)
            elif act == "NAV_TO_POSE":
                if out.get("mark_open_door"):
                    payload = {"command": "__mark_open_door__", **out["mark_open_door"]}
                    self._trigger_vlm_command(payload)
                self._send_nav_goal(tuple(out["xy"]), float(out["yaw"]), str(out.get("kind", "frontier")))
            elif act == "CMD_VEL":
                if not self.args.dry_run:
                    t = Twist()
                    t.linear.x = float(out.get("vx", 0.0))
                    t.angular.z = float(out.get("vyaw", 0.0))
                    self.pub_cmd_vel.publish(t)
            elif act == "REQUEST_VLM":
                self._publish_zero_cmd(1)
                self._trigger_vlm_command("__EXPLORE_SCAN__")
            elif act == "DOOR_REJECTED":
                if out.get("mark_closed_door"):
                    payload = {"command": "__mark_closed_door__", **out["mark_closed_door"]}
                    self._trigger_vlm_command(payload)
            elif act == "DONE":
                self._cancel_nav()
                self._publish_zero_cmd(5)
                self.get_logger().info(f"[DONE] Autonomous mapping finished: {reason}")
                self._write_state_log(f"[DONE] {reason}")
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
                fp_txt = f"{float(fp_frac) * 100.0:.0f}%" if isinstance(fp_frac, (int, float)) else "--"
                lm_n = int((vlm_guidance or {}).get("num_landmarks", 0)) if isinstance(vlm_guidance, dict) else 0
                line = (
                    f"[NAV2] +{int(elapsed//60):02d}:{int(elapsed%60):02d} | state={self.core.state}"
                    f"{('/' + self.core.door_substate) if self.core.door_substate else ''} "
                    f"| act={act} | goal={g_txt} | T={len(self.core.visited_targets)} "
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
            pose = self._get_pose()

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
            self._publish_zero_cmd(5)
            self._write_summary()
            self._write_state_log("=== SESSION SHUTDOWN (safe zero /cmd_vel) ===")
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
