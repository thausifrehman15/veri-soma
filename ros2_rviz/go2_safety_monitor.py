#!/usr/bin/env python3
"""Standalone 10 Hz hardware safety monitor and sole /cmd_vel publisher for Unitree Go2.

Level 1 fast geometric/proprioceptive safety loop with ZERO VLM dependency:
  - Subscribes to /cmd_vel_nav (from Nav2 velocity_smoother + behavior_server)
  - Subscribes to /scan, /go2/imu, /go2/odom, and /go2/safety/{overhead_obstacle,rear_blocked,forward_stall}
  - Publishes gated /cmd_vel to go2_rviz_bridge.py (sole /cmd_vel publisher in the autonomous stack)
  - Publishes JSON telemetry on /go2/safety/status for go2_nav2_explorer.py

Hard guards (strict priority, always outranking Nav2):
  1. IMU tilt >= 15 deg -> immediate zero /cmd_vel
  2. Stale /scan (> 1.0 s) or stale /go2/odom (> 1.0 s) -> immediate zero /cmd_vel
  3. Bounded guarded escapes for overhead canopy, proprioceptive rear contact, or forward stall
  4. /cmd_vel_nav deadman timeout (> 0.50 s since last message) -> immediate zero /cmd_vel
  5. Front LiDAR hard stop (< 0.28 m) -> clamp forward vx <= 0.0
  6. Clean SIGINT/SIGTERM -> 5x zero /cmd_vel
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _tilt_deg_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        return 0.0
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    gz = 1.0 - 2.0 * (qx * qx + qy * qy)
    gz = max(-1.0, min(1.0, gz))
    return math.degrees(math.acos(gz))


def _sector_min_from_ranges(
    ranges: Any,
    angle_min: float,
    angle_increment: float,
    min_deg: float,
    max_deg: float,
) -> Optional[float]:
    arr = np.asarray(ranges, dtype=np.float64)
    if arr.size == 0 or angle_increment == 0.0:
        return None
    angles = angle_min + np.arange(arr.size, dtype=np.float64) * angle_increment
    angles = np.arctan2(np.sin(angles), np.cos(angles))
    lo = math.radians(float(min_deg))
    hi = math.radians(float(max_deg))
    mask = (angles >= lo) & (angles <= hi) & np.isfinite(arr) & (arr > 0.08) & (arr < 25.0)
    if not np.any(mask):
        return None
    return float(np.min(arr[mask]))


def _front_min_from_ranges(
    ranges: Any,
    angle_min: float,
    angle_increment: float,
    half_angle_deg: float = 30.0,
) -> Optional[float]:
    return _sector_min_from_ranges(ranges, angle_min, angle_increment, -half_angle_deg, half_angle_deg)


class SafetyMonitorCore:
    """Pure-Python deterministic 10 Hz safety filter (unit-testable without ROS 2)."""

    def __init__(
        self,
        *,
        cmd_vel_nav_deadman_sec: float = 0.50,
        scan_stale_sec: float = 1.00,
        odom_stale_sec: float = 1.00,
        imu_tilt_limit_deg: float = 15.0,
        front_stop_dist_m: float = 0.46,
        front_slow_dist_m: float = 0.76,
        turn_stop_dist_m: float = 0.36,
        overhead_backup_vx: float = -0.18,
        overhead_backup_sec: float = 0.65,
        escape_step_vx: float = 0.16,
        escape_step_sec: float = 0.55,
    ) -> None:
        self.cmd_vel_nav_deadman_sec = float(cmd_vel_nav_deadman_sec)
        self.scan_stale_sec = float(scan_stale_sec)
        self.odom_stale_sec = float(odom_stale_sec)
        self.imu_tilt_limit_deg = float(imu_tilt_limit_deg)
        self.front_stop_dist_m = float(front_stop_dist_m)
        self.front_slow_dist_m = max(float(front_slow_dist_m), self.front_stop_dist_m + 0.05)
        self.turn_stop_dist_m = float(turn_stop_dist_m)
        self.overhead_backup_vx = float(overhead_backup_vx)
        self.overhead_backup_sec = float(overhead_backup_sec)
        self.escape_step_vx = float(escape_step_vx)
        self.escape_step_sec = float(escape_step_sec)

        self._escape_until_mono: float = 0.0
        self._escape_cooldown_until_mono: float = 0.0
        self._escape_vx: float = 0.0
        self._escape_kind: str = ""
        self._escape_reason: str = ""
        self._escape_seq: int = 0
        self._prev_overhead: bool = False
        self._prev_rear_blocked: bool = False
        self._prev_forward_stall: bool = False
        # 3-phase turn-first pocket escape: Phase 1 turn clearer side -> Phase 2 turn opposite -> Phase 3 guarded backup
        # (plus guarded forward nudge if triggered in wide-open space >= 0.90 m to step off stale costmap pixels)
        self._pocket_active: bool = False
        self._pocket_start_mono: float = 0.0
        self._pocket_prefer_dir: int = 1
        self._pocket_last_req_seq: int = 0
        self._pocket_started_open_front: bool = False
        self._pocket_fwd_until_mono: float = 0.0
        # Short latch for turn-direction flip so 10 Hz Nav2 ticks never chatter against a wall
        self._turn_flip_dir: int = 0
        self._turn_flip_until_mono: float = 0.0

    def step(
        self,
        *,
        now_mono: float,
        cmd_vel_nav: Tuple[float, float, float],
        cmd_vel_nav_stamp_mono: Optional[float],
        scan_front_min_m: Optional[float],
        scan_stamp_mono: Optional[float],
        odom_stamp_mono: Optional[float],
        imu_tilt_deg: float = 0.0,
        overhead_obstacle: bool = False,
        rear_blocked: bool = False,
        forward_stall: bool = False,
        forward_stall_reason: str = "",
        pocket_escape_req: Optional[Tuple[int, int]] = None,
        scan_left_min_m: Optional[float] = None,
        scan_right_min_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute gated (vx, vy, vyaw) and safety status dictionary."""
        now_m = float(now_mono)
        nav_age = (now_m - float(cmd_vel_nav_stamp_mono)) if cmd_vel_nav_stamp_mono is not None else float("inf")
        scan_age = (now_m - float(scan_stamp_mono)) if scan_stamp_mono is not None else float("inf")
        odom_age = (now_m - float(odom_stamp_mono)) if odom_stamp_mono is not None else float("inf")

        def _out(
            vx: float,
            vy: float,
            vyaw: float,
            safe: bool,
            reason: str,
            escape_active: bool = False,
        ) -> Dict[str, Any]:
            return {
                "cmd_vel": (round(float(vx), 4), round(float(vy), 4), round(float(vyaw), 4)),
                "safe": bool(safe),
                "reason": str(reason),
                "escape_active": bool(escape_active),
                "escape_kind": self._escape_kind if escape_active else "",
                "escape_reason": self._escape_reason if escape_active else "",
                "escape_seq": int(self._escape_seq),
                "imu_tilt_deg": round(float(imu_tilt_deg), 2),
                "scan_front_min_m": None if scan_front_min_m is None else round(float(scan_front_min_m), 3),
                "scan_left_min_m": None if scan_left_min_m is None else round(float(scan_left_min_m), 3),
                "scan_right_min_m": None if scan_right_min_m is None else round(float(scan_right_min_m), 3),
                "scan_age_sec": None if not math.isfinite(scan_age) else round(scan_age, 3),
                "odom_age_sec": None if not math.isfinite(odom_age) else round(odom_age, 3),
                "cmd_vel_nav_age_sec": None if not math.isfinite(nav_age) else round(nav_age, 3),
            }

        # 1. Hard IMU tilt emergency stop (always highest priority)
        if float(imu_tilt_deg) >= self.imu_tilt_limit_deg:
            self._escape_until_mono = 0.0
            self._pocket_active = False
            self._pocket_fwd_until_mono = 0.0
            return _out(0.0, 0.0, 0.0, False, f"IMU_TILT_STOP ({imu_tilt_deg:.1f}deg)")

        # 2. Stale /scan or /go2/odom watchdog
        if scan_age > self.scan_stale_sec:
            self._escape_until_mono = 0.0
            self._pocket_active = False
            self._pocket_fwd_until_mono = 0.0
            return _out(0.0, 0.0, 0.0, False, "STALE_SCAN_WATCHDOG")
        if odom_age > self.odom_stale_sec:
            self._escape_until_mono = 0.0
            self._pocket_active = False
            self._pocket_fwd_until_mono = 0.0
            return _out(0.0, 0.0, 0.0, False, "STALE_ODOM_WATCHDOG")

        # Track rising edges so a persistent alert pulse NEVER re-triggers endless escapes
        ovh_rising = bool(overhead_obstacle) and not self._prev_overhead
        rear_rising = bool(rear_blocked) and not self._prev_rear_blocked
        fwd_rising = bool(forward_stall) and not self._prev_forward_stall
        self._prev_overhead = bool(overhead_obstacle)
        self._prev_rear_blocked = bool(rear_blocked)
        self._prev_forward_stall = bool(forward_stall)

        # 3. Handle conflicting simultaneous front+rear blocks cleanly (zero hold, no oscillation!)
        if rear_blocked and (overhead_obstacle or forward_stall):
            self._escape_until_mono = 0.0
            self._escape_cooldown_until_mono = max(self._escape_cooldown_until_mono, now_m + 1.0)
            return _out(0.0, 0.0, 0.0, False, "BOTH_ENDS_BLOCKED_HOLD", escape_active=False)

        # Trigger bounded guarded escape ONLY on a rising edge when no escape is active and cooldown elapsed
        if now_m >= self._escape_until_mono and now_m >= self._escape_cooldown_until_mono:
            if ovh_rising:
                self._escape_seq += 1
                self._escape_kind = "OVERHEAD_ABORT"
                self._escape_reason = "OVERHEAD_CANOPY_GUARD"
                self._escape_vx = self.overhead_backup_vx
                self._escape_until_mono = now_m + self.overhead_backup_sec
                self._escape_cooldown_until_mono = self._escape_until_mono + 1.5
            elif rear_rising:
                self._escape_seq += 1
                self._escape_kind = "REAR_BLOCKED"
                self._escape_reason = "REAR_CONTACT_STALL_STEP_FWD"
                self._escape_vx = abs(self.escape_step_vx)
                self._escape_until_mono = now_m + self.escape_step_sec
                self._escape_cooldown_until_mono = self._escape_until_mono + 1.5
            elif fwd_rising:
                self._escape_seq += 1
                self._escape_kind = "FORWARD_STALL"
                self._escape_reason = str(forward_stall_reason or "glass_bump_stall")
                self._escape_vx = -abs(self.escape_step_vx)
                self._escape_until_mono = now_m + self.escape_step_sec
                self._escape_cooldown_until_mono = self._escape_until_mono + 1.5

        # Execute active bounded escape (always guarded against secondary collisions)
        if now_m < self._escape_until_mono:
            evx = self._escape_vx
            if evx < 0.0 and rear_blocked:
                self._escape_until_mono = 0.0
                self._escape_cooldown_until_mono = now_m + 1.5
                return _out(0.0, 0.0, 0.0, False, "ESCAPE_ABORTED_REAR_BLOCKED")
            if evx > 0.0 and scan_front_min_m is not None and scan_front_min_m < self.front_stop_dist_m:
                self._escape_until_mono = 0.0
                self._escape_cooldown_until_mono = now_m + 1.5
                return _out(0.0, 0.0, 0.0, False, "ESCAPE_ABORTED_FRONT_OBSTACLE")
            return _out(evx, 0.0, 0.0, False, f"GUARDED_ESCAPE:{self._escape_kind}", escape_active=True)

        # 3b. 3-phase turn-first POCKET_ESCAPE (turn clearer side -> turn opposite -> last-resort guarded pull-back)
        if pocket_escape_req is not None:
            req_seq, pref_dir = int(pocket_escape_req[0]), (1 if int(pocket_escape_req[1]) >= 0 else -1)
            if (
                req_seq > self._pocket_last_req_seq
                and not self._pocket_active
                and now_m >= self._escape_cooldown_until_mono
            ):
                self._pocket_last_req_seq = req_seq
                self._pocket_active = True
                self._pocket_start_mono = now_m
                self._pocket_prefer_dir = pref_dir
                self._pocket_started_open_front = (
                    scan_front_min_m is not None and float(scan_front_min_m) >= 0.90
                )
                self._pocket_fwd_until_mono = 0.0
                self._escape_seq += 1
                self._escape_kind = "POCKET_ESCAPE"
                self._escape_reason = "turn_first_pocket_escape"

        left_blocked = scan_left_min_m is not None and float(scan_left_min_m) < self.turn_stop_dist_m
        right_blocked = scan_right_min_m is not None and float(scan_right_min_m) < self.turn_stop_dist_m
        front_blocked = scan_front_min_m is not None and float(scan_front_min_m) < self.front_stop_dist_m

        if self._pocket_active:
            # Active guarded forward nudge when pocket escape triggered in wide-open space (steps off stale cell)
            if self._pocket_fwd_until_mono > 0.0:
                if (
                    forward_stall
                    or overhead_obstacle
                    or (scan_front_min_m is not None and float(scan_front_min_m) < 0.65)
                ):
                    self._pocket_active = False
                    self._pocket_fwd_until_mono = 0.0
                    self._escape_cooldown_until_mono = now_m + 1.5
                    return _out(0.0, 0.0, 0.0, False, "POCKET_ESCAPE_FWD_ABORTED_OBSTACLE")
                if now_m < self._pocket_fwd_until_mono:
                    return _out(0.20, 0.0, 0.0, False, "POCKET_ESCAPE_STEP_FWD", escape_active=True)
                self._pocket_active = False
                self._pocket_fwd_until_mono = 0.0
                self._escape_cooldown_until_mono = now_m + 1.5

        if self._pocket_active:
            p_elapsed = now_m - self._pocket_start_mono
            pref_blocked = left_blocked if self._pocket_prefer_dir > 0 else right_blocked
            opp_blocked = right_blocked if self._pocket_prefer_dir > 0 else left_blocked
            # Phase 1 (0..1.4s): turn toward clearer side; immediately skip to Phase 2 if that side is blocked!
            if p_elapsed < 1.4 and not pref_blocked:
                if p_elapsed >= 0.30 and scan_front_min_m is not None and scan_front_min_m >= 0.90:
                    if self._pocket_started_open_front and not forward_stall and not overhead_obstacle:
                        self._pocket_fwd_until_mono = now_m + 0.90
                        return _out(0.20, 0.0, 0.0, False, "POCKET_ESCAPE_STEP_FWD", escape_active=True)
                    self._pocket_active = False
                    self._escape_cooldown_until_mono = now_m + 1.5
                else:
                    vyaw_p = 0.65 * float(self._pocket_prefer_dir)
                    return _out(0.0, 0.0, vyaw_p, False, "POCKET_ESCAPE_TURN_1", escape_active=True)
            # Phase 2 (1.4..3.6s, or immediate fallback if Phase 1 side blocked): turn opposite side if clear!
            elif p_elapsed < 3.6 and not opp_blocked:
                if scan_front_min_m is not None and scan_front_min_m >= 0.90:
                    if self._pocket_started_open_front and not forward_stall and not overhead_obstacle:
                        self._pocket_fwd_until_mono = now_m + 0.90
                        return _out(0.20, 0.0, 0.0, False, "POCKET_ESCAPE_STEP_FWD", escape_active=True)
                    self._pocket_active = False
                    self._escape_cooldown_until_mono = now_m + 1.5
                else:
                    vyaw_p = -0.65 * float(self._pocket_prefer_dir)
                    return _out(0.0, 0.0, vyaw_p, False, "POCKET_ESCAPE_TURN_2", escape_active=True)
            # Phase 3 (3.6..4.25s, or immediate fallback if BOTH turn sides blocked): guarded short pull-back
            elif p_elapsed < 4.25:
                if rear_blocked:
                    self._pocket_active = False
                    self._escape_cooldown_until_mono = now_m + 1.5
                    return _out(0.0, 0.0, 0.0, False, "POCKET_ESCAPE_ABORTED_REAR_BLOCKED")
                return _out(-0.16, 0.0, 0.0, False, "POCKET_ESCAPE_BACKUP_LAST_RESORT", escape_active=True)
            else:
                self._pocket_active = False
                self._escape_cooldown_until_mono = now_m + 1.5

        # 4. /cmd_vel_nav deadman timeout (if Nav2 stalls/dies, robot stops within ~0.5 s)
        if nav_age > self.cmd_vel_nav_deadman_sec:
            return _out(0.0, 0.0, 0.0, True, "CMD_VEL_NAV_DEADMAN")

        vx, vy, vyaw = float(cmd_vel_nav[0]), float(cmd_vel_nav[1]), float(cmd_vel_nav[2])

        # 5a. Swept-corner turn guard (protects Go2's 0.72m body & +0.36m LiDAR dome when turning near walls!)
        # Rule:
        #   - When pivoting (vx < 0.08) or front_blocked: if blocked turning one way -> flip to opposite
        #     clear side; if BOTH turns blocked -> back up slowly (unless rear_blocked -> zero hold).
        #   - When driving forward through an open doorway (vx >= 0.08 and NOT front_blocked): NEVER slam
        #     vx=0 and spin Go2 out of the doorway; simply straighten vyaw=0 if a jamb is < turn_stop_dist_m.
        if abs(vyaw) > 0.05:
            want_left = vyaw > 0.0
            want_blocked = left_blocked if want_left else right_blocked
            opp_blocked = right_blocked if want_left else left_blocked
            is_pivoting = (vx < 0.08) or front_blocked
            if want_blocked:
                if not is_pivoting:
                    # Forward driving with clear front -> straighten through narrow doorway without scraping jamb
                    return _out(min(vx, 0.22), 0.0, 0.0, True, "FORWARD_SIDE_CLEAR_STRAIGHT")
                if not opp_blocked:
                    flip_dir = -1 if want_left else 1
                    self._turn_flip_dir = flip_dir
                    self._turn_flip_until_mono = now_m + 0.75
                    flip_vyaw = float(flip_dir) * max(0.45, min(0.75, abs(vyaw)))
                    side_lbl = "LEFT" if want_left else "RIGHT"
                    opp_lbl = "RIGHT" if want_left else "LEFT"
                    return _out(0.0, 0.0, flip_vyaw, False, f"TURN_{side_lbl}_BLOCKED_FLIP_{opp_lbl}")
                # Both left and right turning arcs are blocked!
                if rear_blocked:
                    return _out(0.0, 0.0, 0.0, False, "ALL_SIDES_BLOCKED_HOLD")
                return _out(-abs(self.escape_step_vx), 0.0, 0.0, False, "TURN_BOTH_SIDES_BLOCKED_BACKUP")
            elif is_pivoting and now_m < self._turn_flip_until_mono and self._turn_flip_dir != 0:
                # Hold flipped turn smoothly for 0.75s during pivot if the flipped side is still clear
                latched_clear = (not left_blocked) if self._turn_flip_dir > 0 else (not right_blocked)
                if latched_clear and (front_blocked or left_blocked or right_blocked):
                    flip_vyaw = float(self._turn_flip_dir) * max(0.45, min(0.75, abs(vyaw)))
                    return _out(0.0, 0.0, flip_vyaw, False, "TURN_FLIP_HOLD_CLEAR")
            elif not is_pivoting:
                self._turn_flip_until_mono = 0.0

        # 5b. Front LiDAR hard stop & proportional slow-down (protects Go2's +0.36 m LiDAR dome in base_link)
        if scan_front_min_m is not None and vx > 0.0:
            if front_blocked:
                if left_blocked and right_blocked:
                    if rear_blocked:
                        return _out(0.0, 0.0, 0.0, False, "ALL_SIDES_BLOCKED_HOLD")
                    return _out(-abs(self.escape_step_vx), 0.0, 0.0, False, "FRONT_AND_SIDES_BLOCKED_BACKUP")
                return _out(0.0, vy, vyaw, False, f"FRONT_LIDAR_CLAMP ({scan_front_min_m:.2f}m)")
            if scan_front_min_m < self.front_slow_dist_m:
                frac = (scan_front_min_m - self.front_stop_dist_m) / max(
                    1e-3, self.front_slow_dist_m - self.front_stop_dist_m
                )
                vx_cap = max(0.06, 0.36 * frac)
                if vx > vx_cap:
                    return _out(vx_cap, vy, vyaw, True, f"FRONT_LIDAR_SLOW ({scan_front_min_m:.2f}m)")

        return _out(vx, vy, vyaw, True, "OK")


def _load_yaml_section(yaml_path: str) -> Dict[str, Any]:
    if not yaml_path:
        return {}
    p = Path(yaml_path)
    if not p.exists():
        return {}
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(p.read_text()) or {}
        return dict(data.get("safety_monitor") or {})
    except Exception:
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description="VERI-SOMA Standalone 10 Hz Safety Monitor (sole /cmd_vel publisher)")
    parser.add_argument("--params-file", default=str(REPO_ROOT / "ros2_rviz" / "go2_explorer_params.yaml"))
    parser.add_argument("--cmd-vel-nav-topic", default="/cmd_vel_nav")
    parser.add_argument("--cmd-vel-out-topic", default="/cmd_vel")
    parser.add_argument("--deadman-sec", type=float, default=None)
    args = parser.parse_args()

    cfg = _load_yaml_section(args.params_file)
    tick_hz = float(cfg.get("tick_hz", 10.0))
    deadman_sec = float(args.deadman_sec if args.deadman_sec is not None else cfg.get("cmd_vel_nav_deadman_sec", 0.50))

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, LaserScan
    from std_msgs.msg import String

    class Go2SafetyMonitorNode(Node):
        def __init__(self) -> None:
            super().__init__("go2_safety_monitor")
            self.core = SafetyMonitorCore(
                cmd_vel_nav_deadman_sec=deadman_sec,
                scan_stale_sec=float(cfg.get("scan_stale_sec", 1.00)),
                odom_stale_sec=float(cfg.get("odom_stale_sec", 1.00)),
                imu_tilt_limit_deg=float(cfg.get("imu_tilt_limit_deg", 15.0)),
                front_stop_dist_m=float(cfg.get("front_stop_dist_m", 0.46)),
                front_slow_dist_m=float(cfg.get("front_slow_dist_m", 0.76)),
                overhead_backup_vx=float(cfg.get("overhead_backup_vx", -0.18)),
                overhead_backup_sec=float(cfg.get("overhead_backup_sec", 0.65)),
                escape_step_vx=float(cfg.get("escape_step_vx", 0.16)),
                escape_step_sec=float(cfg.get("escape_step_sec", 0.55)),
            )
            self._cmd_vel_nav: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self._cmd_vel_nav_mono: Optional[float] = None
            self._scan_front_min_m: Optional[float] = None
            self._scan_left_min_m: Optional[float] = None
            self._scan_right_min_m: Optional[float] = None
            self._scan_mono: Optional[float] = None
            self._odom_mono: Optional[float] = None
            self._imu_tilt_deg: float = 0.0
            # Edge-triggered safety alerts decay automatically after TTL (bridge publishes pulses, not false heartbeats)
            self._overhead_until_mono: float = 0.0
            self._rear_blocked_until_mono: float = 0.0
            self._forward_stall_until_mono: float = 0.0
            self._forward_stall_reason: str = ""
            self._pocket_req: Optional[Tuple[int, int]] = None
            self._last_reason: str = ""

            sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
            )
            self.create_subscription(Twist, args.cmd_vel_nav_topic, self._on_cmd_vel_nav, 10)
            self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos)
            self.create_subscription(Odometry, "/go2/odom", self._on_odom, sensor_qos)
            self.create_subscription(Imu, "/go2/imu", self._on_imu, sensor_qos)
            self.create_subscription(String, "/go2/safety/overhead_obstacle", self._on_overhead, 10)
            self.create_subscription(String, "/go2/safety/rear_blocked", self._on_rear, 10)
            self.create_subscription(String, "/go2/safety/forward_stall", self._on_fwd_stall, 10)
            self.create_subscription(String, "/go2/safety/pocket_escape", self._on_pocket_escape, 10)

            self.pub_cmd_vel = self.create_publisher(Twist, args.cmd_vel_out_topic, 10)
            self.pub_status = self.create_publisher(String, "/go2/safety/status", 10)
            self.create_timer(1.0 / max(2.0, tick_hz), self._tick)
            self.get_logger().info(
                f"go2_safety_monitor active: {args.cmd_vel_nav_topic} -> {args.cmd_vel_out_topic} "
                f"(deadman={deadman_sec:.2f}s, tilt={self.core.imu_tilt_limit_deg:.1f}deg, "
                f"front_stop={self.core.front_stop_dist_m:.2f}m)"
            )

        def _on_cmd_vel_nav(self, msg: Twist) -> None:
            self._cmd_vel_nav = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
            self._cmd_vel_nav_mono = time.monotonic()

        def _on_scan(self, msg: LaserScan) -> None:
            self._scan_front_min_m = _front_min_from_ranges(msg.ranges, msg.angle_min, msg.angle_increment)
            self._scan_left_min_m = _sector_min_from_ranges(msg.ranges, msg.angle_min, msg.angle_increment, 25.0, 80.0)
            self._scan_right_min_m = _sector_min_from_ranges(msg.ranges, msg.angle_min, msg.angle_increment, -80.0, -25.0)
            self._scan_mono = time.monotonic()

        def _on_odom(self, _msg: Odometry) -> None:
            self._odom_mono = time.monotonic()

        def _on_imu(self, msg: Imu) -> None:
            q = msg.orientation
            self._imu_tilt_deg = _tilt_deg_from_quat(q.x, q.y, q.z, q.w)

        def _on_overhead(self, msg: String) -> None:
            try:
                d = json.loads(msg.data or "{}")
                if bool(d.get("blocked", False)):
                    self._overhead_until_mono = time.monotonic() + 1.0
                else:
                    self._overhead_until_mono = 0.0
            except Exception:
                self._overhead_until_mono = 0.0

        def _on_rear(self, msg: String) -> None:
            try:
                d = json.loads(msg.data or "{}")
                if bool(d.get("blocked", False)):
                    self._rear_blocked_until_mono = time.monotonic() + 1.0
                else:
                    self._rear_blocked_until_mono = 0.0
            except Exception:
                self._rear_blocked_until_mono = 0.0

        def _on_fwd_stall(self, msg: String) -> None:
            raw = (msg.data or "").strip()
            if not raw or raw.lower() in ("false", "0", "none", "clear"):
                self._forward_stall_until_mono = 0.0
                self._forward_stall_reason = ""
                return
            try:
                d = json.loads(raw)
                if bool(d.get("stalled", d.get("active", True))):
                    self._forward_stall_until_mono = time.monotonic() + 1.0
                    self._forward_stall_reason = str(d.get("reason", "glass_bump_stall"))
                else:
                    self._forward_stall_until_mono = 0.0
                    self._forward_stall_reason = ""
            except Exception:
                self._forward_stall_until_mono = time.monotonic() + 1.0
                self._forward_stall_reason = raw

        def _on_pocket_escape(self, msg: String) -> None:
            try:
                d = json.loads(msg.data or "{}")
                seq = int(d.get("seq", 0))
                pref = 1 if int(d.get("prefer_dir", 1)) >= 0 else -1
                if seq > 0:
                    self._pocket_req = (seq, pref)
            except Exception:
                pass

        def publish_zero(self, count: int = 5) -> None:
            z = Twist()
            for _ in range(max(1, count)):
                self.pub_cmd_vel.publish(z)
                time.sleep(0.02)

        def _tick(self) -> None:
            now_m = time.monotonic()
            res = self.core.step(
                now_mono=now_m,
                cmd_vel_nav=self._cmd_vel_nav,
                cmd_vel_nav_stamp_mono=self._cmd_vel_nav_mono,
                scan_front_min_m=self._scan_front_min_m,
                scan_left_min_m=self._scan_left_min_m,
                scan_right_min_m=self._scan_right_min_m,
                scan_stamp_mono=self._scan_mono,
                odom_stamp_mono=self._odom_mono,
                imu_tilt_deg=self._imu_tilt_deg,
                overhead_obstacle=(now_m < self._overhead_until_mono),
                rear_blocked=(now_m < self._rear_blocked_until_mono),
                forward_stall=(now_m < self._forward_stall_until_mono),
                forward_stall_reason=self._forward_stall_reason,
                pocket_escape_req=self._pocket_req,
            )
            vx, vy, vyaw = res["cmd_vel"]
            t = Twist()
            t.linear.x = vx
            t.linear.y = vy
            t.angular.z = vyaw
            self.pub_cmd_vel.publish(t)

            st = String()
            st.data = json.dumps(res, separators=(",", ":"))
            self.pub_status.publish(st)

            if res["reason"] != self._last_reason:
                self._last_reason = res["reason"]
                if not res["safe"]:
                    self.get_logger().warn(f"[SAFETY] {res['reason']} -> cmd=({vx:+.2f},{vy:+.2f},{vyaw:+.2f})")

    rclpy.init()
    node = Go2SafetyMonitorNode()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        node.publish_zero(5)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_zero(5)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
