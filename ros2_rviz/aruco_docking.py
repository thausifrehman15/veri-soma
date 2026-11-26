"""Closed-loop ArUco visual-servo camera-centering controller for Unitree Go2 station docking.

Runs right after Nav2 finishes navigating to a station's map pose so the target ArUco
marker (ID 0..4) ends up cleanly inside the middle band of the front camera frame (43%..57%)
and within a comfortable viewing distance (0.45 m..1.25 m), guarded by live front LiDAR.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class DockingCommand:
    vx: float
    vy: float
    vyaw: float
    status: str  # "ACQUIRING", "CENTERING", "LOCKED", "TIMEOUT"
    cx_norm: Optional[float] = None
    tz_m: Optional[float] = None
    lateral_m: Optional[float] = None


def compute_marker_lateral_offset(
    tx_cam: float,
    tz_cam: float,
    robot_yaw_map: float,
    station_goal_yaw: float,
    cam_x_offset: float = 0.30,
) -> float:
    """Compute robot lateral offset (meters) relative to the marker's front centerline.

    Returns negative when the robot is to the LEFT of the marker (must strafe RIGHT: vy < 0),
    positive when to the RIGHT of the marker (must strafe LEFT: vy > 0), and 0.0 when standing
    squarely on the marker's front normal.
    """
    bx = float(tz_cam) + float(cam_x_offset)
    by = -float(tx_cam)
    c, s = math.cos(float(robot_yaw_map)), math.sin(float(robot_yaw_map))
    vx_m = -(c * bx - s * by)
    vy_m = -(s * bx + c * by)
    return vx_m * math.sin(float(station_goal_yaw)) - vy_m * math.cos(float(station_goal_yaw))


class ArUcoCenteringController:
    """3-axis holonomic visual-servo controller that stands squarely in front of an ArUco marker."""

    def __init__(
        self,
        target_id: int,
        center_tol: float = 0.07,
        lateral_tol_m: float = 0.10,
        min_dist_m: float = 0.45,
        max_dist_m: float = 1.25,
        min_front_clearance_m: float = 0.55,
        min_side_clearance_m: float = 0.36,
        kp_yaw: float = 1.8,
        kp_lateral: float = 0.75,
        min_turn_speed: float = 0.28,
        min_inplace_turn_speed: float = 0.45,
        max_turn_speed: float = 0.65,
        min_strafe_speed: float = 0.18,
        min_inplace_strafe_speed: float = 0.22,
        max_strafe_speed: float = 0.28,
        sweep_speed: float = 0.55,
        linear_trim_speed: float = 0.22,
        enable_distance_trim: bool = True,
        enable_lateral_align: bool = True,
        lock_frames_required: int = 4,
        timeout_sec: float = 9.0,
    ) -> None:
        self.target_id = int(target_id)
        self.center_tol = float(center_tol)
        self.lateral_tol_m = float(lateral_tol_m)
        self.min_dist_m = float(min_dist_m)
        self.max_dist_m = float(max_dist_m)
        self.min_front_clearance_m = float(min_front_clearance_m)
        self.min_side_clearance_m = float(min_side_clearance_m)
        self.kp_yaw = float(kp_yaw)
        self.kp_lateral = float(kp_lateral)
        self.min_turn_speed = float(min_turn_speed)
        self.min_inplace_turn_speed = float(min_inplace_turn_speed)
        self.max_turn_speed = float(max_turn_speed)
        self.min_strafe_speed = float(min_strafe_speed)
        self.min_inplace_strafe_speed = float(min_inplace_strafe_speed)
        self.max_strafe_speed = float(max_strafe_speed)
        self.sweep_speed = float(sweep_speed)
        self.linear_trim_speed = float(linear_trim_speed)
        self.enable_distance_trim = bool(enable_distance_trim)
        self.enable_lateral_align = bool(enable_lateral_align)
        self.lock_frames_required = int(lock_frames_required)
        self.timeout_sec = float(timeout_sec)

        self._start_time: Optional[float] = None
        self._lock_streak = 0
        self._last_seen_err_x: float = 0.0
        self._ever_seen = False

    def reset(self) -> None:
        self._start_time = None
        self._lock_streak = 0
        self._last_seen_err_x = 0.0
        self._ever_seen = False

    def step(
        self,
        detection: Optional[Dict[str, Any]],
        front_obstacle_m: float,
        now: float,
        left_obstacle_m: float = 9.9,
        right_obstacle_m: float = 9.9,
    ) -> DockingCommand:
        """Compute next (vx, vy, vyaw) command given target marker detection and LiDAR clearances."""
        if self._start_time is None:
            self._start_time = float(now)
        elapsed = float(now) - self._start_time

        if elapsed >= self.timeout_sec:
            return DockingCommand(0.0, 0.0, 0.0, "TIMEOUT")

        if detection is not None:
            self._ever_seen = True
            cx_norm = float(detection["cx_norm"])
            tz_m = float(detection.get("tz", 0.80))
            lat_raw = detection.get("lateral_m", None)
            lateral_m = None if lat_raw is None else float(lat_raw)
            err_x = cx_norm - 0.50  # + = marker to right of image center -> turn CW (vyaw < 0)
            self._last_seen_err_x = err_x

            yaw_ok = abs(err_x) <= self.center_tol
            dist_ok = (not self.enable_distance_trim) or (self.min_dist_m <= tz_m <= self.max_dist_m)
            lat_ok = (not self.enable_lateral_align) or (lateral_m is None) or (abs(lateral_m) <= self.lateral_tol_m)

            # 1. Yaw keeps the marker in the middle of the camera frame
            vyaw = 0.0
            if not yaw_ok:
                raw_vyaw = -self.kp_yaw * err_x
                mag = max(self.min_turn_speed, min(self.max_turn_speed, abs(raw_vyaw)))
                vyaw = math.copysign(mag, raw_vyaw)

            # 2. Lateral strafe (vy) moves robot physically onto the marker's front normal
            #    lateral_m < 0 (robot is LEFT of marker) -> strafe RIGHT (vy < 0)
            #    lateral_m > 0 (robot is RIGHT of marker) -> strafe LEFT (vy > 0)
            vy = 0.0
            if self.enable_lateral_align and lateral_m is not None and abs(lateral_m) > self.lateral_tol_m and abs(err_x) <= 0.30:
                if lateral_m < 0.0:
                    if float(right_obstacle_m) > self.min_side_clearance_m:
                        mag_y = max(self.min_strafe_speed, min(self.max_strafe_speed, abs(self.kp_lateral * lateral_m)))
                        vy = -mag_y
                    else:
                        lat_ok = True
                else:
                    if float(left_obstacle_m) > self.min_side_clearance_m:
                        mag_y = max(self.min_strafe_speed, min(self.max_strafe_speed, abs(self.kp_lateral * lateral_m)))
                        vy = mag_y
                    else:
                        lat_ok = True

            # 3. Gentle LiDAR-guarded forward/back trim once marker is reasonably in front
            vx = 0.0
            if self.enable_distance_trim and abs(err_x) <= 0.22:
                if tz_m > self.max_dist_m:
                    if float(front_obstacle_m) > self.min_front_clearance_m:
                        vx = self.linear_trim_speed
                    else:
                        dist_ok = True
                elif tz_m < self.min_dist_m:
                    vx = -self.linear_trim_speed

            if yaw_ok and dist_ok and lat_ok:
                self._lock_streak += 1
                if self._lock_streak >= self.lock_frames_required:
                    return DockingCommand(0.0, 0.0, 0.0, "LOCKED", cx_norm=cx_norm, tz_m=tz_m, lateral_m=lateral_m)
                return DockingCommand(0.0, 0.0, 0.0, "CENTERING", cx_norm=cx_norm, tz_m=tz_m, lateral_m=lateral_m)

            # Break Go2's standing-to-trot stiction deadband when turning or strafing purely in place
            if vx == 0.0 and vy == 0.0 and vyaw != 0.0 and abs(vyaw) < self.min_inplace_turn_speed:
                vyaw = math.copysign(self.min_inplace_turn_speed, vyaw)
            elif vx == 0.0 and vyaw == 0.0 and vy != 0.0 and abs(vy) < self.min_inplace_strafe_speed:
                vy = math.copysign(self.min_inplace_strafe_speed, vy)

            self._lock_streak = 0
            return DockingCommand(vx, vy, vyaw, "CENTERING", cx_norm=cx_norm, tz_m=tz_m, lateral_m=lateral_m)

        # Target marker not currently visible -> quick left/right acquisition sweep
        self._lock_streak = 0
        if self._ever_seen:
            sweep_dir = -1.0 if self._last_seen_err_x > 0.0 else 1.0
        else:
            if elapsed < 1.7:
                sweep_dir = 1.0
            elif elapsed < 5.1:
                sweep_dir = -1.0
            else:
                sweep_dir = 1.0
        return DockingCommand(0.0, 0.0, sweep_dir * self.sweep_speed, "ACQUIRING")
