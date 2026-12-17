"""3-channel somatic-geometric-semantic uncertainty monitors, disagreement engine, and map projection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ros2_rviz.go2_rviz_bridge import CAM_OFFSET_IN_BASE
from scripts.go2_telemetry_logger import summarize_laserscan

VALID_HAZARD_TYPES = {
    "glass_barrier",
    "glass_door",
    "glass_wall",
    "slippery_floor",
    "wet_floor",
    "cable_clutter",
    "uneven_ramp",
    "drop_off",
    "stairs",
    "blocked_exit",
    "blocked_path",
}
GO2_CAMERA_HFOV_RAD = math.radians(95.0)

ALLOWED_OFFICE_LABELS = {
    "chair",
    "table",
    "desk",
    "sofa",
    "couch",
    "tv",
    "monitor",
    "whiteboard",
    "door",
    "glass_door",
    "person",
    "cabinet",
    "plant",
    "trash_bin",
}

SOMA_SYSTEM_PROMPT = """You are SOMA-Fuse onboard a Unitree Go2 mapping an office.
Output ONLY one single-line JSON object (NO markdown fences).
CRITICAL ANTI-HALLUCINATION RULES:
1. Do NOT guess or invent objects! Only include items UNMISTAKABLY visible within 3.5m (confidence >= 0.82).
2. If you mostly see walls, floor, glass, or an empty corridor, you MUST return "objects":[] !
3. Allowed labels ONLY: chair, table, desk, sofa, tv, monitor, whiteboard, door, glass_door, person, cabinet, plant, trash_bin.
4. `state`: for door/glass_door use "open" or "closed"; for person use "standing","sitting","walking"; for all furniture use "none".
Example 1 (empty corridor/wall):
{"scene_summary":"Straight office corridor with clear floor","room_type":"corridor","confidence":0.92,"objects":[],"hazards":[],"action":"none","target_label":null,"answer":"Clear straight pathway."}
Example 2 (clear furniture):
{"scene_summary":"Office workstation with desk and chair","room_type":"office","confidence":0.90,"objects":[{"label":"desk","state":"none","x_norm":0.58,"approx_dist_m":1.9,"confidence":0.91},{"label":"chair","state":"none","x_norm":0.42,"approx_dist_m":1.6,"confidence":0.89}],"hazards":[],"action":"none","target_label":null,"answer":"Desk and chair ahead."}"""


@dataclass
class IMUStatus:
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    tilt_deg: float = 0.0
    gyro_norm_rps: float = 0.0
    gyro_z_rps: float = 0.0
    accel_jerk_mps2: float = 0.0
    slip_lin_mps: float = 0.0
    slip_yaw_rps: float = 0.0
    posture_state: str = "level"  # "level" | "sloped" | "unsafe_tilt"
    blur_gate_blocked: bool = False
    slip_detected: bool = False
    u_imu: float = 0.0


@dataclass
class GeoStatus:
    frame: str = "odom"
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    amcl_pos_std_m: float = 0.25
    amcl_yaw_std_rad: float = 0.15
    sym_margin: float = 1.0
    min_range_m: Optional[float] = None
    sectors_m: Dict[str, Optional[float]] = field(default_factory=dict)
    u_geo: float = 0.2


@dataclass
class DisagreementResult:
    disagreement: float
    conflict_type: str  # "none" | "vision_vs_lidar_hazard" | "blur_hallucination" | "somatic_unseen_slip" | "loc_ambiguity"
    modality_weights: Tuple[float, float, float]  # (w_imu, w_lidar, w_vlm)
    u_sem: float
    reasons: List[str] = field(default_factory=list)


class IMUStabilityMonitor:
    """Maintains a 1s (20-step) rolling IMU + leg-slip window and computes proprioceptive uncertainty u_imu."""

    def __init__(
        self,
        window_size: int = 20,
        max_yaw_blur_rps: float = 0.35,
        max_pitch_roll_blur_rps: float = 0.45,
        sloped_deg: float = 8.0,
        unsafe_tilt_deg: float = 22.0,
        slip_lin_thresh_mps: float = 0.22,
        slip_yaw_thresh_rps: float = 0.35,
    ) -> None:
        self.window_size = int(window_size)
        self.max_yaw_blur_rps = float(max_yaw_blur_rps)
        self.max_pitch_roll_blur_rps = float(max_pitch_roll_blur_rps)
        self.sloped_deg = float(sloped_deg)
        self.unsafe_tilt_deg = float(unsafe_tilt_deg)
        self.slip_lin_thresh_mps = float(slip_lin_thresh_mps)
        self.slip_yaw_thresh_rps = float(slip_yaw_thresh_rps)
        self.history: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self._prev_acc: Optional[Tuple[float, float, float]] = None
        self._slip_streak: int = 0
        self.latest: IMUStatus = IMUStatus()

    def update(
        self,
        rpy_rad: Tuple[float, float, float],
        gyro_rps: Tuple[float, float, float],
        accel_mps2: Tuple[float, float, float],
        cmd_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        actual_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> IMUStatus:
        roll, pitch, yaw = float(rpy_rad[0]), float(rpy_rad[1]), float(rpy_rad[2])
        gx, gy, gz = float(gyro_rps[0]), float(gyro_rps[1]), float(gyro_rps[2])
        ax, ay, az = float(accel_mps2[0]), float(accel_mps2[1]), float(accel_mps2[2])

        jerk = 0.0
        if self._prev_acc is not None:
            jerk = math.sqrt((ax - self._prev_acc[0]) ** 2 + (ay - self._prev_acc[1]) ** 2 + (az - self._prev_acc[2]) ** 2)
        self._prev_acc = (ax, ay, az)

        cmd_speed = math.hypot(float(cmd_vel[0]), float(cmd_vel[1]))
        act_speed = math.hypot(float(actual_vel[0]), float(actual_vel[1]))
        gyro_pr = math.hypot(gx, gy)
        gyro_norm = math.sqrt(gx * gx + gy * gy + gz * gz)
        tilt_deg = math.degrees(max(abs(roll), abs(pitch)))

        # Require physical jolt/tilt + active gait so normal Teleop acceleration/turn ramps never false-trigger slip!
        physical_disturbance = (jerk > 3.2) or (tilt_deg >= 6.5) or (gyro_pr > 0.30)
        slip_lin = abs(cmd_speed - act_speed) if (cmd_speed > 0.18 and act_speed > 0.04 and physical_disturbance) else 0.0
        # Uncommanded yaw skid: only when actively walking straight (cmd_speed > 0.18, |cmd_yaw| < 0.08) so releasing turn joystick never false-triggers!
        slip_yaw = abs(gz) if (cmd_speed > 0.18 and abs(float(cmd_vel[2])) < 0.08 and abs(gz) > 0.70 and physical_disturbance) else 0.0

        step_vec = np.array([roll, pitch, gx, gy, gz, ax, ay, az, slip_lin, slip_yaw], dtype=np.float32)
        self.history.append(step_vec)

        if tilt_deg >= self.unsafe_tilt_deg:
            posture = "unsafe_tilt"
        elif tilt_deg >= self.sloped_deg:
            posture = "sloped"
        else:
            posture = "level"

        blur_blocked = (abs(gz) > self.max_yaw_blur_rps) or (gyro_pr > self.max_pitch_roll_blur_rps) or (jerk > 6.5)
        raw_slip = (slip_lin >= self.slip_lin_thresh_mps) or (slip_yaw >= self.slip_yaw_thresh_rps)
        self._slip_streak = (self._slip_streak + 1) if raw_slip else 0
        slip_detected = self._slip_streak >= 3

        # Smooth 0..1 proprioceptive uncertainty score
        u_tilt = min(1.0, tilt_deg / self.unsafe_tilt_deg)
        u_gyro = min(1.0, gyro_norm / 0.90)
        u_slip = min(1.0, max(slip_lin / 0.40, slip_yaw / 0.60))
        u_imu = round(min(1.0, 0.40 * u_tilt + 0.35 * u_gyro + 0.25 * u_slip), 4)

        self.latest = IMUStatus(
            roll_rad=round(roll, 4),
            pitch_rad=round(pitch, 4),
            yaw_rad=round(yaw, 4),
            tilt_deg=round(tilt_deg, 2),
            gyro_norm_rps=round(gyro_norm, 4),
            gyro_z_rps=round(gz, 4),
            accel_jerk_mps2=round(jerk, 3),
            slip_lin_mps=round(slip_lin, 4),
            slip_yaw_rps=round(slip_yaw, 4),
            posture_state=posture,
            blur_gate_blocked=blur_blocked,
            slip_detected=slip_detected,
            u_imu=u_imu,
        )
        return self.latest


class GeometricUncertaintyMonitor:
    """Computes geometric/SLAM uncertainty u_geo from AMCL covariance, symmetry margin, and 2D LiDAR scan."""

    def update(
        self,
        frame: str,
        pose_xy_yaw: Tuple[float, float, float],
        scan_ranges: Sequence[float],
        angle_min: float = -math.pi,
        angle_inc: float = (2.0 * math.pi) / 360.0,
        range_min: float = 0.25,
        range_max: float = 12.0,
        amcl_cov: Optional[Dict[str, float]] = None,
        sym_margin: float = 0.25,
    ) -> GeoStatus:
        summary = summarize_laserscan(scan_ranges, angle_min, angle_inc, range_min, range_max, include_ranges=False)
        if amcl_cov:
            pos_std = math.sqrt(max(0.0, float(amcl_cov.get("xx", 0.04)) + float(amcl_cov.get("yy", 0.04))))
            yaw_std = math.sqrt(max(0.0, float(amcl_cov.get("yaw", 0.02))))
        else:
            pos_std = 0.15 if frame == "map" else 0.45
            yaw_std = 0.10 if frame == "map" else 0.30

        u_frame = 0.0 if frame == "map" else 0.35
        u_cov = min(1.0, 0.6 * (pos_std / 0.60) + 0.4 * (yaw_std / 0.40))
        u_sym = max(0.0, min(1.0, (0.12 - float(sym_margin)) / 0.12))
        u_sparse = 0.25 if summary["num_valid"] < 25 else 0.0
        u_geo = round(min(1.0, max(u_frame, 0.55 * u_cov + 0.30 * u_sym + u_sparse)), 4)

        return GeoStatus(
            frame=frame,
            x=round(float(pose_xy_yaw[0]), 4),
            y=round(float(pose_xy_yaw[1]), 4),
            yaw=round(float(pose_xy_yaw[2]), 4),
            amcl_pos_std_m=round(pos_std, 4),
            amcl_yaw_std_rad=round(yaw_std, 4),
            sym_margin=round(float(sym_margin), 4),
            min_range_m=summary["min_range_m"],
            sectors_m=summary["sectors_m"],
            u_geo=u_geo,
        )


class IMUKeyframeGate:
    """Triggers passive VLM mapping calls after meaningful motion (or periodic refresh) when IMU is stable."""

    def __init__(
        self,
        min_dist_m: float = 0.80,
        min_yaw_rad: float = 0.44,
        min_interval_sec: float = 2.0,
        periodic_refresh_sec: float = 10.0,
    ) -> None:
        self.min_dist_m = float(min_dist_m)
        self.min_yaw_rad = float(min_yaw_rad)
        self.min_interval_sec = float(min_interval_sec)
        self.periodic_refresh_sec = float(periodic_refresh_sec)
        self._last_pose: Optional[Tuple[float, float, float]] = None
        self._last_time: float = 0.0

    def should_trigger(
        self,
        pose_xy_yaw: Tuple[float, float, float],
        imu: IMUStatus,
        now_mono: float,
        commit: bool = True,
    ) -> bool:
        if imu.blur_gate_blocked or imu.posture_state == "unsafe_tilt":
            return False
        if self._last_time > 0.0 and (now_mono - self._last_time) < self.min_interval_sec:
            return False
        x, y, yaw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
        if self._last_pose is None:
            if commit:
                self._last_pose = (x, y, yaw)
                self._last_time = now_mono
            return True
        dist = math.hypot(x - self._last_pose[0], y - self._last_pose[1])
        dyaw = abs(math.atan2(math.sin(yaw - self._last_pose[2]), math.cos(yaw - self._last_pose[2])))
        periodic_due = self.periodic_refresh_sec > 0.0 and (now_mono - self._last_time) >= self.periodic_refresh_sec
        if dist >= self.min_dist_m or dyaw >= self.min_yaw_rad or periodic_due:
            if commit:
                self._last_pose = (x, y, yaw)
                self._last_time = now_mono
            return True
        return False

    def commit(self, pose_xy_yaw: Tuple[float, float, float], now_mono: float) -> None:
        self._last_pose = (float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2]))
        self._last_time = float(now_mono)


def lookup_lidar_range_at_bearing(
    bearing_rad: float,
    scan_ranges: Sequence[float],
    angle_min: float = -math.pi,
    angle_inc: float = (2.0 * math.pi) / 360.0,
    window_rad: float = math.radians(6.0),
    range_min: float = 0.25,
    range_max: float = 12.0,
) -> Optional[float]:
    """Return closest valid 2D LiDAR hit within +/-window_rad of bearing_rad in base_link (+left, 0=front)."""
    if not scan_ranges:
        return None
    rng = np.asarray(scan_ranges, dtype=np.float32)
    n = rng.size
    angles = float(angle_min) + np.arange(n, dtype=np.float32) * float(angle_inc)
    diff = np.abs(np.arctan2(np.sin(angles - float(bearing_rad)), np.cos(angles - float(bearing_rad))))
    mask = (diff <= float(window_rad)) & np.isfinite(rng) & (rng >= float(range_min)) & (rng <= float(range_max))
    if not np.any(mask):
        return None
    return round(float(np.min(rng[mask])), 3)


def project_vlm_object_to_map(
    x_norm: float,
    approx_dist_m: Optional[float],
    robot_xy_yaw: Tuple[float, float, float],
    scan_ranges: Sequence[float] = (),
    angle_min: float = -math.pi,
    angle_inc: float = (2.0 * math.pi) / 360.0,
    hfov_rad: float = GO2_CAMERA_HFOV_RAD,
    prefer_lidar: bool = True,
) -> Tuple[float, float, float, str]:
    """Project VLM horizontal image fraction x_norm (0=left, 0.5=center, 1=right) into map (mx, my, dist_m, dist_source)."""
    xc = max(0.0, min(1.0, float(x_norm)))
    # In base_link (+X fwd, +Y left): left half of image (x_norm < 0.5) has positive bearing
    bearing_cam = (0.5 - xc) * float(hfov_rad)
    lidar_r = lookup_lidar_range_at_bearing(bearing_cam, scan_ranges, angle_min=angle_min, angle_inc=angle_inc)

    vlm_r = float(approx_dist_m) if (approx_dist_m is not None and math.isfinite(float(approx_dist_m))) else 1.8
    vlm_r = max(0.35, min(6.0, vlm_r))

    if prefer_lidar and lidar_r is not None:
        dist_m = lidar_r
        src = "lidar_fused"
    else:
        dist_m = vlm_r
        src = "vlm_estimated"

    bx = float(CAM_OFFSET_IN_BASE[0]) + dist_m * math.cos(bearing_cam)
    by = float(CAM_OFFSET_IN_BASE[1]) + dist_m * math.sin(bearing_cam)
    rx, ry, ryaw = float(robot_xy_yaw[0]), float(robot_xy_yaw[1]), float(robot_xy_yaw[2])
    c, s = math.cos(ryaw), math.sin(ryaw)
    mx = rx + c * bx - s * by
    my = ry + s * bx + c * by
    return round(mx, 3), round(my, 3), round(dist_m, 3), src


def _lookup_lidar_opening_depth(
    bearing_rad: float,
    scan_ranges: Sequence[float],
    angle_min: float = -math.pi,
    angle_inc: float = (2.0 * math.pi) / 360.0,
    window_rad: float = math.radians(5.0),
    range_min: float = 0.25,
    range_max: float = 12.0,
) -> Optional[float]:
    """Return 75th-percentile LiDAR depth in +/-window_rad (treats inf/beyond-max as 6.0m clear opening)."""
    if not scan_ranges:
        return None
    rng = np.asarray(scan_ranges, dtype=np.float32)
    n = rng.size
    angles = float(angle_min) + np.arange(n, dtype=np.float32) * float(angle_inc)
    diff = np.abs(np.arctan2(np.sin(angles - float(bearing_rad)), np.cos(angles - float(bearing_rad))))
    in_cone = diff <= float(window_rad)
    if not np.any(in_cone):
        return None
    vals = rng[in_cone]
    valid = np.isfinite(vals) & (vals >= float(range_min)) & (vals <= float(range_max))
    open_inf = (~np.isfinite(vals)) | (vals > float(range_max))
    eff = np.where(valid, vals, np.where(open_inf, 6.0, np.nan))
    eff = eff[np.isfinite(eff)]
    if eff.size == 0:
        return None
    return round(float(np.percentile(eff, 75.0)), 3)


def detect_glass_suspect_door(
    vlm_state: str,
    x_norm: float,
    approx_dist_m: Optional[float],
    scan_ranges: Sequence[float] = (),
    angle_min: float = -math.pi,
    angle_inc: float = (2.0 * math.pi) / 360.0,
    hfov_rad: float = GO2_CAMERA_HFOV_RAD,
) -> bool:
    """Detect LiDAR-sees-through + VLM-closed contradiction (characteristic of a closed glass door)."""
    st = (vlm_state or "").strip().lower()
    if st not in ("closed", "shut") or not scan_ranges:
        return False
    xc = max(0.0, min(1.0, float(x_norm)))
    bearing_cam = (0.5 - xc) * float(hfov_rad)
    est_d = float(approx_dist_m) if (approx_dist_m is not None and math.isfinite(float(approx_dist_m))) else 2.0
    opening_d = _lookup_lidar_opening_depth(bearing_cam, scan_ranges, angle_min=angle_min, angle_inc=angle_inc)
    if opening_d is None or opening_d < 3.2:
        return False
    jamb_degs = (14.0, 24.0, 34.0, 44.0) if opening_d >= 4.0 else (14.0, 24.0, 34.0)
    left_flanks = [
        f for deg in jamb_degs
        for f in (lookup_lidar_range_at_bearing(bearing_cam + math.radians(deg), scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(6.0)),)
        if f is not None
    ]
    right_flanks = [
        f for deg in jamb_degs
        for f in (lookup_lidar_range_at_bearing(bearing_cam - math.radians(deg), scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(6.0)),)
        if f is not None
    ]
    has_left_jamb = any(f <= max(est_d + 0.95, 3.2) and (opening_d - f) >= 0.75 for f in left_flanks)
    has_right_jamb = any(f <= max(est_d + 0.95, 3.2) and (opening_d - f) >= 0.75 for f in right_flanks)
    return bool(has_left_jamb and has_right_jamb and (opening_d > (est_d + 1.40) or (est_d <= 1.6 and opening_d >= 4.0)))


def resolve_door_open_state(
    label: str,
    vlm_state: str,
    x_norm: float,
    approx_dist_m: Optional[float],
    scan_ranges: Sequence[float] = (),
    angle_min: float = -math.pi,
    angle_inc: float = (2.0 * math.pi) / 360.0,
    hfov_rad: float = GO2_CAMERA_HFOV_RAD,
) -> str:
    """Resolve visual door state ('open'|'closed'); 2D LiDAR NEVER overrides VLM 'closed' into 'open'."""
    st = (vlm_state or "").strip().lower()
    if "glass" in (label or "").lower():
        return "open" if st in ("open", "opened", "ajar") else "closed"
    if st in ("open", "opened", "ajar"):
        return "open"
    if st in ("closed", "shut"):
        # Never promote VLM 'closed' -> 'open' from LiDAR (2D LiDAR penetrates glass doors and recessed alcoves;
        # re-classification to 'open' must come from fresh VLM observations in SemanticMapStore).
        return "closed"

    xc = max(0.0, min(1.0, float(x_norm)))
    bearing_cam = (0.5 - xc) * float(hfov_rad)
    est_d = float(approx_dist_m) if (approx_dist_m is not None and math.isfinite(float(approx_dist_m))) else 2.0
    # Fallback when VLM omits state: if LiDAR ray shoots >1.0m past expected doorframe (or inf), doorway is open
    lidar_r = lookup_lidar_range_at_bearing(bearing_cam, scan_ranges, angle_min=angle_min, angle_inc=angle_inc)
    if lidar_r is None or lidar_r > (est_d + 1.0):
        return "open"
    return "closed"


def verify_and_filter_vlm_objects(
    raw_objects: Sequence[Dict[str, Any]],
    scan_ranges: Sequence[float],
    angle_min: float = -math.pi,
    angle_inc: float = (2.0 * math.pi) / 360.0,
    hfov_rad: float = GO2_CAMERA_HFOV_RAD,
    min_conf: float = 0.80,
    max_dist_m: float = 3.8,
) -> List[Dict[str, Any]]:
    """Reject VLM hallucinations via label whitelist, spatial NMS, and 2D LiDAR physical cross-verification."""
    if not raw_objects:
        return []

    # 1. Whitelist + confidence floor + sort by confidence descending for spatial NMS
    cands: List[Dict[str, Any]] = []
    for obj in raw_objects:
        if not isinstance(obj, dict):
            continue
        lbl = str(obj.get("label", "") or "").strip().lower()
        if lbl not in ALLOWED_OFFICE_LABELS:
            continue
        try:
            conf = float(obj.get("confidence", 0.82) or 0.82)
            xn = max(0.0, min(1.0, float(obj.get("x_norm", 0.5) or 0.5)))
            est_d = float(obj.get("approx_dist_m", 2.0) or 2.0)
        except (TypeError, ValueError):
            continue
        limit_d = max(max_dist_m, 5.5) if lbl in ("door", "glass_door") else max_dist_m
        if conf < min_conf or est_d > (limit_d + 0.6) or est_d < 0.25:
            continue
        item = dict(obj)
        item["label"] = lbl
        item["confidence"] = conf
        item["x_norm"] = xn
        item["approx_dist_m"] = est_d
        cands.append(item)

    cands.sort(key=lambda d: float(d["confidence"]), reverse=True)

    # 2. Same-frame horizontal NMS: prevent 3 different labels stacked at the exact same x_norm
    deduped: List[Dict[str, Any]] = []
    for c in cands:
        if any(abs(float(c["x_norm"]) - float(kept["x_norm"])) < 0.13 for kept in deduped):
            continue
        deduped.append(c)

    if not scan_ranges:
        return deduped

    # 3. 2D LiDAR geometric verification
    verified: List[Dict[str, Any]] = []
    for c in deduped:
        lbl = c["label"]
        xn = float(c["x_norm"])
        est_d = float(c["approx_dist_m"])
        bearing = (0.5 - xn) * float(hfov_rad)
        lidar_r = lookup_lidar_range_at_bearing(bearing, scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(7.0))
        flank_l = lookup_lidar_range_at_bearing(bearing + math.radians(14.0), scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(6.0))
        flank_r = lookup_lidar_range_at_bearing(bearing - math.radians(14.0), scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(6.0))

        if lbl in ("door", "glass_door"):
            if lbl == "glass_door":
                verified.append(c)
                continue
            is_grounded_qwen3 = isinstance(c.get("bbox_1000"), (list, tuple)) and len(c.get("bbox_1000")) == 4
            max_door_d = max(max_dist_m, 5.5)
            orig_vlm_state = str(c.get("state", "")).strip().lower()
            if orig_vlm_state in ("closed", "shut") and is_grounded_qwen3:
                bx1, by1, bx2, by2 = [float(v) for v in c["bbox_1000"][:4]]
                bw, bh = bx2 - bx1, by2 - by1
                if bh < 260.0 or by1 > 460.0 or bw > 680.0:
                    continue
            d_state = resolve_door_open_state(lbl, orig_vlm_state, xn, est_d, scan_ranges, angle_min=angle_min, angle_inc=angle_inc)
            c["state"] = d_state
            glass_suspect = detect_glass_suspect_door(
                orig_vlm_state, xn, est_d, scan_ranges, angle_min=angle_min, angle_inc=angle_inc, hfov_rad=hfov_rad
            )
            if glass_suspect:
                c["glass_suspect"] = True
            flank_l2 = lookup_lidar_range_at_bearing(bearing + math.radians(24.0), scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(6.0))
            flank_r2 = lookup_lidar_range_at_bearing(bearing - math.radians(24.0), scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(6.0))
            flanks = [f for f in (flank_l, flank_r, flank_l2, flank_r2) if f is not None]
            if d_state == "closed":
                # A closed glass-suspect door lets 2D LiDAR shoot through the glass between real flanking jambs —
                # retain it as CLOSED + glass_suspect rather than dropping it or promoting it to OPEN!
                if not glass_suspect:
                    if lidar_r is None or lidar_r > max_door_d:
                        continue
                    if is_grounded_qwen3:
                        bx1, by1, bx2, by2 = [float(v) for v in c["bbox_1000"][:4]]
                        bw, bh = bx2 - bx1, by2 - by1
                        if bh < 260.0 or by1 > 460.0 or bw > 680.0:
                            continue
                    wall_tol = 1.15 if is_grounded_qwen3 else 0.55
                    has_wall_continuity = any(abs(f - lidar_r) <= wall_tol for f in flanks)
                    if not has_wall_continuity:
                        continue
            else:
                # Strict VLM + LiDAR mutual agreement: an open door MUST have navigable LiDAR depth ahead AND flanking doorframe walls!
                # Use 75th-percentile opening depth + wider +-44/54 deg flanks so close-up (0.5-1.3m) open doors aren't rejected!
                opening_d = _lookup_lidar_opening_depth(bearing, scan_ranges, angle_min=angle_min, angle_inc=angle_inc)
                if opening_d is None:
                    opening_d = 6.0 if lidar_r is None else lidar_r
                if opening_d < 1.5:
                    continue
                wide_flanks = [
                    f for deg in (34.0, 44.0, 54.0)
                    for sgn in (1.0, -1.0)
                    for f in (lookup_lidar_range_at_bearing(bearing + sgn * math.radians(deg), scan_ranges, angle_min=angle_min, angle_inc=angle_inc, window_rad=math.radians(6.0)),)
                    if f is not None
                ]
                open_flanks = flanks + wide_flanks
                has_doorframe = any(f <= max_door_d and (opening_d - f) >= 0.35 for f in open_flanks)
                if not has_doorframe:
                    continue
            verified.append(c)
            continue

        # Solid furniture / person must have an actual LiDAR return within max_dist_m that agrees reasonably with VLM depth
        if lidar_r is None or lidar_r > max_dist_m:
            continue
        if abs(lidar_r - est_d) > 1.65:
            continue
        verified.append(c)

    return verified


def detect_straight_pathway_from_scan(
    scan_ranges: Sequence[float],
    robot_xy_yaw: Tuple[float, float, float],
    angle_min: float = -math.pi,
    angle_inc: float = (2.0 * math.pi) / 360.0,
    min_length_m: float = 2.2,
    max_length_m: float = 6.5,
    half_clear_width_m: float = 0.38,
) -> Optional[Dict[str, Any]]:
    """Detect a straight, wall-bounded navigable office pathway from 2D LiDAR (/scan) and return its map centerline."""
    # shortcut: 5-deg polar grid search up to 6.5m in 2D /scan; upgrade to occupancy-skeleton medial axis for curved/multi-branch halls
    if not scan_ranges:
        return None
    rng = np.asarray(scan_ranges, dtype=np.float32)
    n = rng.size
    angles = float(angle_min) + np.arange(n, dtype=np.float32) * float(angle_inc)
    valid = np.isfinite(rng) & (rng >= 0.25) & (rng <= 10.0)
    if int(np.sum(valid)) < 20:
        return None

    px = rng[valid] * np.cos(angles[valid])
    py = rng[valid] * np.sin(angles[valid])

    best: Optional[Tuple[float, float, float, float, float]] = None  # (score, theta, clear_len, center_lat, width_m)
    for deg in range(-60, 65, 5):
        th = math.radians(float(deg))
        c, s = math.cos(th), math.sin(th)
        # Project all LiDAR hits onto candidate pathway axis: along = forward, perp = +left/-right
        along = c * px + s * py
        perp = -s * px + c * py

        # Closest obstacle blocking the central robot corridor
        in_lane = (along >= 0.30) & (np.abs(perp) <= half_clear_width_m)
        clear_len = float(np.min(along[in_lane]) - 0.25) if np.any(in_lane) else max_length_m
        clear_len = min(max_length_m, clear_len)
        if clear_len < min_length_m:
            continue

        # Check parallel side walls along [0.3m .. clear_len] to confirm a real hallway/aisle and center within it
        seg_mask = (along >= 0.30) & (along <= clear_len)
        left_walls = perp[seg_mask & (perp > half_clear_width_m) & (perp <= 2.20)]
        right_walls = perp[seg_mask & (perp < -half_clear_width_m) & (perp >= -2.20)]
        n_wall_pts = int(left_walls.size + right_walls.size)
        if n_wall_pts < 8:
            continue

        left_d = float(np.median(left_walls)) if left_walls.size >= 3 else 0.95
        right_d = float(np.median(right_walls)) if right_walls.size >= 3 else -0.95
        width_m = left_d - right_d
        if width_m < 0.80 or width_m > 4.20:
            continue
        center_lat = 0.5 * (left_d + right_d) if (left_walls.size >= 3 and right_walls.size >= 3) else 0.0

        # Score favors long straight corridors with strong parallel side-wall support and forward alignment
        score = clear_len * (1.0 + 0.015 * min(40, n_wall_pts)) * (1.0 - 0.15 * abs(th))
        if best is None or score > best[0]:
            best = (score, th, clear_len, center_lat, width_m)

    if best is None:
        return None

    _, th_b, length_m, lat_b, width_m = best
    rx, ry, ryaw = float(robot_xy_yaw[0]), float(robot_xy_yaw[1]), float(robot_xy_yaw[2])
    global_yaw = math.atan2(math.sin(ryaw + th_b), math.cos(ryaw + th_b))
    perp_yaw = global_yaw + math.pi * 0.5

    sx = rx + lat_b * math.cos(perp_yaw) + 0.30 * math.cos(global_yaw)
    sy = ry + lat_b * math.sin(perp_yaw) + 0.30 * math.sin(global_yaw)
    ex = sx + (length_m - 0.30) * math.cos(global_yaw)
    ey = sy + (length_m - 0.30) * math.sin(global_yaw)

    return {
        "start_xy": [round(sx, 3), round(sy, 3)],
        "end_xy": [round(ex, 3), round(ey, 3)],
        "yaw_rad": round(global_yaw, 3),
        "length_m": round(length_m - 0.30, 2),
        "width_m": round(width_m, 2),
    }


class CrossModalDisagreementEngine:
    """Evaluates cross-modal agreement/conflict across IMU proprioception, 2D LiDAR SLAM, and Small VLM."""

    def evaluate(
        self,
        imu: IMUStatus,
        geo: GeoStatus,
        vlm_parsed: Optional[Dict[str, Any]],
    ) -> DisagreementResult:
        reasons: List[str] = []
        conflict_type = "none"
        disagreement = 0.0

        vlm_conf = 0.5
        hazards = []
        objects = []
        if vlm_parsed:
            try:
                vlm_conf = max(0.05, min(1.0, float(vlm_parsed.get("confidence", 0.70))))
            except (TypeError, ValueError):
                vlm_conf = 0.70
            hazards = [
                h for h in (vlm_parsed.get("hazards") or [])
                if isinstance(h, dict) and str(h.get("type", "")).strip().lower() in VALID_HAZARD_TYPES
            ]
            objects = vlm_parsed.get("objects") or []

        u_sem = round(1.0 - vlm_conf if vlm_parsed else 0.65, 4)
        front_lidar = geo.sectors_m.get("front")
        front_clear = (front_lidar is None) or (front_lidar >= 3.0)

        # 1. Vision sees close hazard (glass door, wet floor, tape, cable) where 2D LiDAR sees free space
        for hz in hazards:
            h_dist = float(hz.get("approx_dist_m", 1.8) or 1.8)
            h_conf = float(hz.get("confidence", vlm_conf) or vlm_conf)
            h_type = str(hz.get("type", "hazard"))
            if h_dist <= 2.8 and front_clear and not imu.blur_gate_blocked:
                d_cand = min(1.0, 0.55 + 0.40 * h_conf)
                if d_cand > disagreement:
                    disagreement = d_cand
                    conflict_type = "vision_vs_lidar_hazard"
                reasons.append(
                    f"VLM detected '{h_type}' at ~{h_dist:.1f}m (conf={h_conf:.2f}) while 2D LiDAR front reads "
                    f"{'inf' if front_lidar is None else f'{front_lidar:.2f}m'}."
                )

        # 2. VLM claims close obstacle during rapid turn / blur while LiDAR confirms open space
        if imu.blur_gate_blocked and front_clear and (hazards or any(float(o.get("approx_dist_m", 9.0) or 9.0) < 1.2 for o in objects)):
            disagreement = max(disagreement, 0.72)
            conflict_type = "blur_hallucination"
            u_sem = min(1.0, u_sem + 0.35)
            reasons.append(
                f"High IMU motion (gyro={imu.gyro_norm_rps:.2f} rad/s) coincides with close VLM detection while LiDAR is clear."
            )

        # 3. Proprioceptive/IMU slip or slope where Vision reported zero hazards ("body feels unseen hazard")
        if (imu.slip_detected or imu.posture_state != "level") and not hazards:
            d_cand = 0.78 if imu.slip_detected else 0.55
            if d_cand > disagreement:
                disagreement = d_cand
                conflict_type = "somatic_unseen_slip"
            reasons.append(
                f"IMU felt {('slip=' + f'{imu.slip_lin_mps:.2f}m/s') if imu.slip_detected else imu.posture_state} "
                f"(tilt={imu.tilt_deg:.1f} deg) on visually clear floor."
            )

        # 4. High geometric/corridor symmetry uncertainty
        if geo.u_geo >= 0.60 and disagreement < 0.55:
            disagreement = max(disagreement, round(0.8 * geo.u_geo, 3))
            conflict_type = "loc_ambiguity"
            reasons.append(
                f"Elevated SLAM localization uncertainty (u_geo={geo.u_geo:.2f}, pos_std={geo.amcl_pos_std_m:.2f}m, margin={geo.sym_margin:.2f})."
            )

        # Calibrated modality trust weights (w_imu, w_lidar, w_vlm) summing to 1.0
        raw_imu = max(0.15, 1.15 - 0.5 * imu.u_imu)
        raw_lidar = 0.45 if conflict_type == "vision_vs_lidar_hazard" else max(0.20, 1.10 - 0.6 * geo.u_geo)
        raw_vlm = 0.15 if imu.blur_gate_blocked else max(0.15, 1.0 - 0.75 * u_sem)
        total = raw_imu + raw_lidar + raw_vlm
        weights = (round(raw_imu / total, 3), round(raw_lidar / total, 3), round(raw_vlm / total, 3))

        return DisagreementResult(
            disagreement=round(disagreement, 4),
            conflict_type=conflict_type,
            modality_weights=weights,
            u_sem=round(u_sem, 4),
            reasons=reasons,
        )

    def evaluate_door_belief(
        self,
        belief: Any,
        loc_conf: float,
        *,
        lidar_sees_gap: Optional[bool] = None,
        vlm_state: Optional[str] = None,
        loc_conf_min: float = 0.50,
        p_glass_wall_thresh: float = 0.60,
        p_open_enter_thresh: float = 0.80,
        p_open_skip_thresh: float = 0.20,
        min_obs_enter: int = 2,
        min_obs_skip: int = 2,
    ) -> "DoorDecision":
        """Level 3 disagreement-aware door decision rule.

        Combines persistent DoorBelief (p_open, p_glass, n_obs), localization confidence,
        and live LiDAR-vs-VLM disagreement into an explicit navigation/information-gathering action.
        """
        lc = max(0.0, min(1.0, float(loc_conf)))
        p_open = float(getattr(belief, "p_open", 0.5))
        p_glass = float(getattr(belief, "p_glass", 0.2))
        n_obs = int(getattr(belief, "n_obs", 0))
        n_vlm_obs = int(getattr(belief, "n_vlm_obs", 0))
        eff_gap = lidar_sees_gap if lidar_sees_gap is not None else getattr(belief, "last_lidar_sees_gap", None)
        eff_vlm = (vlm_state if vlm_state is not None else str(getattr(belief, "last_vlm_state", ""))).strip().lower()

        # 1. Localization drift lowers trust in everything built on top
        if lc < float(loc_conf_min):
            return DoorDecision(
                action="RELOCALIZE_FIRST",
                conflict_type="loc_low",
                reason=f"loc_conf={lc:.2f} < {loc_conf_min:.2f}; relocalize before door decision",
                p_open=p_open,
                p_glass=p_glass,
                n_obs=n_obs,
                loc_conf=lc,
            )

        # 2. Glass door: LiDAR is fooled by glass -> require >= 2 observations before sealing as wall!
        if p_glass > float(p_glass_wall_thresh):
            eff_glass_obs = n_vlm_obs if n_vlm_obs > 0 else n_obs
            ctype = "lidar_fooled_by_glass" if eff_gap is True else "none"
            if eff_glass_obs >= 2:
                return DoorDecision(
                    action="TREAT_AS_WALL",
                    conflict_type=ctype,
                    reason=f"p_glass={p_glass:.2f} > {p_glass_wall_thresh:.2f} (n_obs={n_obs}); treat as virtual wall",
                    p_open=p_open,
                    p_glass=p_glass,
                    n_obs=n_obs,
                    loc_conf=lc,
                )
            return DoorDecision(
                action="GET_ANOTHER_VIEW",
                conflict_type="single_frame_glass_suspect",
                reason=f"p_glass={p_glass:.2f} > {p_glass_wall_thresh:.2f} on 1 frame; verify with 2nd view",
                p_open=p_open,
                p_glass=p_glass,
                n_obs=n_obs,
                loc_conf=lc,
            )

        # 3. Direct conflict: LiDAR sees solid wall while VLM claims open door -> re-observe!
        if eff_gap is False and eff_vlm in ("open", "open_door"):
            return DoorDecision(
                action="GET_ANOTHER_VIEW",
                conflict_type="wall_vs_open_vlm",
                reason=f"LiDAR wall conflicts with VLM 'open' (p_open={p_open:.2f}); gather another view",
                p_open=p_open,
                p_glass=p_glass,
                n_obs=n_obs,
                loc_conf=lc,
            )

        # 4. Confident open door with multi-observation support
        if p_open > float(p_open_enter_thresh) and n_obs >= int(min_obs_enter):
            return DoorDecision(
                action="ENTER",
                conflict_type="none",
                reason=f"p_open={p_open:.2f} > {p_open_enter_thresh:.2f} (n_obs={n_obs}); enter doorway",
                p_open=p_open,
                p_glass=p_glass,
                n_obs=n_obs,
                loc_conf=lc,
            )

        # 5. Confident closed door with multi-observation support
        if p_open < float(p_open_skip_thresh) and n_obs >= int(min_obs_skip):
            return DoorDecision(
                action="SKIP",
                conflict_type="none",
                reason=f"p_open={p_open:.2f} < {p_open_skip_thresh:.2f} (n_obs={n_obs}); skip closed door",
                p_open=p_open,
                p_glass=p_glass,
                n_obs=n_obs,
                loc_conf=lc,
            )

        # 6. LiDAR sees free gap while VLM is silent -> approach slowly to gather visual evidence
        if eff_gap is True and not eff_vlm and n_vlm_obs == 0:
            return DoorDecision(
                action="APPROACH_SLOWLY",
                conflict_type="lidar_only_silent_vlm",
                reason=f"LiDAR gap with silent VLM (p_open={p_open:.2f}, n_obs={n_obs}); approach slowly",
                p_open=p_open,
                p_glass=p_glass,
                n_obs=n_obs,
                loc_conf=lc,
            )

        # 7. Default on uncertainty: actively gather another view instead of guessing
        return DoorDecision(
            action="GET_ANOTHER_VIEW",
            conflict_type="uncertain",
            reason=f"Uncertain door belief (p_open={p_open:.2f}, p_glass={p_glass:.2f}, n_obs={n_obs}); gather evidence",
            p_open=p_open,
            p_glass=p_glass,
            n_obs=n_obs,
            loc_conf=lc,
        )


@dataclass
class DoorDecision:
    """Structured Level 3 door action emitted by CrossModalDisagreementEngine.evaluate_door_belief."""

    action: str
    conflict_type: str
    reason: str
    p_open: float
    p_glass: float
    n_obs: int
    loc_conf: float


def decide_door(belief: Any, loc_conf: float, **kwargs: Any) -> DoorDecision:
    """Module-level convenience wrapper around CrossModalDisagreementEngine.evaluate_door_belief."""
    return CrossModalDisagreementEngine().evaluate_door_belief(belief, loc_conf, **kwargs)


def build_multimodal_prompt_context(
    imu: IMUStatus,
    geo: GeoStatus,
    known_landmarks: Sequence[Dict[str, Any]] = (),
    aruco_ids: Sequence[int] = (),
    user_instruction: str = "",
) -> str:
    """Format compact (~140 token) multimodal robot state block injected alongside the camera frame."""
    sec = {k: ("inf" if v is None else f"{v:.2f}m") for k, v in (geo.sectors_m or {}).items()}
    lm_names = [f"{lm.get('label')}@({lm['position_xy'][0]:.1f},{lm['position_xy'][1]:.1f})" for lm in list(known_landmarks)[:8]]
    ctx = {
        "pose_map": {"frame": geo.frame, "x": round(geo.x, 2), "y": round(geo.y, 2), "yaw_deg": round(math.degrees(geo.yaw), 1)},
        "u_geo": geo.u_geo,
        "imu": {
            "posture": imu.posture_state,
            "tilt_deg": imu.tilt_deg,
            "gyro_rps": round(imu.gyro_norm_rps, 2),
            "blur_risk": imu.blur_gate_blocked,
            "slip": imu.slip_detected,
        },
        "lidar_sectors": sec,
        "visible_aruco_ids": list(aruco_ids),
        "known_map_landmarks": lm_names,
    }
    task = user_instruction.strip() or "Tag salient landmarks/hazards and summarize current situation."
    return f"TELEMETRY_JSON: {json.dumps(ctx, separators=(',', ':'))}\nTASK: {task}"
