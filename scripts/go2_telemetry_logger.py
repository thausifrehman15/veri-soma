#!/usr/bin/env python3
"""Log Unitree Go2 LiDAR, IMU, and map-frame pose whenever the robot is being moved.

Designed to run alongside Stage 1 SLAM (`launch_go2_slam_mapping.sh`), Stage 2 Nav2
(`launch_go2_nav.sh`), or live sensors (`launch_go2_rviz.sh`). Outputs crash-safe
JSONL (one JSON record per line) and optional CSV summary rows.

Each JSONL record contains:
  - timestamp (wall ISO-8601 + unix epoch) & motion delta (dist_m, dyaw_rad)
  - pose: robot position (x, y, z) and orientation (roll, pitch, yaw) in `map`
          (falls back to `odom` if SLAM/Nav2 map TF is not active yet),
          body velocity (vx, vy, vyaw), and AMCL covariance when available
  - imu:  body IMU orientation (quaternion + rpy), gyroscope (rad/s),
          accelerometer (m/s^2), and source (`sportmodestate` or `utlidar_imu`)
  - lidar: 6-sector obstacle clearances (front, front_left, left, rear, right,
           front_right), min range, full 360-bin `/scan` ranges (null for inf),
           and optional downsampled 3D `/go2/lidar/points` (`--include-3d-cloud`)

Examples:
  # Default: log to logs/go2_telemetry_<timestamp>.jsonl ONLY when Go2 moves (5 Hz max)
  source /opt/ros/humble/setup.bash
  python3 scripts/go2_telemetry_logger.py

  # Custom output path + CSV summary + 10 Hz
  python3 scripts/go2_telemetry_logger.py --out logs/run1.jsonl --csv logs/run1.csv --hz 10

  # Include downsampled 3D LiDAR XYZ points (up to 400 pts/frame)
  python3 scripts/go2_telemetry_logger.py --include-3d-cloud

  # Log continuously even while stationary, or stream raw JSON to stdout for a VLM pipe
  python3 scripts/go2_telemetry_logger.py --always
  python3 scripts/go2_telemetry_logger.py --stdout-json --no-file
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time as RclTime
from sensor_msgs.msg import Imu, LaserScan, PointCloud2
from tf2_ros import Buffer, TransformListener

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.unitree_lidar import parse_pointcloud2
from ros2_rviz.go2_rviz_bridge import quaternion_to_rpy


def _wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), digits)


def summarize_laserscan(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    include_ranges: bool = True,
) -> Dict[str, Any]:
    """Summarize a 2D LaserScan into 6 directional clearance sectors plus JSON-safe ranges."""
    n = len(ranges)
    if n == 0:
        return {
            "num_bins": 0,
            "num_valid": 0,
            "min_range_m": None,
            "sectors_m": {
                "front": None,
                "front_left": None,
                "left": None,
                "rear": None,
                "right": None,
                "front_right": None,
            },
            "angle_min_rad": round(float(angle_min), 6),
            "angle_increment_rad": round(float(angle_increment), 6),
            "range_min_m": round(float(range_min), 4),
            "range_max_m": round(float(range_max), 4),
            "ranges_m": [] if include_ranges else None,
        }

    rng = np.asarray(ranges, dtype=np.float32)
    ang_deg = np.degrees(float(angle_min) + np.arange(n, dtype=np.float32) * float(angle_increment))
    ang_deg = ((ang_deg + 180.0) % 360.0) - 180.0
    valid = np.isfinite(rng) & (rng >= float(range_min)) & (rng <= float(range_max))

    def _sector_min(lo_deg: float, hi_deg: float) -> Optional[float]:
        if lo_deg <= hi_deg:
            m = valid & (ang_deg >= lo_deg) & (ang_deg <= hi_deg)
        else:
            m = valid & ((ang_deg >= lo_deg) | (ang_deg <= hi_deg))
        return round(float(np.min(rng[m])), 4) if np.any(m) else None

    sectors = {
        "front": _sector_min(-25.0, 25.0),
        "front_left": _sector_min(25.0, 65.0),
        "left": _sector_min(65.0, 125.0),
        "rear": _sector_min(125.0, -125.0),
        "right": _sector_min(-125.0, -65.0),
        "front_right": _sector_min(-65.0, -25.0),
    }

    ranges_out = None
    if include_ranges:
        ranges_out = [
            round(float(r), 3) if (math.isfinite(float(r)) and range_min <= float(r) <= range_max) else None
            for r in rng
        ]

    return {
        "num_bins": int(n),
        "num_valid": int(np.sum(valid)),
        "min_range_m": round(float(np.min(rng[valid])), 4) if np.any(valid) else None,
        "sectors_m": sectors,
        "angle_min_rad": round(float(angle_min), 6),
        "angle_increment_rad": round(float(angle_increment), 6),
        "range_min_m": round(float(range_min), 4),
        "range_max_m": round(float(range_max), 4),
        "ranges_m": ranges_out,
    }


class MotionGate:
    """Emit telemetry records only when the robot translates, rotates, or has non-zero velocity."""

    def __init__(
        self,
        min_dist_m: float = 0.02,
        min_yaw_rad: float = 0.03,
        min_linear_speed: float = 0.03,
        min_angular_speed: float = 0.05,
    ) -> None:
        self.min_dist_m = float(min_dist_m)
        self.min_yaw_rad = float(min_yaw_rad)
        self.min_linear_speed = float(min_linear_speed)
        self.min_angular_speed = float(min_angular_speed)
        self._last_pose: Optional[Tuple[float, float, float]] = None

    def check(
        self,
        pose_xy_yaw: Tuple[float, float, float],
        twist_vx_vy_vyaw: Tuple[float, float, float],
        *,
        always: bool = False,
    ) -> Tuple[bool, Dict[str, float]]:
        x, y, yaw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
        vx, vy, vyaw = float(twist_vx_vy_vyaw[0]), float(twist_vx_vy_vyaw[1]), float(twist_vx_vy_vyaw[2])
        lin_speed = math.hypot(vx, vy)
        ang_speed = abs(vyaw)

        if self._last_pose is None:
            self._last_pose = (x, y, yaw)
            moving_now = always or (lin_speed >= self.min_linear_speed) or (ang_speed >= self.min_angular_speed)
            return moving_now, {"delta_dist_m": 0.0, "delta_yaw_rad": 0.0, "linear_speed_mps": round(lin_speed, 4)}

        lx, ly, lyaw = self._last_pose
        dist = math.hypot(x - lx, y - ly)
        dyaw = abs(_wrap_angle(yaw - lyaw))
        moved = (
            always
            or dist >= self.min_dist_m
            or dyaw >= self.min_yaw_rad
            or lin_speed >= self.min_linear_speed
            or ang_speed >= self.min_angular_speed
        )
        if moved:
            self._last_pose = (x, y, yaw)
        return moved, {
            "delta_dist_m": round(dist, 4),
            "delta_yaw_rad": round(dyaw, 4),
            "linear_speed_mps": round(lin_speed, 4),
        }


class Go2TelemetryLoggerNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("go2_telemetry_logger")
        self.args = args
        self._lock = threading.Lock()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._latest_odom_pose: Optional[Tuple[float, float, float, float, float, float]] = None
        self._latest_twist: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._latest_amcl_cov: Optional[Dict[str, float]] = None
        self._latest_sport_imu: Optional[Dict[str, Any]] = None
        self._latest_lidar_imu: Optional[Dict[str, Any]] = None
        self._latest_scan: Optional[Dict[str, Any]] = None
        self._latest_cloud_xyz: Optional[list[list[float]]] = None

        self._motion_gate = MotionGate(
            min_dist_m=args.min_dist,
            min_yaw_rad=args.min_yaw,
            min_linear_speed=args.min_speed,
            min_angular_speed=args.min_yaw_speed,
        )
        self._sample_count = 0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos)
        self.create_subscription(Odometry, "/go2/odom", self._on_odom, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl_pose, 10)
        self.create_subscription(Imu, "/utlidar/imu", self._on_lidar_imu, sensor_qos)
        if args.include_3d_cloud:
            self.create_subscription(PointCloud2, "/go2/lidar/points", self._on_cloud, sensor_qos)

        try:
            from unitree_go.msg import SportModeState
            self.create_subscription(SportModeState, "/lf/sportmodestate", self._on_sport_state, sensor_qos)
            self._has_sport_sub = True
        except ImportError:
            self._has_sport_sub = False

        self._jsonl_fh = None
        self._csv_fh = None
        self._csv_writer = None
        if not args.no_file and args.out:
            out_path = Path(args.out)
            if not out_path.is_absolute():
                out_path = REPO_ROOT / out_path
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_fh = open(out_path, "a", encoding="utf-8")
            self.out_path = out_path
        else:
            self.out_path = None

        if args.csv:
            csv_path = Path(args.csv)
            if not csv_path.is_absolute():
                csv_path = REPO_ROOT / csv_path
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not csv_path.exists() or csv_path.stat().st_size == 0
            self._csv_fh = open(csv_path, "a", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_fh)
            if write_header:
                self._csv_writer.writerow([
                    "timestamp_unix", "frame", "x", "y", "z", "roll", "pitch", "yaw",
                    "vx", "vy", "vyaw", "imu_source",
                    "imu_roll", "imu_pitch", "imu_yaw",
                    "gyro_x", "gyro_y", "gyro_z",
                    "acc_x", "acc_y", "acc_z",
                    "lidar_min_m", "front_m", "left_m", "rear_m", "right_m", "valid_beams",
                ])
            self.csv_path = csv_path
        else:
            self.csv_path = None

        period = 1.0 / max(0.5, float(args.hz))
        self.create_timer(period, self._tick_cb)

    def _on_scan(self, msg: LaserScan) -> None:
        summary = summarize_laserscan(
            msg.ranges,
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
            include_ranges=not self.args.compact_lidar,
        )
        with self._lock:
            self._latest_scan = summary

    def _on_cloud(self, msg: PointCloud2) -> None:
        pts = parse_pointcloud2(msg)
        if pts.size == 0:
            return
        max_pts = max(10, int(self.args.max_3d_points))
        stride = max(1, pts.shape[0] // max_pts)
        sampled = np.round(pts[::stride][:max_pts], 3).tolist()
        with self._lock:
            self._latest_cloud_xyz = sampled

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        r, pi, y = quaternion_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        tw = msg.twist.twist
        with self._lock:
            self._latest_odom_pose = (float(p.x), float(p.y), float(p.z), r, pi, y)
            self._latest_twist = (float(tw.linear.x), float(tw.linear.y), float(tw.angular.z))

    def _on_amcl_pose(self, msg: PoseWithCovarianceStamped) -> None:
        cov = msg.pose.covariance
        with self._lock:
            self._latest_amcl_cov = {
                "xx": round(float(cov[0]), 5),
                "yy": round(float(cov[7]), 5),
                "yaw": round(float(cov[35]), 5),
            }

    def _on_sport_state(self, msg) -> None:
        imu = msg.imu_state
        # Unitree Go2 IMUState.quaternion is [w, x, y, z]
        qw, qx, qy, qz = [float(v) for v in imu.quaternion]
        roll, pitch, yaw = [float(v) for v in imu.rpy]
        gx, gy, gz = [float(v) for v in imu.gyroscope]
        ax, ay, az = [float(v) for v in imu.accelerometer]
        vel = msg.velocity
        with self._lock:
            self._latest_sport_imu = {
                "source": "sportmodestate",
                "quaternion": {"x": round(qx, 5), "y": round(qy, 5), "z": round(qz, 5), "w": round(qw, 5)},
                "rpy_rad": {"roll": round(roll, 4), "pitch": round(pitch, 4), "yaw": round(yaw, 4)},
                "angular_velocity_rps": {"x": round(gx, 4), "y": round(gy, 4), "z": round(gz, 4)},
                "linear_acceleration_mps2": {"x": round(ax, 4), "y": round(ay, 4), "z": round(az, 4)},
                "temperature_c": int(getattr(imu, "temperature", 0)),
            }
            self._latest_twist = (float(vel[0]), float(vel[1]), float(msg.yaw_speed))

    def _on_lidar_imu(self, msg: Imu) -> None:
        q = msg.orientation
        r, p, y = quaternion_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        av = msg.angular_velocity
        la = msg.linear_acceleration
        with self._lock:
            self._latest_lidar_imu = {
                "source": "utlidar_imu",
                "quaternion": {
                    "x": round(float(q.x), 5),
                    "y": round(float(q.y), 5),
                    "z": round(float(q.z), 5),
                    "w": round(float(q.w), 5),
                },
                "rpy_rad": {"roll": round(r, 4), "pitch": round(p, 4), "yaw": round(y, 4)},
                "angular_velocity_rps": {"x": round(float(av.x), 4), "y": round(float(av.y), 4), "z": round(float(av.z), 4)},
                "linear_acceleration_mps2": {"x": round(float(la.x), 4), "y": round(float(la.y), 4), "z": round(float(la.z), 4)},
            }

    def _lookup_pose(self) -> Optional[Tuple[str, float, float, float, float, float, float]]:
        for frame in ("map", "odom"):
            try:
                tf = self.tf_buffer.lookup_transform(frame, "base_link", RclTime(), timeout=Duration(seconds=0.02))
                tr = tf.transform.translation
                rot = tf.transform.rotation
                r, p, y = quaternion_to_rpy(rot.x, rot.y, rot.z, rot.w)
                return frame, float(tr.x), float(tr.y), float(tr.z), r, p, y
            except Exception:
                continue
        with self._lock:
            if self._latest_odom_pose is not None:
                x, y, z, r, p, yaw = self._latest_odom_pose
                return "odom", x, y, z, r, p, yaw
        return None

    def _tick_cb(self) -> None:
        pose_tuple = self._lookup_pose()
        if pose_tuple is None:
            return
        frame, x, y, z, roll, pitch, yaw = pose_tuple
        if self.args.require_map and frame != "map":
            return

        with self._lock:
            twist = self._latest_twist
            amcl_cov = dict(self._latest_amcl_cov) if self._latest_amcl_cov is not None else None
            imu = self._latest_sport_imu or self._latest_lidar_imu
            scan = self._latest_scan
            cloud_xyz = self._latest_cloud_xyz

        should_emit, motion = self._motion_gate.check((x, y, yaw), twist, always=self.args.always)
        if not should_emit:
            return

        now_unix = time.time()
        record: Dict[str, Any] = {
            "seq": self._sample_count,
            "timestamp_iso": datetime.fromtimestamp(now_unix, tz=timezone.utc).isoformat(),
            "timestamp_unix": round(now_unix, 4),
            "motion": motion,
            "pose": {
                "frame": frame,
                "x": round(x, 4),
                "y": round(y, 4),
                "z": round(z, 4),
                "roll_rad": round(roll, 4),
                "pitch_rad": round(pitch, 4),
                "yaw_rad": round(yaw, 4),
                "velocity_body": {
                    "vx": round(twist[0], 4),
                    "vy": round(twist[1], 4),
                    "vyaw": round(twist[2], 4),
                },
                "amcl_covariance": amcl_cov,
            },
            "imu": imu,
            "lidar": scan,
        }
        if self.args.include_3d_cloud:
            record["lidar_3d_base_xyz"] = cloud_xyz

        line = json.dumps(record, separators=(",", ":"))
        if self._jsonl_fh is not None:
            self._jsonl_fh.write(line + "\n")
            self._jsonl_fh.flush()

        if self._csv_writer is not None and self._csv_fh is not None:
            imu_src = imu["source"] if imu else ""
            imu_rpy = imu["rpy_rad"] if imu else {}
            imu_g = imu["angular_velocity_rps"] if imu else {}
            imu_a = imu["linear_acceleration_mps2"] if imu else {}
            sec = scan["sectors_m"] if scan else {}
            self._csv_writer.writerow([
                record["timestamp_unix"], frame,
                round(x, 4), round(y, 4), round(z, 4), round(roll, 4), round(pitch, 4), round(yaw, 4),
                round(twist[0], 4), round(twist[1], 4), round(twist[2], 4), imu_src,
                imu_rpy.get("roll"), imu_rpy.get("pitch"), imu_rpy.get("yaw"),
                imu_g.get("x"), imu_g.get("y"), imu_g.get("z"),
                imu_a.get("x"), imu_a.get("y"), imu_a.get("z"),
                scan["min_range_m"] if scan else None,
                sec.get("front"), sec.get("left"), sec.get("rear"), sec.get("right"),
                scan["num_valid"] if scan else 0,
            ])
            self._csv_fh.flush()

        self._sample_count += 1

        if self.args.stdout_json:
            print(line, flush=True)
        elif not self.args.quiet:
            front = scan["sectors_m"]["front"] if scan else None
            left = scan["sectors_m"]["left"] if scan else None
            right = scan["sectors_m"]["right"] if scan else None
            imu_str = (
                f"rpy=({imu['rpy_rad']['roll']:+.2f},{imu['rpy_rad']['pitch']:+.2f},{imu['rpy_rad']['yaw']:+.2f}) "
                f"gz={imu['angular_velocity_rps']['z']:+.2f}"
                if imu
                else "imu=waiting"
            )
            f_str = f"{front:.2f}m" if front is not None else "inf"
            l_str = f"{left:.2f}m" if left is not None else "inf"
            r_str = f"{right:.2f}m" if right is not None else "inf"
            print(
                f"[{time.strftime('%H:%M:%S')}] #{self._sample_count:04d} "
                f"{frame}=({x:+.2f}, {y:+.2f}, yaw={yaw:+.2f}) "
                f"v=({twist[0]:+.2f},{twist[1]:+.2f},{twist[2]:+.2f}) | "
                f"{imu_str} | lidar(F={f_str}, L={l_str}, R={r_str})",
                flush=True,
            )

    def close_files(self) -> None:
        if self._jsonl_fh is not None:
            self._jsonl_fh.close()
            self._jsonl_fh = None
        if self._csv_fh is not None:
            self._csv_fh.close()
            self._csv_fh = None


def parse_args() -> argparse.Namespace:
    default_out = f"logs/go2_telemetry_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    parser = argparse.ArgumentParser(
        description="Output Unitree Go2 LiDAR, IMU, and map-frame pose whenever the robot moves."
    )
    parser.add_argument("--out", default=default_out, help=f"JSONL output file path (default: {default_out})")
    parser.add_argument("--csv", default="", help="Optional flat CSV summary output path")
    parser.add_argument("--no-file", action="store_true", help="Do not write a JSONL file (use with --stdout-json)")
    parser.add_argument("--hz", type=float, default=5.0, help="Maximum logging frequency in Hz (default: 5.0)")
    parser.add_argument("--always", action="store_true", help="Log continuously even when robot is stationary")
    parser.add_argument("--require-map", action="store_true", help="Wait until map->base_link TF is active before logging")
    parser.add_argument("--min-dist", type=float, default=0.02, help="Min XY move (m) to trigger a sample (default: 0.02)")
    parser.add_argument("--min-yaw", type=float, default=0.03, help="Min yaw change (rad) to trigger a sample (default: 0.03)")
    parser.add_argument("--min-speed", type=float, default=0.03, help="Min body linear speed (m/s) considered moving")
    parser.add_argument("--min-yaw-speed", type=float, default=0.05, help="Min yaw speed (rad/s) considered moving")
    parser.add_argument("--compact-lidar", action="store_true", help="Omit 360-bin ranges_m array (keep 6-sector summary only)")
    parser.add_argument("--include-3d-cloud", action="store_true", help="Also include downsampled 3D /go2/lidar/points XYZ")
    parser.add_argument("--max-3d-points", type=int, default=400, help="Max 3D points per frame when --include-3d-cloud is set")
    parser.add_argument("--stdout-json", action="store_true", help="Print raw JSON lines to stdout instead of formatted summary")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal summary lines (still writes file)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = Go2TelemetryLoggerNode(args)
    if not args.stdout_json and not args.quiet:
        mode = "continuous (--always)" if args.always else f"motion-gated (dist>={args.min_dist}m or yaw>={args.min_yaw}rad)"
        dest = str(node.out_path) if node.out_path else "stdout only"
        print(f"Go2 Telemetry Logger started ({mode}, max {args.hz:.1f} Hz) -> {dest}")
        if node.csv_path:
            print(f"CSV summary -> {node.csv_path}")
        print("Move Go2 (teleop or Nav2) to record LiDAR + IMU + map pose. Press Ctrl+C to stop.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        count = node._sample_count
        out_p = node.out_path
        node.close_files()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if not args.stdout_json and not args.quiet:
            print(f"\nStopped. Recorded {count} sample(s)" + (f" to {out_p}" if out_p else "") + ".")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
