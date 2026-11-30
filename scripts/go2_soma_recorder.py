#!/usr/bin/env python3
"""Record synchronized Go2 RGB keyframes, 20Hz IMU+slip, LiDAR, AMCL, VLM & HRI logs for SOMA-Fuse training."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from geometry_msgs.msg import PoseWithCovarianceStamped, TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time as RclTime
from sensor_msgs.msg import CompressedImage, Imu, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ros2_rviz.go2_rviz_bridge import quaternion_to_rpy
from vlm.sensor_context import GeometricUncertaintyMonitor, IMUStabilityMonitor


def annotate_future_horizon_labels(records: List[Dict[str, Any]], horizon_sec: float = 2.0) -> List[Dict[str, Any]]:
    """Compute self-supervised future_2s_risk and calibrated disagreement targets across an episode."""
    n = len(records)
    for i, rec in enumerate(records):
        t0 = float(rec["timestamp"])
        future_slip = False
        future_tilt = False
        future_close = False
        for j in range(i + 1, n):
            dt = float(records[j]["timestamp"]) - t0
            if dt > horizon_sec:
                break
            imu_j = records[j].get("imu_status") or {}
            geo_j = records[j].get("geo_status") or {}
            if imu_j.get("slip_detected"):
                future_slip = True
            if float(imu_j.get("tilt_deg", 0.0)) >= 14.0:
                future_tilt = True
            front_j = (geo_j.get("sectors_m") or {}).get("front")
            if front_j is not None and float(front_j) < 0.42:
                future_close = True

        risk = 1.0 if (future_slip or future_tilt or future_close) else 0.0
        vlm_s = rec.get("vlm_scene") or {}
        base_dis = float(vlm_s.get("disagreement", 0.0) or 0.0)
        # If robot slipped right after visual clearance, raise ground-truth cross-modal disagreement
        if future_slip and not (vlm_s.get("hazards") or []):
            base_dis = max(base_dis, 0.85)
        h_resp = rec.get("human_decision")
        if h_resp == "mark_hazard":
            risk = 1.0
            base_dis = max(base_dis, 0.90)
        elif h_resp == "override_safe":
            risk = 0.0
            base_dis = min(base_dis, 0.15)

        rec["labels"] = {
            "future_2s_risk": risk,
            "future_slip": future_slip,
            "future_tilt": future_tilt,
            "future_close_obstacle": future_close,
            "target_disagreement": round(float(base_dis), 4),
        }
    return records


class Go2SomaRecorderNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("go2_soma_recorder")
        self.args = args
        self._lock = threading.Lock()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        ep_dir = Path(args.out_dir)
        if not ep_dir.is_absolute():
            ep_dir = REPO_ROOT / ep_dir
        self.ep_dir = ep_dir
        self.frames_dir = ep_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.raw_jsonl = ep_dir / "episode_raw.jsonl"
        self.final_jsonl = ep_dir / "episode.jsonl"
        self._fh = open(self.raw_jsonl, "w", encoding="utf-8")

        self.imu_mon = IMUStabilityMonitor()
        self.geo_mon = GeometricUncertaintyMonitor()
        self._latest_jpeg: Optional[bytes] = None
        self._odom_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._actual_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._cmd_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._amcl_cov: Optional[Dict[str, float]] = None
        self._scan_msg: Optional[LaserScan] = None
        self._vlm_scene: Optional[Dict[str, Any]] = None
        self._human_decision: Optional[str] = None
        self._last_kf_pose: Optional[Tuple[float, float, float]] = None
        self._last_kf_mono: float = 0.0
        self._frame_idx = 0
        self.records: List[Dict[str, Any]] = []

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.create_subscription(CompressedImage, "/go2/camera/image_raw/compressed", self._on_cam, sensor_qos)
        self.create_subscription(Imu, "/go2/imu", self._on_imu, sensor_qos)
        self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos)
        self.create_subscription(Odometry, "/go2/odom", self._on_odom, 10)
        self.create_subscription(TwistStamped, "/go2/cmd_vel_applied", self._on_cmd, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl, 10)
        self.create_subscription(String, "/go2/vlm/scene", self._on_scene, 10)
        self.create_subscription(String, "/go2/vlm/human_response", self._on_human, 10)

        self.create_timer(1.0 / max(1.0, float(args.hz)), self._tick_cb)

    def _on_cam(self, msg: CompressedImage) -> None:
        if msg.data:
            with self._lock:
                self._latest_jpeg = bytes(msg.data)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        _, _, yaw = quaternion_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        tw = msg.twist.twist
        with self._lock:
            self._odom_pose = (float(p.x), float(p.y), yaw)
            self._actual_vel = (float(tw.linear.x), float(tw.linear.y), float(tw.angular.z))

    def _on_cmd(self, msg: TwistStamped) -> None:
        tw = msg.twist
        with self._lock:
            self._cmd_vel = (float(tw.linear.x), float(tw.linear.y), float(tw.angular.z))

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        r, p, y = quaternion_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        av, la = msg.angular_velocity, msg.linear_acceleration
        with self._lock:
            self.imu_mon.update((r, p, y), (float(av.x), float(av.y), float(av.z)), (float(la.x), float(la.y), float(la.z)), self._cmd_vel, self._actual_vel)

    def _on_scan(self, msg: LaserScan) -> None:
        with self._lock:
            self._scan_msg = msg

    def _on_amcl(self, msg: PoseWithCovarianceStamped) -> None:
        c = msg.pose.covariance
        with self._lock:
            self._amcl_cov = {"xx": float(c[0]), "yy": float(c[7]), "yaw": float(c[35])}

    def _on_scene(self, msg: String) -> None:
        try:
            with self._lock:
                self._vlm_scene = json.loads(msg.data)
        except Exception:
            pass

    def _on_human(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            dec = str(d.get("decision", ""))
        except Exception:
            dec = msg.data.strip()
        with self._lock:
            self._human_decision = dec

    def _lookup_pose(self) -> Tuple[str, float, float, float]:
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", RclTime(), timeout=Duration(seconds=0.02))
            tr, rot = tf.transform.translation, tf.transform.rotation
            _, _, yaw = quaternion_to_rpy(rot.x, rot.y, rot.z, rot.w)
            return "map", float(tr.x), float(tr.y), yaw
        except Exception:
            with self._lock:
                return ("odom", *self._odom_pose)

    def _tick_cb(self) -> None:
        frame, rx, ry, ryaw = self._lookup_pose()
        with self._lock:
            imu = self.imu_mon.latest
            vec10 = self.imu_mon.history[-1].tolist() if self.imu_mon.history else [0.0] * 10
            scan = self._scan_msg
            cov = dict(self._amcl_cov) if self._amcl_cov else None
            jpeg = self._latest_jpeg
            vlm_s = dict(self._vlm_scene) if self._vlm_scene else None
            h_dec = self._human_decision
            self._human_decision = None

        ranges = list(scan.ranges) if scan else []
        ang_min = float(scan.angle_min) if scan else -math.pi
        ang_inc = float(scan.angle_increment) if scan else (2.0 * math.pi) / 360.0
        geo = self.geo_mon.update(frame, (rx, ry, ryaw), ranges, angle_min=ang_min, angle_inc=ang_inc, amcl_cov=cov)

        now_m = time.monotonic()
        frame_rel = None
        if jpeg is not None:
            moved = (
                self._last_kf_pose is None
                or math.hypot(rx - self._last_kf_pose[0], ry - self._last_kf_pose[1]) >= 0.45
                or abs(math.atan2(math.sin(ryaw - self._last_kf_pose[2]), math.cos(ryaw - self._last_kf_pose[2]))) >= 0.35
                or (now_m - self._last_kf_mono) >= 3.0
                or imu.slip_detected
            )
            if moved and (now_m - self._last_kf_mono) >= 0.5:
                self._frame_idx += 1
                fname = f"frame_{self._frame_idx:06d}.jpg"
                (self.frames_dir / fname).write_bytes(jpeg)
                frame_rel = f"frames/{fname}"
                self._last_kf_pose = (rx, ry, ryaw)
                self._last_kf_mono = now_m

        rec = {
            "seq": len(self.records),
            "timestamp": round(time.time(), 4),
            "scenario_tag": self.args.scenario,
            "imu_vec10": [round(float(v), 4) for v in vec10],
            "imu_status": imu.__dict__,
            "geo_status": geo.__dict__,
            "vlm_scene": vlm_s,
            "human_decision": h_dec,
            "frame_relpath": frame_rel,
        }
        self.records.append(rec)
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._fh.flush()

    def finalize(self) -> None:
        self._fh.close()
        annotated = annotate_future_horizon_labels(self.records, horizon_sec=2.0)
        with open(self.final_jsonl, "w", encoding="utf-8") as out:
            for r in annotated:
                out.write(json.dumps(r, separators=(",", ":")) + "\n")


def parse_args() -> argparse.Namespace:
    default_dir = f"datasets/ep_{time.strftime('%Y%m%d_%H%M%S')}"
    p = argparse.ArgumentParser(description="Record synchronized SOMA-Fuse episodes on Unitree Go2")
    p.add_argument("--out-dir", default=default_dir, help="Output episode directory")
    p.add_argument("--scenario", default="general", help="Scenario tag (e.g., glass_door, slippery_floor, fast_turn, corridor)")
    p.add_argument("--hz", type=float, default=10.0, help="Sampling rate in Hz (default: 10)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = Go2SomaRecorderNode(args)
    print(f"Recording SOMA-Fuse episode ({args.scenario} @ {args.hz} Hz) -> {node.ep_dir}")
    print("Press Ctrl+C to stop and compute self-supervised 2s horizon risk labels.")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finalize()
        n_rec = len(node.records)
        n_img = node._frame_idx
        out_p = node.final_jsonl
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print(f"\nSaved {n_rec} steps and {n_img} keyframes -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
