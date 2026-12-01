#!/usr/bin/env python3
"""VERI-SOMA ROS 2 Humble Cognitive Agent Node (Small VLM + L1 LiDAR SLAM + Go2 IMU + Human Oversight)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from builtin_interfaces.msg import Time as BuiltinTime
import cv2
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time as RclTime
import requests
from sensor_msgs.msg import CompressedImage, Imu, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ros2_rviz.go2_rviz_bridge import numpy_bgr_to_compressed_image, quaternion_to_rpy, rpy_to_quaternion
from scripts.go2_goto_marker import resolve_safe_station_goal
try:
    from vlm.cogfuse_model import CognitiveDecision, SomaCognitiveEngine
except ImportError:
    CognitiveDecision = Any  # type: ignore[assignment,misc]
    SomaCognitiveEngine = None  # type: ignore[assignment]
from vlm.semantic_map import SemanticMapStore, classify_object_category, classify_object_persistence
from vlm.sensor_context import (
    GeoStatus,
    GeometricUncertaintyMonitor,
    IMUKeyframeGate,
    IMUStabilityMonitor,
    IMUStatus,
    SOMA_SYSTEM_PROMPT,
    VALID_HAZARD_TYPES,
    build_multimodal_prompt_context,
    detect_straight_pathway_from_scan,
    project_vlm_object_to_map,
    resolve_door_open_state,
    verify_and_filter_vlm_objects,
)
from vlm.vlm_client import VLMConfig, create_vlm_client
from live_vlm.go2_vlm_stability import StaticInferenceGate


def _draw_dashed_rect(img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int], thickness: int = 2, dash: int = 8) -> None:
    """Draw a dashed 2D rectangle (used to visually distinguish temporary movable chairs from constant furniture)."""
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness, cv2.LINE_AA)


def _estimate_2d_object_box(obj: Dict[str, Any], cat: str, w: int, h: int) -> Tuple[int, int, int, int]:
    """Return pixel (x1, y1, x2, y2) from grounded bbox_1000 or perspective estimate from (x_norm, approx_dist_m)."""
    bbox = obj.get("bbox_1000")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1 = int(max(2, min(w - 6, round(float(bbox[0]) / 1000.0 * w))))
        y1 = int(max(56, min(h - 44, round(float(bbox[1]) / 1000.0 * h))))
        x2 = int(max(x1 + 8, min(w - 2, round(float(bbox[2]) / 1000.0 * w))))
        y2 = int(max(y1 + 8, min(h - 40, round(float(bbox[3]) / 1000.0 * h))))
        return x1, y1, x2, y2

    xc = int(max(24, min(w - 24, float(obj.get("x_norm", 0.5) or 0.5) * w)))
    dist = max(0.7, min(4.5, float(obj.get("approx_dist_m", 2.0) or 2.0)))
    scale = 1.8 / dist
    if cat == "door":
        bw, bh, cy = int(w * 0.17 * scale), int(h * 0.44 * scale), int(h * 0.46)
    elif cat == "surface":
        bw, bh, cy = int(w * 0.24 * scale), int(h * 0.24 * scale), int(h * 0.56)
    elif cat == "display":
        bw, bh, cy = int(w * 0.20 * scale), int(h * 0.20 * scale), int(h * 0.42)
    else:  # seating (chair) / other
        bw, bh, cy = int(w * 0.16 * scale), int(h * 0.28 * scale), int(h * 0.58)
    bw = max(44, min(int(w * 0.45), bw))
    bh = max(40, min(int(h * 0.62), bh))
    x1 = max(2, min(w - bw - 2, xc - bw // 2))
    y1 = max(56, min(h - bh - 40, cy - bh // 2))
    return x1, y1, min(w - 2, x1 + bw), min(h - 40, y1 + bh)


def build_3d_bbox_wireframe_points(
    cx: float, cy: float, cz: float, sx: float, sy: float, sz: float
) -> List[Point]:
    """Return the 24 vertices (12 edges) of an axis-aligned 3D bounding box for RViz/Foxglove Marker.LINE_LIST."""
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    c = [
        Point(x=cx - hx, y=cy - hy, z=cz - hz),
        Point(x=cx + hx, y=cy - hy, z=cz - hz),
        Point(x=cx + hx, y=cy + hy, z=cz - hz),
        Point(x=cx - hx, y=cy + hy, z=cz - hz),
        Point(x=cx - hx, y=cy - hy, z=cz + hz),
        Point(x=cx + hx, y=cy - hy, z=cz + hz),
        Point(x=cx + hx, y=cy + hy, z=cz + hz),
        Point(x=cx - hx, y=cy + hy, z=cz + hz),
    ]
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom face
        (4, 5), (5, 6), (6, 7), (7, 4),  # top face
        (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
    )
    pts: List[Point] = []
    for a, b in edges:
        pts.append(c[a])
        pts.append(c[b])
    return pts


def get_object_3d_box_spec(
    label: str, cat: str, state: str, persistence: str
) -> Tuple[float, float, float, float, Tuple[float, float, float], float, float]:
    """Return (sx, sy, sz, cz, rgb, fill_alpha, line_width) for 3D map bounding boxes."""
    l = (label or "").strip().lower()
    if cat == "door":
        rgb = (0.15, 0.95, 0.40) if state == "open" else (1.0, 0.48, 0.14)
        return 0.16, 0.90, 1.95, 0.975, rgb, 0.26, 0.032
    if persistence == "temporary":
        if "chair" in l or "stool" in l:
            return 0.55, 0.55, 0.82, 0.41, (1.0, 0.82, 0.18), 0.16, 0.022
        return 0.38, 0.38, 0.55, 0.275, (1.0, 0.82, 0.18), 0.16, 0.020
    if cat == "display":
        return 0.12, 0.90, 0.55, 1.05, (0.78, 0.42, 1.0), 0.28, 0.028
    if "sofa" in l or "couch" in l:
        return 1.50, 0.80, 0.80, 0.40, (0.15, 0.92, 0.75), 0.28, 0.032
    if "cabinet" in l or "shelf" in l:
        return 0.75, 0.48, 1.15, 0.575, (0.35, 0.65, 1.0), 0.28, 0.030
    if cat == "surface":  # table, desk, counter (constant)
        return 1.10, 0.70, 0.75, 0.375, (0.15, 0.85, 1.0), 0.28, 0.032
    return 0.42, 0.42, 0.48, 0.24, (0.25, 0.88, 0.78), 0.24, 0.026


def render_soma_hud_bgr(
    jpeg_bytes: bytes,
    imu: IMUStatus,
    geo: GeoStatus,
    dec: Optional[CognitiveDecision],
    vlm_parsed: Optional[Dict[str, Any]],
    latency_ms: float,
    model_name: str,
    inferring: bool,
) -> Optional[np.ndarray]:
    """Render live VERI-SOMA telemetry, Qwen3-VL 2D boxes, irregular floor Path, and VLM caption onto camera HUD."""
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    vis = bgr.copy()

    # Draw semi-transparent top and bottom HUD banners
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (18, 24, 36), -1)
    cv2.rectangle(overlay, (0, h - 38), (w, h), (18, 24, 36), -1)
    cv2.addWeighted(overlay, 0.75, vis, 0.25, 0, vis)

    act = dec.action if dec else "INITIALIZING"
    risk = dec.risk_prob if dec else 0.0
    dis = dec.disagreement if dec else 0.0
    act_color = (80, 230, 120) if risk < 0.35 else ((40, 190, 255) if risk < 0.65 else (70, 70, 255))

    lat_tag = "warming up..." if (inferring and latency_ms <= 0.0) else (f"{latency_ms:.0f}ms*" if inferring else f"{latency_ms:.0f}ms")
    line1 = f"VERI-SOMA [{model_name} | {lat_tag}]  Action: {act}  Risk: {risk*100:.0f}%  D: {dis:.2f}"
    front_m = geo.sectors_m.get("front")
    f_str = "inf" if front_m is None else f"{front_m:.2f}m"
    line2 = (
        f"Pose({geo.frame}): ({geo.x:+.2f},{geo.y:+.2f}) | "
        f"IMU: {imu.posture_state} (tilt {imu.tilt_deg:.1f}d, gz {imu.gyro_z_rps:+.2f}) | LiDAR F: {f_str}"
    )
    cv2.putText(vis, line1, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, act_color, 1, cv2.LINE_AA)
    cv2.putText(vis, line2, (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 225, 240), 1, cv2.LINE_AA)

    if vlm_parsed:
        # Render CPU-GrabCut refined irregular floor Path polygon (preserving interior obstacle holes)
        floor_path = vlm_parsed.get("floor_path")
        if isinstance(floor_path, dict) and floor_path.get("polygon_normalized"):
            poly_norm = floor_path.get("polygon_normalized") or []
            if len(poly_norm) >= 3:
                path_mask = np.zeros((h, w), dtype=np.uint8)
                ext_pts = np.array(
                    [[int(round(float(px) * w)), int(round(float(py) * h))] for px, py in poly_norm],
                    dtype=np.int32,
                )
                cv2.fillPoly(path_mask, [ext_pts], 255)
                for hole in floor_path.get("polygon_holes_normalized") or []:
                    if len(hole) >= 3:
                        hole_pts = np.array(
                            [[int(round(float(px) * w)), int(round(float(py) * h))] for px, py in hole],
                            dtype=np.int32,
                        )
                        cv2.fillPoly(path_mask, [hole_pts], 0)
                cyan_layer = np.zeros_like(vis)
                cyan_layer[:, :] = (212, 182, 6)  # BGR translucent cyan (#06b6d4)
                active = path_mask > 0
                vis[active] = cv2.addWeighted(vis, 0.68, cyan_layer, 0.32, 0)[active]

        # Draw bounding boxes around detected objects (tables, doors, chairs, etc.) — skip people!
        cy_mid = int(h * 0.52)
        for obj in (vlm_parsed.get("objects") or [])[:8]:
            raw_lbl = str(obj.get("label", "obj"))
            st = str(obj.get("state", "") or "").strip().lower()
            cat = classify_object_category(raw_lbl)
            if cat == "person":
                continue
            pers = classify_object_persistence(raw_lbl)
            st_tag = f"[{st.upper()}]" if st and st != "none" else ("[TEMP]" if pers == "temporary" else "")
            if cat == "door":
                col = (94, 197, 34) if st == "open" else (45, 145, 255)
            elif pers == "temporary":
                col = (45, 210, 255)  # Amber-yellow for temporary chairs/movable items
            elif cat == "display":
                col = (255, 140, 200)
            elif cat == "surface":
                col = (255, 215, 40)  # Cyan for constant tables/desks
            else:
                col = (180, 235, 80)
            lbl = f"{raw_lbl}{st_tag} (~{float(obj.get('approx_dist_m', 0) or 0):.1f}m)"
            x1, y1, x2, y2 = _estimate_2d_object_box(obj, cat, w, h)
            if pers == "temporary":
                _draw_dashed_rect(vis, (x1, y1), (x2, y2), col, thickness=2, dash=8)
            else:
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ty = max(68, y1 - 4)
            cv2.rectangle(vis, (x1, ty - th - 4), (min(w - 2, x1 + tw + 6), ty + 2), (18, 24, 36), -1)
            cv2.putText(vis, lbl, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

        for hz in (vlm_parsed.get("hazards") or [])[:4]:
            xc = int(max(24, min(w - 24, float(hz.get("x_norm", 0.5)) * w)))
            hlbl = f"! {hz.get('type', 'hazard')} ({float(hz.get('approx_dist_m', 0) or 0):.1f}m)"
            cv2.rectangle(vis, (xc - 28, cy_mid + 12), (xc + 28, cy_mid + 48), (60, 60, 255), 2)
            cv2.putText(vis, hlbl, (max(6, xc - 55), cy_mid + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 80, 255), 2, cv2.LINE_AA)

    summary = (
        str(vlm_parsed.get("scene_summary") or vlm_parsed.get("answer") or "")
        if vlm_parsed
        else ("Running initial VLM inference (cold-loading model into Orin GPU)..." if inferring else "Waiting for camera keyframe...")
    )
    cv2.putText(vis, summary[:92], (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 248, 255), 1, cv2.LINE_AA)
    return vis


class Go2SomaVLMNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("go2_vlm_node")
        self.args = args
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        map_yaml = (REPO_ROOT / args.map_yaml) if args.map_yaml and not Path(args.map_yaml).is_absolute() else (Path(args.map_yaml) if args.map_yaml else None)
        if map_yaml and not map_yaml.exists():
            map_yaml = None
        sem_yaml = (REPO_ROOT / args.semantic_yaml) if not Path(args.semantic_yaml).is_absolute() else Path(args.semantic_yaml)
        st_yaml = (REPO_ROOT / args.stations_yaml) if not Path(args.stations_yaml).is_absolute() else Path(args.stations_yaml)
        if args.reset_map and sem_yaml.exists():
            sem_yaml.unlink()
            self.get_logger().info(f"Cleared previous semantic map at {sem_yaml} (--reset-map).")

        self.map_yaml = map_yaml
        self.sem_map = SemanticMapStore(
            semantic_yaml_path=sem_yaml,
            stations_yaml_path=st_yaml,
            map_yaml_path=map_yaml,
            min_confirm_observations=args.min_confirm_obs,
            temp_ttl_sec=args.temp_ttl_sec,
        )
        self._published_lm_ids: set = set()
        self._published_person_ids: set = set()
        self._vlm_call_count: int = 0
        self.imu_mon = IMUStabilityMonitor()
        self.geo_mon = GeometricUncertaintyMonitor()
        self.kf_gate = IMUKeyframeGate(
            min_dist_m=args.keyframe_dist,
            min_yaw_rad=math.radians(args.keyframe_yaw_deg),
            periodic_refresh_sec=args.periodic_sec,
        )
        self.cog_engine = SomaCognitiveEngine(
            cogfuse_ckpt=Path(args.cogfuse_ckpt) if args.cogfuse_ckpt else None,
            policy_ckpt=Path(args.policy_ckpt) if args.policy_ckpt else None,
            device=args.device,
        )
        self.vlm_client = create_vlm_client(
            VLMConfig(
                backend=args.backend,
                model=args.model,
                base_url=args.url,
                api_key=args.api_key,
                timeout_sec=args.timeout_sec,
                max_image_width=args.max_image_width,
                qwen3_profile=args.qwen3_profile,
            )
        )
        self.static_gate = StaticInferenceGate() if args.static_gate else None

        # Latest sensor & cognitive state
        self._latest_jpeg: Optional[bytes] = None
        self._logged_first_frame = False
        self._start_mono = time.monotonic()
        self._last_wait_log_mono = 0.0
        self._latest_odom_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._actual_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._cmd_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._amcl_cov: Optional[Dict[str, float]] = None
        self._scan_msg: Optional[LaserScan] = None
        self._aruco_ids: List[int] = []
        self._last_vlm_parsed: Optional[Dict[str, Any]] = None
        self._last_vlm_latency_ms: float = 0.0
        self._latencies_ms: List[float] = []
        self._last_vlm_mono: float = 0.0
        self._last_vlm_xy: Optional[Tuple[float, float]] = None
        self._last_decision: Optional[CognitiveDecision] = None
        self._last_geo: GeoStatus = GeoStatus()
        self._inferring = False
        self._last_slip_stamp_mono: float = 0.0
        self._last_pathway_mono: float = 0.0
        self._last_pathway_save_mono: float = 0.0

        # Async VLM request slot & Human Oversight state
        self._pending_task: Optional[Tuple[str, bool]] = None
        self._vlm_wake = threading.Event()
        self._pending_card: Optional[Dict[str, Any]] = None
        self._human_escalations_count = 0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self._cb_sensors = MutuallyExclusiveCallbackGroup()
        self._cb_timers = MutuallyExclusiveCallbackGroup()

        self.create_subscription(CompressedImage, "/go2/camera/image_raw/compressed", self._on_cam_comp, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(CompressedImage, "/go2/camera/aruco_image/compressed", self._on_cam_fallback, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(Imu, "/go2/imu", self._on_imu, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(Odometry, "/go2/odom", self._on_odom, 10, callback_group=self._cb_sensors)
        self.create_subscription(TwistStamped, "/go2/cmd_vel_applied", self._on_cmd_applied, 10, callback_group=self._cb_sensors)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl, 10, callback_group=self._cb_sensors)
        self.create_subscription(String, "/go2/aruco_detections", self._on_aruco, 10, callback_group=self._cb_sensors)
        self.create_subscription(String, "/go2/vlm/command", self._on_vlm_command, 10, callback_group=self._cb_timers)
        self.create_subscription(String, "/go2/vlm/human_response", self._on_human_response, 10, callback_group=self._cb_timers)

        self.pub_scene = self.create_publisher(String, "/go2/vlm/scene", 10)
        self.pub_status = self.create_publisher(String, "/go2/vlm/status", 10)
        self.pub_card = self.create_publisher(String, "/go2/vlm/situation_card", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/go2/vlm/markers", 10)
        self.pub_aruco_markers_mirror = self.create_publisher(MarkerArray, "/go2/aruco_markers", 10)
        self.pub_hud_img = self.create_publisher(CompressedImage, "/go2/vlm/annotated_image/compressed", sensor_qos)
        self.pub_goal = self.create_publisher(PoseStamped, "/goal_pose", 10)

        self._check_backend_ready()
        self.create_timer(0.25, self._cognitive_tick_cb, callback_group=self._cb_timers)  # 4 Hz cognitive fusion + HUD loop
        self.create_timer(1.0, self._publish_markers_cb, callback_group=self._cb_timers)

        self._worker = threading.Thread(target=self._vlm_worker_loop, daemon=True)
        self._worker.start()
        self.get_logger().info(
            f"VERI-SOMA node active (mode={args.mode}, backend={args.backend}, model={args.model}, "
            f"periodic={args.periodic_sec:.0f}s, timeout={args.timeout_sec:.0f}s, "
            f"landmarks={len(self.sem_map.landmarks)}, hazards={len(self.sem_map.hazard_zones)})."
        )

    def _check_backend_ready(self) -> None:
        if self.args.backend == "llama_cpp":
            try:
                r = requests.get(self.args.url.rstrip("/") + "/health", timeout=3.0)
                r.raise_for_status()
                self.get_logger().info(
                    f"CUDA llama-server reachable at {self.args.url} — using Qwen3-VL '{self.args.model}' "
                    f"(profile={self.args.qwen3_profile})."
                )
            except Exception as exc:
                self.get_logger().warning(
                    f"Could not reach llama-server at {self.args.url} ({exc}). "
                    "Start Qwen3-VL server (e.g. live_vlm/run_qwen3_compact.sh or runtime/llama_cpp_48ac7369/bin/llama-server)."
                )
            return

        if self.args.backend != "ollama":
            return
        is_local = any(h in self.args.url for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        try:
            r = requests.get(self.args.url.rstrip("/") + "/api/tags", timeout=3.0)
            r.raise_for_status()
            models = r.json().get("models") or []
            names = [str(m.get("name", "")) for m in models]
            sizes_gb = {str(m.get("name", "")): float(m.get("size", 0) or 0) / (1024.0 ** 3) for m in models}

            matched = next((n for n in names if self.args.model == n or n.startswith(self.args.model + ":")), None)
            if matched is None:
                # Prefer Qwen3-VL small VLMs (<= 4.2 GB) first on local Jetson Orin so we never exhaust 16GB RAM!
                vlm_cands = sorted(
                    [n for n in names if any(k in n.lower() for k in ("qwen3", "moondream", "vl", "llava", "gemma3", "smolvlm"))],
                    key=lambda n: (0 if "qwen3" in n.lower() else 1, sizes_gb.get(n, 9.9)),
                )
                small_cands = [n for n in vlm_cands if sizes_gb.get(n, 0.0) <= 4.2 or not is_local]
                if small_cands:
                    fallback = small_cands[0]
                    self.get_logger().warning(
                        f"Model '{self.args.model}' not installed -> auto-selecting small VLM '{fallback}' ({sizes_gb.get(fallback, 0):.1f} GB)."
                    )
                    self.args.model = fallback
                    self.vlm_client.config.model = fallback
                    matched = fallback
                elif vlm_cands:
                    matched = vlm_cands[0]

            if matched and is_local and not self.args.allow_large_model and sizes_gb.get(matched, 0.0) > 4.5:
                sz = sizes_gb[matched]
                # Immediately unload oversized 7B+ model from Ollama RAM so SLAM/Nav2 never swaps!
                try:
                    requests.post(
                        self.args.url.rstrip("/") + "/api/generate",
                        json={"model": matched, "keep_alive": 0},
                        timeout=3.0,
                    )
                except Exception:
                    pass
                self.get_logger().error(
                    f"Model '{matched}' is {sz:.1f} GB (7B+) — too large for 16GB Jetson Orin alongside SLAM/Nav2 "
                    "(causes swap thrashing & 90s timeouts)! Unloaded it from RAM and switched to safe preview mode.\n"
                    "  -> Install Qwen3-VL-2B on Orin:   ollama pull qwen3-vl:2b  (or run CUDA llama.cpp --backend llama_cpp)\n"
                    "  -> OR offload to your GPU PC:     ./scripts/launch_go2_vlm.sh --url http://<GPU_PC_IP>:11434 --model qwen3-vl:4b"
                )
                self.vlm_client = create_vlm_client(VLMConfig(backend="mock", model=f"ram-guard({matched}->qwen3-vl:2b)"))
                self.args.model = "pull-qwen3-vl-2b"
                return

            if matched:
                self.args.model = matched
                self.vlm_client.config.model = matched
                self.get_logger().info(
                    f"Ollama reachable at {self.args.url} — using '{matched}' ({sizes_gb.get(matched, 0):.1f} GB)."
                )
            else:
                self.get_logger().warning(
                    f"No small VLM found in Ollama {names}! Run: ollama pull qwen3-vl:2b (or use --backend llama_cpp with Qwen3VL-2B-Instruct-Q8_0.gguf)"
                )
        except Exception as exc:
            self.get_logger().warning(
                f"Could not reach Ollama at {self.args.url} ({exc}). Ensure 'ollama serve' or CUDA 'llama-server' (--backend llama_cpp) is running."
            )

    def _on_cam_comp(self, msg: CompressedImage) -> None:
        if msg.data:
            with self._lock:
                self._latest_jpeg = bytes(msg.data)

    def _on_cam_fallback(self, msg: CompressedImage) -> None:
        if msg.data:
            with self._lock:
                if self._latest_jpeg is None:
                    self._latest_jpeg = bytes(msg.data)

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        _, _, yaw = quaternion_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        tw = msg.twist.twist
        with self._lock:
            self._latest_odom_pose = (float(p.x), float(p.y), yaw)
            self._actual_vel = (float(tw.linear.x), float(tw.linear.y), float(tw.angular.z))

    def _on_cmd_applied(self, msg: TwistStamped) -> None:
        tw = msg.twist
        with self._lock:
            self._cmd_vel = (float(tw.linear.x), float(tw.linear.y), float(tw.angular.z))

    def _on_imu(self, msg: Imu) -> None:
        q = msg.orientation
        r, p, y = quaternion_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        av = msg.angular_velocity
        la = msg.linear_acceleration
        with self._lock:
            cmd_v = self._cmd_vel
            act_v = self._actual_vel
            self.imu_mon.update((r, p, y), (float(av.x), float(av.y), float(av.z)), (float(la.x), float(la.y), float(la.z)), cmd_v, act_v)

    def _on_scan(self, msg: LaserScan) -> None:
        with self._lock:
            self._scan_msg = msg

    def _on_amcl(self, msg: PoseWithCovarianceStamped) -> None:
        c = msg.pose.covariance
        with self._lock:
            self._amcl_cov = {"xx": float(c[0]), "yy": float(c[7]), "yaw": float(c[35])}

    def _on_aruco(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            ids = [int(d["id"]) for d in (data.get("detections") or []) if "id" in d]
            with self._lock:
                self._aruco_ids = ids
        except Exception:
            pass

    def _lookup_pose(self) -> Tuple[str, float, float, float]:
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", RclTime(), timeout=Duration(seconds=0.02))
            tr = tf.transform.translation
            rot = tf.transform.rotation
            _, _, yaw = quaternion_to_rpy(rot.x, rot.y, rot.z, rot.w)
            return "map", float(tr.x), float(tr.y), yaw
        except Exception:
            with self._lock:
                ox, oy, oyaw = self._latest_odom_pose
            return "odom", ox, oy, oyaw

    def _on_vlm_command(self, msg: String) -> None:
        raw = (msg.data or "").strip()
        if not raw:
            return
        instr = raw
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                instr = str(obj.get("command") or obj.get("query") or raw)
        except json.JSONDecodeError:
            pass

        with self._lock:
            self._pending_task = (instr, True)
        self._vlm_wake.set()
        self._publish_status("queued_command", f"Queued operator request: {instr}", log=True)

    def _on_human_response(self, msg: String) -> None:
        try:
            resp = json.loads(msg.data)
        except json.JSONDecodeError:
            resp = {"decision": msg.data.strip().lower()}

        decision = str(resp.get("decision", "")).strip().lower()
        note = str(resp.get("note", ""))
        with self._lock:
            card = self._pending_card
            self._pending_card = None

        if card is None:
            self._publish_status("idle", f"Received human response '{decision}' (no pending Situation Card).", log=True)
            return

        pose_xy = (float(card["pose"]["x"]), float(card["pose"]["y"]))
        if decision in ("mark_hazard", "hazard", "h"):
            hz = self.sem_map.upsert_hazard_zone(
                hazard_type=str(card.get("suggested_hazard_type", "verified_hazard")),
                center_xy=tuple(card.get("hazard_xy") or pose_xy),
                severity=0.90,
                source="human_confirmed",
                disagreement_score=float(card.get("disagreement", 0.8)),
                verified_by_human=True,
                note=note or "Confirmed by human operator",
            )
            self.sem_map.save()
            self._publish_status("hazard_recorded", f"Operator confirmed hazard #{hz['id']} at {hz['center_xy']}.", log=True)
        elif decision in ("override_safe", "override", "o"):
            removed = self.sem_map.clear_hazards_near(tuple(card.get("hazard_xy") or pose_xy))
            self.sem_map.save()
            if card.get("blocked_goal"):
                g = card["blocked_goal"]
                self._dispatch_goal_pose(float(g["x"]), float(g["y"]), float(g["yaw"]), g.get("label", "goal"))
            self._publish_status("override_resumed", f"Operator marked area safe (cleared {removed} hazard(s)).", log=True)
        elif decision in ("approve", "a"):
            if card.get("blocked_goal"):
                g = card["blocked_goal"]
                self._dispatch_goal_pose(float(g["x"]), float(g["y"]), float(g["yaw"]), g.get("label", "goal"))
            self._publish_status("approved", "Operator approved proposed action.", log=True)
        else:
            self._publish_status("held", f"Operator held execution (decision='{decision}').", log=True)

    def _cognitive_tick_cb(self) -> None:
        frame, rx, ry, ryaw = self._lookup_pose()
        with self._lock:
            imu: IMUStatus = self.imu_mon.latest
            imu_vec10 = self.imu_mon.history[-1].copy() if self.imu_mon.history else None
            scan_msg = self._scan_msg
            amcl_cov = dict(self._amcl_cov) if self._amcl_cov else None
            vlm_parsed = self._last_vlm_parsed
            last_vlm_mono = self._last_vlm_mono
            last_vlm_xy = self._last_vlm_xy
            jpeg = self._latest_jpeg
            inferring = self._inferring
            lat_ms = self._last_vlm_latency_ms

        now_m = time.monotonic()
        if jpeg is None:
            if (now_m - self._start_mono) >= 4.0 and (now_m - self._last_wait_log_mono) >= 6.0:
                self._last_wait_log_mono = now_m
                self.get_logger().warning(
                    "Waiting for camera frames on /go2/camera/image_raw/compressed — ensure go2_rviz_bridge.py is running."
                )
            return

        ranges = scan_msg.ranges if scan_msg else []
        ang_min = float(scan_msg.angle_min) if scan_msg else -math.pi
        ang_inc = float(scan_msg.angle_increment) if scan_msg else (2.0 * math.pi) / 360.0
        geo: GeoStatus = self.geo_mon.update(frame, (rx, ry, ryaw), ranges, angle_min=ang_min, angle_inc=ang_inc, amcl_cov=amcl_cov)

        if not self._logged_first_frame:
            self._logged_first_frame = True
            self.get_logger().info(
                f"Sensors live: pose_frame='{frame}' ({rx:+.2f}, {ry:+.2f}), "
                f"imu={imu.posture_state} (tilt={imu.tilt_deg:.1f} deg), lidar_front={geo.sectors_m.get('front')}m."
            )

        dt_vlm = (now_m - last_vlm_mono) if last_vlm_mono > 0 else 30.0
        dist_vlm = math.hypot(rx - last_vlm_xy[0], ry - last_vlm_xy[1]) if last_vlm_xy else 9.9
        budget_frac = min(1.0, self._human_escalations_count / 10.0)

        dec = self.cog_engine.step(imu, imu_vec10, geo, vlm_parsed, dt_vlm, dist_vlm, budget_frac)
        with self._lock:
            self._last_decision = dec
            self._last_geo = geo

        # Publish annotated VERI-SOMA HUD video stream whenever Foxglove/RViz subscribes
        if self.pub_hud_img.get_subscription_count() > 0:
            hud_bgr = render_soma_hud_bgr(jpeg, imu, geo, dec, vlm_parsed, lat_ms, self.args.model, inferring)
            if hud_bgr is not None:
                self.pub_hud_img.publish(numpy_bgr_to_compressed_image(hud_bgr, self.get_clock().now().to_msg(), "front_camera"))

        # Body-to-mind loop: stamp felt IMU slip onto the shared map automatically
        if imu.slip_detected and frame == "map" and (now_m - self._last_slip_stamp_mono) > 6.0:
            self._last_slip_stamp_mono = now_m
            hz = self.sem_map.upsert_hazard_zone(
                hazard_type="slippery_floor",
                center_xy=(rx, ry),
                radius_m=0.55,
                severity=min(0.95, 0.55 + imu.slip_lin_mps),
                source="imu_felt",
                disagreement_score=dec.disagreement,
                note=f"IMU slip={imu.slip_lin_mps:.2f}m/s, tilt={imu.tilt_deg:.1f}deg",
            )
            self.sem_map.save()
            self.get_logger().warning(f"Stamped IMU-felt slippery_floor hazard #{hz['id']} at ({rx:.2f}, {ry:.2f})!")

        # Geometric hallway/aisle detector: automatically mark straight office pathways from 2D LiDAR
        if (
            ranges
            and (frame == "map" or self.args.mode == "map")
            and not imu.blur_gate_blocked
            and imu.posture_state == "level"
            and (now_m - self._last_pathway_mono) >= 1.5
        ):
            self._last_pathway_mono = now_m
            pw_det = detect_straight_pathway_from_scan(ranges, (rx, ry, ryaw), angle_min=ang_min, angle_inc=ang_inc)
            if pw_det is not None:
                with self._lock:
                    prev_count = len(self.sem_map.pathways)
                    pw_entry = self.sem_map.upsert_pathway(
                        start_xy=tuple(pw_det["start_xy"]),
                        end_xy=tuple(pw_det["end_xy"]),
                        yaw_rad=float(pw_det["yaw_rad"]),
                        length_m=float(pw_det["length_m"]),
                        width_m=float(pw_det["width_m"]),
                    )
                    is_new_pw = len(self.sem_map.pathways) > prev_count
                    if is_new_pw or (now_m - self._last_pathway_save_mono) >= 12.0:
                        self._last_pathway_save_mono = now_m
                        self.sem_map.save()
                if is_new_pw:
                    self.get_logger().info(
                        f"[PATHWAY] Marked straight office pathway #{pw_entry['id']} "
                        f"({pw_entry['length_m']:.1f}m x {pw_entry['width_m']:.1f}m) "
                        f"{pw_entry['start_xy']} -> {pw_entry['end_xy']}."
                    )

        # Trigger VLM worker (commit keyframe gate only AFTER inference succeeds so cold-start timeouts retry!)
        if not inferring and self._pending_task is None:
            want_passive = (self.args.mode == "map") and self.kf_gate.should_trigger((rx, ry, ryaw), imu, now_m, commit=False)
            want_verify = (dec.action == "WAKE_VLM_VERIFY") and (dt_vlm >= 4.0) and not imu.blur_gate_blocked
            if want_passive or want_verify:
                with self._lock:
                    self._pending_task = ("Tag salient landmarks and check for LiDAR-invisible hazards.", False)
                self._vlm_wake.set()

        if dec.action == "ESCALATE_TO_HUMAN":
            self._maybe_emit_situation_card(geo, imu, dec, blocked_goal=None)

    def _vlm_worker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._vlm_wake.wait(timeout=0.5)
            self._vlm_wake.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                task = self._pending_task
                self._pending_task = None
                jpeg = self._latest_jpeg
                imu = self.imu_mon.latest
                scan_msg = self._scan_msg
                amcl_cov = dict(self._amcl_cov) if self._amcl_cov else None
                aruco_ids = list(self._aruco_ids)
                if task is not None:
                    self._inferring = True

            if task is None:
                continue

            try:
                instruction, is_user_cmd = task
                frame, rx, ry, ryaw = self._lookup_pose()
                ranges = list(scan_msg.ranges) if scan_msg else []
                ang_min = float(scan_msg.angle_min) if scan_msg else -math.pi
                ang_inc = float(scan_msg.angle_increment) if scan_msg else (2.0 * math.pi) / 360.0
                geo = self.geo_mon.update(frame, (rx, ry, ryaw), ranges, angle_min=ang_min, angle_inc=ang_inc, amcl_cov=amcl_cov)

                if not is_user_cmd and self.static_gate is not None and jpeg is not None:
                    cur_thumb, change = self.static_gate.inspect(jpeg)
                    if change.get("skip") and self._last_vlm_parsed is not None:
                        self._publish_status("idle", "Scene unchanged (static gate) — retaining Qwen3-VL analysis.")
                        continue
                else:
                    cur_thumb = None

                prompt = build_multimodal_prompt_context(
                    imu=imu,
                    geo=geo,
                    known_landmarks=self.sem_map.landmarks,
                    aruco_ids=aruco_ids,
                    user_instruction=instruction,
                )
                self._publish_status("inferring", f"Querying {self.args.backend}:{self.args.model}...", log=(self._last_vlm_mono == 0.0 or is_user_cmd))
                resp = self.vlm_client.query(jpeg, SOMA_SYSTEM_PROMPT, prompt, expect_json=True)
                if not resp.ok:
                    if is_user_cmd:
                        self._try_execute_nav_query(instruction, geo, imu, None)
                    self.get_logger().warning(f"VLM inference failed after {resp.latency_ms:.0f}ms: {resp.error}")
                    self._publish_status("vlm_error", f"VLM call failed ({resp.error})")
                    time.sleep(2.0)
                    continue

                if cur_thumb is not None and self.static_gate is not None:
                    self.static_gate.accepted(cur_thumb)

                parsed = dict(resp.parsed)
                raw_objs = parsed.get("objects") or []
                verified_objs = verify_and_filter_vlm_objects(
                    raw_objs,
                    ranges,
                    angle_min=ang_min,
                    angle_inc=ang_inc,
                )
                rejected_n = max(0, len(raw_objs) - len(verified_objs))
                parsed["objects"] = verified_objs

                now_m = time.monotonic()
                self.kf_gate.commit((rx, ry, ryaw), now_m)
                with self._lock:
                    self._last_vlm_parsed = parsed
                    self._last_vlm_latency_ms = resp.latency_ms
                    self._latencies_ms.append(resp.latency_ms)
                    if len(self._latencies_ms) > 50:
                        self._latencies_ms = self._latencies_ms[-50:]
                    avg_lat_ms = float(np.mean(self._latencies_ms))
                    self._vlm_call_count += 1
                    call_num = self._vlm_call_count
                    self._last_vlm_mono = now_m
                    self._last_vlm_xy = (rx, ry)

                map_changed = False
                projected_objs = []
                pending_tags = []
                close_person_m: Optional[float] = None
                if not imu.blur_gate_blocked:
                    for obj in verified_objs:
                        lbl = str(obj.get("label", "")).strip().lower()
                        if not lbl:
                            continue
                        x_n = float(obj.get("x_norm", 0.5) or 0.5)
                        ap_d = obj.get("approx_dist_m")
                        cat = classify_object_category(lbl)
                        raw_state = str(obj.get("state", "") or "").strip().lower()
                        if cat == "door":
                            obj_state = resolve_door_open_state(lbl, raw_state, x_n, ap_d, ranges, angle_min=ang_min, angle_inc=ang_inc)
                        elif cat == "person":
                            obj_state = raw_state if raw_state in ("standing", "sitting", "walking") else "standing"
                        elif cat == "display" and raw_state in ("on", "off"):
                            obj_state = raw_state
                        else:
                            obj_state = ""

                        # Open doors have LiDAR beams shooting past the doorway into the next room; use VLM doorframe dist for open doors
                        prefer_lidar = not (cat == "door" and obj_state == "open") and ("glass" not in lbl)
                        mx, my, dm, dsrc = project_vlm_object_to_map(
                            x_n,
                            ap_d,
                            (rx, ry, ryaw),
                            ranges,
                            angle_min=ang_min,
                            angle_inc=ang_inc,
                            prefer_lidar=prefer_lidar,
                        )
                        if cat == "person" and (close_person_m is None or dm < close_person_m):
                            close_person_m = dm

                        is_pending = False
                        if frame == "map" or self.args.mode == "map":
                            with self._lock:
                                entry = self.sem_map.upsert_landmark(
                                    label=lbl,
                                    obj_xy=(mx, my),
                                    robot_xy=(rx, ry),
                                    confidence=float(obj.get("confidence", parsed.get("confidence", 0.82)) or 0.82),
                                    state=obj_state,
                                    notes=str(obj.get("notes", "")),
                                    dist_source=dsrc,
                                )
                            is_pending = bool(entry.get("pending_confirmation"))
                            if is_pending:
                                pending_tags.append(
                                    f"{lbl}[{entry.get('observations', 1)}/{self.args.min_confirm_obs}?]@({mx:+.2f},{my:+.2f})"
                                )
                            else:
                                if entry.get("state_change"):
                                    self.get_logger().warning(
                                        f"[DOOR/STATE CHANGE] {lbl} #{entry['id']} at ({mx:+.2f}, {my:+.2f}) changed {entry['state_change']}!"
                                    )
                                map_changed = True

                        if not is_pending:
                            projected_objs.append({
                                "label": lbl,
                                "category": cat,
                                "persistence": classify_object_persistence(lbl),
                                "state": obj_state,
                                "x_norm": x_n,
                                "approx_dist_m": dm,
                                "bbox_1000": obj.get("bbox_1000"),
                                "map_xy": [mx, my],
                                "dist_m": dm,
                                "source": dsrc,
                            })

                    for hz in parsed.get("hazards") or []:
                        htype = str(hz.get("type", "") or "").strip().lower()
                        if htype not in VALID_HAZARD_TYPES:
                            continue
                        mx, my, dm, _ = project_vlm_object_to_map(
                            float(hz.get("x_norm", 0.5)),
                            hz.get("approx_dist_m"),
                            (rx, ry, ryaw),
                            ranges,
                            angle_min=ang_min,
                            angle_inc=ang_inc,
                            prefer_lidar=False,
                        )
                        with self._lock:
                            self.sem_map.upsert_hazard_zone(
                                hazard_type=htype,
                                center_xy=(mx, my),
                                severity=float(hz.get("confidence", 0.8) or 0.8),
                                source="vlm_detected",
                                note=f"VLM detected at ~{dm:.1f}m",
                            )
                        map_changed = True

                if map_changed:
                    with self._lock:
                        self.sem_map.save()

                dec = self.cog_engine.step(imu, None, geo, parsed, 0.0, 0.0)
                if close_person_m is not None and close_person_m < 1.8 and dec.action == "CONTINUE_AUTONOMOUS":
                    dec.action = "SLOW_CAUTIOUS"

                room_type = str(parsed.get("room_type", "unknown") or "unknown")
                scene_payload = {
                    "timestamp": round(time.time(), 3),
                    "latency_ms": resp.latency_ms,
                    "avg_latency_ms": round(avg_lat_ms, 1),
                    "model": resp.model,
                    "room_type": room_type,
                    "pose": {"frame": frame, "x": geo.x, "y": geo.y, "yaw": geo.yaw},
                    "uncertainty": {"u_imu": dec.u_imu, "u_geo": dec.u_geo, "u_sem": dec.u_sem},
                    "disagreement": dec.disagreement,
                    "conflict_type": dec.conflict_type,
                    "modality_weights": {"imu": dec.modality_weights[0], "lidar": dec.modality_weights[1], "vlm": dec.modality_weights[2]},
                    "risk_prob": dec.risk_prob,
                    "cognitive_action": dec.action,
                    "scene_summary": parsed.get("scene_summary", ""),
                    "answer": parsed.get("answer", ""),
                    "projected_objects": projected_objs,
                    "pathways": self.sem_map.pathways,
                    "room_zones": self.sem_map.room_zones,
                    "hazards": parsed.get("hazards") or [],
                }
                s_msg = String()
                s_msg.data = json.dumps(scene_payload)
                self.pub_scene.publish(s_msg)

                pos_tags = [
                    f"{o['label']}{('[' + o['state'] + ']') if o['state'] else ''}@({o['map_xy'][0]:+.2f},{o['map_xy'][1]:+.2f})"
                    for o in projected_objs
                ]
                filt_note = f" | hold={pending_tags}" if pending_tags else ""
                if rejected_n > 0:
                    filt_note += f" | lidar_rejected={rejected_n}"
                self.get_logger().info(
                    f"[VLM #{call_num:03d} | {resp.latency_ms:.0f}ms (avg {avg_lat_ms:.0f}ms)] "
                    f"room={room_type} | action={dec.action} | confirmed={pos_tags}{filt_note} | "
                    f"summary='{parsed.get('scene_summary', '')}'"
                )

                if is_user_cmd:
                    self._handle_user_action(instruction, parsed, geo, imu, dec)
                else:
                    self._publish_status("idle", str(parsed.get("scene_summary") or "Scene updated."))
            finally:
                with self._lock:
                    self._inferring = False

    def _handle_user_action(
        self,
        instruction: str,
        parsed: Dict[str, Any],
        geo: GeoStatus,
        imu: IMUStatus,
        dec,
    ) -> None:
        vlm_action = str(parsed.get("action", "none")).lower()
        target = parsed.get("target_label")
        answer = str(parsed.get("answer") or parsed.get("scene_summary") or "")

        if vlm_action == "ask_human" or dec.action == "ESCALATE_TO_HUMAN":
            self._maybe_emit_situation_card(geo, imu, dec, blocked_goal=None, force=True, extra_note=answer)
            self._publish_status("awaiting_human", f"Escalated to human operator: {answer}", log=True)
            return

        if vlm_action == "navigate_landmark" or any(k in instruction.lower() for k in ("go to", "navigate", "visit", "move to")):
            query = str(target or instruction)
            for prefix in ("go to the ", "go to ", "navigate to the ", "navigate to ", "move to "):
                if query.lower().startswith(prefix):
                    query = query[len(prefix) :].strip()
            self._try_execute_nav_query(query, geo, imu, dec, answer_hint=answer)
            return

        if vlm_action == "navigate_relative":
            rel = parsed.get("relative_goal_m") or {}
            dx = float(rel.get("dx", 0.0) or 0.0)
            dy = float(rel.get("dy", 0.0) or 0.0)
            dyaw = math.radians(float(rel.get("dyaw_deg", 0.0) or 0.0))
            c, s = math.cos(geo.yaw), math.sin(geo.yaw)
            gx = geo.x + c * dx - s * dy
            gy = geo.y + s * dx + c * dy
            gyaw = math.atan2(math.sin(geo.yaw + dyaw), math.cos(geo.yaw + dyaw))
            sx, sy, syaw, _ = resolve_safe_station_goal(gx, gy, gyaw, self.map_yaml)
            self._dispatch_or_escalate_goal({"label": "relative_vlm_goal", "x": sx, "y": sy, "yaw": syaw}, geo, imu, dec)
            return

        self._publish_status("answered", answer, log=True)

    def _try_execute_nav_query(self, query: str, geo: GeoStatus, imu: IMUStatus, dec, answer_hint: str = "") -> None:
        goal = self.sem_map.find_goal(query)
        if goal is None:
            self._publish_status("goal_not_found", f"Unknown landmark '{query}'. {answer_hint}".strip(), log=True)
            return
        self._dispatch_or_escalate_goal(goal, geo, imu, dec)

    def _dispatch_or_escalate_goal(self, goal: Dict[str, Any], geo: GeoStatus, imu: IMUStatus, dec) -> None:
        if imu.posture_state == "unsafe_tilt":
            self._publish_status("safety_blocked", f"Blocked goal '{goal['label']}': IMU unsafe tilt ({imu.tilt_deg:.1f} deg).", log=True)
            return

        blocking_hz = self.sem_map.check_corridor_hazards((geo.x, geo.y), (float(goal["x"]), float(goal["y"])))
        if blocking_hz:
            hz0 = blocking_hz[0]
            self._maybe_emit_situation_card(
                geo,
                imu,
                dec,
                blocked_goal=goal,
                force=True,
                extra_note=(
                    f"Planned corridor to '{goal['label']}' intersects hazard '{hz0['hazard_type']}' "
                    f"(source={hz0['source']}, center={hz0['center_xy']}). Approve Nav2 detour or override?"
                ),
                hazard_xy=tuple(hz0["center_xy"]),
                hazard_type=str(hz0["hazard_type"]),
            )
            self._publish_status("awaiting_human", f"Path to '{goal['label']}' crosses '{hz0['hazard_type']}' — awaiting human confirmation.", log=True)
            return

        self._dispatch_goal_pose(float(goal["x"]), float(goal["y"]), float(goal["yaw"]), str(goal["label"]))

    def _dispatch_goal_pose(self, x: float, y: float, yaw: float, label: str) -> None:
        msg = PoseStamped()
        msg.header.stamp = BuiltinTime(sec=0, nanosec=0)
        msg.header.frame_id = "map"
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = 0.0
        qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, float(yaw))
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.pub_goal.publish(msg)
        self._publish_status("navigating", f"Dispatched Nav2 /goal_pose -> '{label}' ({x:.2f}, {y:.2f}, yaw={yaw:.2f}).", log=True)

    def _maybe_emit_situation_card(
        self,
        geo: GeoStatus,
        imu: IMUStatus,
        dec,
        blocked_goal: Optional[Dict[str, Any]],
        force: bool = False,
        extra_note: str = "",
        hazard_xy: Optional[Tuple[float, float]] = None,
        hazard_type: str = "unverified_hazard",
    ) -> None:
        with self._lock:
            if self._pending_card is not None and not force:
                return
            self._human_escalations_count += 1
            reasons = list(dec.reasons) if dec else []
            if extra_note:
                reasons.insert(0, extra_note)
            card = {
                "card_id": uuid.uuid4().hex[:8],
                "timestamp": round(time.time(), 3),
                "pose": {"frame": geo.frame, "x": geo.x, "y": geo.y, "yaw": geo.yaw},
                "uncertainty": {
                    "u_imu": imu.u_imu,
                    "u_geo": geo.u_geo,
                    "u_sem": dec.u_sem if dec else 0.5,
                },
                "disagreement": dec.disagreement if dec else 0.75,
                "conflict_type": dec.conflict_type if dec else "hazard_corridor",
                "modality_weights": dec.modality_weights if dec else (0.34, 0.33, 0.33),
                "risk_prob": dec.risk_prob if dec else 0.65,
                "reasons": reasons,
                "blocked_goal": blocked_goal,
                "hazard_xy": list(hazard_xy) if hazard_xy else [round(geo.x + 1.0 * math.cos(geo.yaw), 2), round(geo.y + 1.0 * math.sin(geo.yaw), 2)],
                "suggested_hazard_type": hazard_type,
                "options": ["approve", "mark_hazard", "override_safe", "hold"],
            }
            self._pending_card = card

        self.get_logger().warning(
            f"[SITUATION CARD {card['card_id']}] {card['conflict_type']} (D={card['disagreement']:.2f}, risk={card['risk_prob']:.2f}): "
            f"{'; '.join(reasons[:2])}"
        )
        msg = String()
        msg.data = json.dumps(card)
        self.pub_card.publish(msg)

    def _publish_status(self, state: str, message: str, log: bool = False) -> None:
        if log:
            self.get_logger().info(f"[{state}] {message}")
        msg = String()
        msg.data = json.dumps({"timestamp": round(time.time(), 3), "state": state, "message": message})
        self.pub_status.publish(msg)

    def _publish_markers_cb(self) -> None:
        sub_vlm = self.pub_markers.get_subscription_count() > 0
        sub_mirror = self.pub_aruco_markers_mirror.get_subscription_count() > 0
        if not sub_vlm and not sub_mirror:
            return
        now = self.get_clock().now().to_msg()
        arr = MarkerArray()

        with self._lock:
            dec = self._last_decision
            geo = self._last_geo
            inferring = self._inferring

        # 1. Always-visible floating VERI-SOMA 3D badge above the robot so Foxglove 3D shows live status immediately
        m_frame = geo.frame or "map"
        badge = Marker()
        badge.header.stamp = now
        badge.header.frame_id = m_frame
        badge.ns = "soma_robot_hud"
        badge.id = 1
        badge.type = Marker.TEXT_VIEW_FACING
        badge.action = Marker.ADD
        badge.pose.position.x = float(geo.x)
        badge.pose.position.y = float(geo.y)
        badge.pose.position.z = 0.65
        badge.pose.orientation.w = 1.0
        badge.scale.z = 0.16
        if dec is None:
            badge.color.r, badge.color.g, badge.color.b, badge.color.a = 0.65, 0.85, 1.0, 0.95
            badge.text = "VERI-SOMA: warming up..." if inferring else "VERI-SOMA: standby"
        else:
            if dec.risk_prob >= 0.60:
                badge.color.r, badge.color.g, badge.color.b, badge.color.a = 1.0, 0.35, 0.35, 1.0
            elif dec.risk_prob >= 0.35:
                badge.color.r, badge.color.g, badge.color.b, badge.color.a = 1.0, 0.80, 0.25, 1.0
            else:
                badge.color.r, badge.color.g, badge.color.b, badge.color.a = 0.35, 0.95, 0.55, 1.0
            badge.text = f"SOMA [{dec.action}] R={dec.risk_prob:.2f} D={dec.disagreement:.2f}"
        arr.markers.append(badge)

        # 2. Mapped Office Landmarks with 3D Bounding Boxes (Constant: tables/doors/desks; Temporary: chairs w/ TTL expiry; NO boxes for people!)
        with self._lock:
            self.sem_map.prune_expired_temporary()
            active_lms = list(self.sem_map.landmarks)

        active_ids = set()
        for lm in active_lms:
            lid = int(lm["id"])
            lbl = str(lm.get("label", "object"))
            cat = str(lm.get("category") or classify_object_category(lbl))
            if cat == "person":
                continue
            active_ids.add(lid)
            px, py = float(lm["position_xy"][0]), float(lm["position_xy"][1])
            st = str(lm.get("state", "") or "")
            pers = str(lm.get("persistence") or classify_object_persistence(lbl))
            sx, sy, sz, cz, (cr, cg, cb), fill_a, line_w = get_object_3d_box_spec(lbl, cat, st, pers)

            # 2a. Translucent filled bounding volume so underlying SLAM walls/LiDAR stay visible
            cube = Marker()
            cube.header.stamp = now
            cube.header.frame_id = m_frame
            cube.ns = "vlm_landmark"
            cube.id = lid * 10 + 1
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose.position.x = px
            cube.pose.position.y = py
            cube.pose.position.z = cz
            cube.pose.orientation.w = 1.0
            cube.scale.x, cube.scale.y, cube.scale.z = sx, sy, sz
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = cr, cg, cb, fill_a
            arr.markers.append(cube)

            # 2b. Crisp 12-edge 3D wireframe bounding box around the object
            wire = Marker()
            wire.header.stamp = now
            wire.header.frame_id = m_frame
            wire.ns = "vlm_landmark_box"
            wire.id = lid * 10 + 3
            wire.type = Marker.LINE_LIST
            wire.action = Marker.ADD
            wire.pose.orientation.w = 1.0
            wire.scale.x = line_w
            wire.color.r, wire.color.g, wire.color.b, wire.color.a = cr, cg, cb, (0.95 if pers == "static" else 0.85)
            wire.points = build_3d_bbox_wireframe_points(px, py, cz, sx, sy, sz)
            arr.markers.append(wire)

            # 2c. Floating object label above the box top
            txt = Marker()
            txt.header.stamp = now
            txt.header.frame_id = m_frame
            txt.ns = "vlm_landmark_label"
            txt.id = lid * 10 + 2
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = px
            txt.pose.position.y = py
            txt.pose.position.z = cz + 0.5 * sz + 0.18
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.16
            if pers == "temporary":
                txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 0.90, 0.45, 1.0
            else:
                txt.color.r, txt.color.g, txt.color.b, txt.color.a = 0.98, 0.99, 1.0, 1.0
            st_str = f" [{st.upper()}]" if st else (" [TEMP]" if pers == "temporary" else "")
            txt.text = f"{lbl}{st_str} ({px:+.1f},{py:+.1f})"
            arr.markers.append(txt)

        # Remove expired temporary chair boxes cleanly from Foxglove/RViz
        stale_ids = self._published_lm_ids - active_ids
        for sid in stale_ids:
            for ns_name, offset in (("vlm_landmark", 1), ("vlm_landmark_label", 2), ("vlm_landmark_box", 3)):
                dm = Marker()
                dm.header.stamp = now
                dm.header.frame_id = m_frame
                dm.ns = ns_name
                dm.id = sid * 10 + offset
                dm.action = Marker.DELETE
                arr.markers.append(dm)
        self._published_lm_ids = active_ids

        # 3. Dynamic People Markers (NO bounding boxes — upright magenta pin marker only, auto-expiring after 25s)
        now_u = time.time()
        active_person_ids = set()
        for p in list(self.sem_map.people):
            if (now_u - float(p.get("last_seen_unix", now_u))) > 25.0:
                continue
            pid = int(p["id"])
            active_person_ids.add(pid)
            px, py = float(p["position_xy"][0]), float(p["position_xy"][1])

            body = Marker()
            body.header.stamp = now
            body.header.frame_id = m_frame
            body.ns = "soma_person"
            body.id = pid * 10 + 1
            body.type = Marker.CYLINDER
            body.action = Marker.ADD
            body.pose.position.x = px
            body.pose.position.y = py
            body.pose.position.z = 0.55
            body.pose.orientation.w = 1.0
            body.scale.x = body.scale.y = 0.34
            body.scale.z = 1.10
            body.color.r, body.color.g, body.color.b, body.color.a = 0.95, 0.28, 0.88, 0.82
            arr.markers.append(body)

            ptxt = Marker()
            ptxt.header.stamp = now
            ptxt.header.frame_id = m_frame
            ptxt.ns = "soma_person_label"
            ptxt.id = pid * 10 + 2
            ptxt.type = Marker.TEXT_VIEW_FACING
            ptxt.action = Marker.ADD
            ptxt.pose.position.x = px
            ptxt.pose.position.y = py
            ptxt.pose.position.z = 1.30
            ptxt.pose.orientation.w = 1.0
            ptxt.scale.z = 0.16
            ptxt.color.r, ptxt.color.g, ptxt.color.b, ptxt.color.a = 1.0, 0.72, 0.98, 1.0
            ptxt.text = f"PERSON [{p.get('state', 'standing')}] ({px:+.1f},{py:+.1f})"
            arr.markers.append(ptxt)

        for stale_pid in self._published_person_ids - active_person_ids:
            for ns_name, offset in (("soma_person", 1), ("soma_person_label", 2)):
                dm = Marker()
                dm.header.stamp = now
                dm.header.frame_id = m_frame
                dm.ns = ns_name
                dm.id = stale_pid * 10 + offset
                dm.action = Marker.DELETE
                arr.markers.append(dm)
        self._published_person_ids = active_person_ids

        # 4. Auto-Inferred Office Room Zones (Lounge, Meeting Room, Workstation)
        for rz in self.sem_map.room_zones:
            zid = int(rz["id"])
            zx, zy = float(rz["center_xy"][0]), float(rz["center_xy"][1])
            ztxt = Marker()
            ztxt.header.stamp = now
            ztxt.header.frame_id = m_frame
            ztxt.ns = "soma_room_zone"
            ztxt.id = zid
            ztxt.type = Marker.TEXT_VIEW_FACING
            ztxt.action = Marker.ADD
            ztxt.pose.position.x = zx
            ztxt.pose.position.y = zy
            ztxt.pose.position.z = 1.55
            ztxt.pose.orientation.w = 1.0
            ztxt.scale.z = 0.22
            ztxt.color.r, ztxt.color.g, ztxt.color.b, ztxt.color.a = 1.0, 0.90, 0.35, 1.0
            ztxt.text = f"[{str(rz['zone_type']).upper().replace('_', ' ')}]"
            arr.markers.append(ztxt)

        # 4b. Straight Office Pathways (LiDAR-verified corridor centerlines + direction arrow + length tag)
        for pw in list(self.sem_map.pathways):
            if int(pw.get("observations", 1)) < 2 and float(pw.get("length_m", 0.0)) < 3.5:
                continue
            pwid = int(pw["id"])
            sx, sy = float(pw["start_xy"][0]), float(pw["start_xy"][1])
            ex, ey = float(pw["end_xy"][0]), float(pw["end_xy"][1])
            mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)
            pyaw = float(pw.get("yaw_rad", 0.0))

            line = Marker()
            line.header.stamp = now
            line.header.frame_id = m_frame
            line.ns = "soma_pathway_line"
            line.id = pwid * 10 + 1
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.10
            line.color.r, line.color.g, line.color.b, line.color.a = 0.12, 0.95, 0.65, 0.90
            line.points = [Point(x=sx, y=sy, z=0.05), Point(x=ex, y=ey, z=0.05)]
            arr.markers.append(line)

            arrow = Marker()
            arrow.header.stamp = now
            arrow.header.frame_id = m_frame
            arrow.ns = "soma_pathway_arrow"
            arrow.id = pwid * 10 + 2
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.pose.position.x = mx
            arrow.pose.position.y = my
            arrow.pose.position.z = 0.08
            qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, pyaw)
            arrow.pose.orientation.x, arrow.pose.orientation.y, arrow.pose.orientation.z, arrow.pose.orientation.w = qx, qy, qz, qw
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.55, 0.12, 0.12
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.12, 0.95, 0.65, 0.95
            arr.markers.append(arrow)

            pwtxt = Marker()
            pwtxt.header.stamp = now
            pwtxt.header.frame_id = m_frame
            pwtxt.ns = "soma_pathway_label"
            pwtxt.id = pwid * 10 + 3
            pwtxt.type = Marker.TEXT_VIEW_FACING
            pwtxt.action = Marker.ADD
            pwtxt.pose.position.x = mx
            pwtxt.pose.position.y = my
            pwtxt.pose.position.z = 0.42
            pwtxt.pose.orientation.w = 1.0
            pwtxt.scale.z = 0.16
            pwtxt.color.r, pwtxt.color.g, pwtxt.color.b, pwtxt.color.a = 0.55, 1.0, 0.82, 1.0
            pwtxt.text = f"PATHWAY #{pwid} ({float(pw.get('length_m', 0.0)):.1f}m)"
            arr.markers.append(pwtxt)

        # 5. Dynamic Felt-IMU & VLM Hazard Zones
        for hz in self.sem_map.hazard_zones:
            hid = int(hz["id"])
            cx, cy = float(hz["center_xy"][0]), float(hz["center_xy"][1])
            rad = float(hz.get("radius_m", 0.6))
            cyl = Marker()
            cyl.header.stamp = now
            cyl.header.frame_id = m_frame
            cyl.ns = "soma_hazard"
            cyl.id = hid * 10 + 1
            cyl.type = Marker.CYLINDER
            cyl.action = Marker.ADD
            cyl.pose.position.x = cx
            cyl.pose.position.y = cy
            cyl.pose.position.z = 0.04
            cyl.pose.orientation.w = 1.0
            cyl.scale.x = cyl.scale.y = rad * 2.0
            cyl.scale.z = 0.08
            if hz.get("source") == "imu_felt":
                cyl.color.r, cyl.color.g, cyl.color.b, cyl.color.a = 1.0, 0.55, 0.10, 0.65
            else:
                cyl.color.r, cyl.color.g, cyl.color.b, cyl.color.a = 0.95, 0.20, 0.25, 0.65
            arr.markers.append(cyl)

            htxt = Marker()
            htxt.header.stamp = now
            htxt.header.frame_id = m_frame
            htxt.ns = "soma_hazard_label"
            htxt.id = hid * 10 + 2
            htxt.type = Marker.TEXT_VIEW_FACING
            htxt.action = Marker.ADD
            htxt.pose.position.x = cx
            htxt.pose.position.y = cy
            htxt.pose.position.z = 0.35
            htxt.pose.orientation.w = 1.0
            htxt.scale.z = 0.16
            htxt.color.r, htxt.color.g, htxt.color.b, htxt.color.a = 1.0, 0.45, 0.45, 1.0
            htxt.text = f"! {hz['hazard_type']} [{hz.get('source', 'vlm')}]"
            arr.markers.append(htxt)

        if sub_vlm:
            self.pub_markers.publish(arr)
        if sub_mirror:
            self.pub_aruco_markers_mirror.publish(arr)

    def destroy_node(self) -> None:
        self._stop_event.set()
        self._vlm_wake.set()
        self.sem_map.save()
        super().destroy_node()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VERI-SOMA ROS 2 Cognitive Agent Node (Qwen3-VL + SLAM + IMU)")
    p.add_argument("--mode", choices=("map", "navigate"), default="navigate", help="Operating mode: 'map' (Stage 1) or 'navigate' (Stage 2)")
    p.add_argument("--backend", choices=("llama_cpp", "ollama", "openai", "mock"), default="llama_cpp", help="Small VLM backend (default: llama_cpp using Shiqi's onboard CUDA Qwen3-VL-2B Q8_0 + FP16 mmproj)")
    p.add_argument("--model", default="qwen3vl-2b", help="Small VLM name (default: qwen3vl-2b for CUDA llama_cpp, or qwen3-vl:2b for Ollama)")
    p.add_argument("--url", default="http://127.0.0.1:18080", help="CUDA llama-server (default :18080), Ollama (:11434), or OpenAI-compatible server base URL")
    p.add_argument("--api-key", default="", help="Optional Bearer API key for remote OpenAI-compatible endpoint")
    p.add_argument("--timeout-sec", type=float, default=60.0, help="HTTP timeout in seconds")
    p.add_argument("--max-image-width", type=int, default=512, help="Image width aligned with Qwen3-VL 512 image-token budget on Orin NX")
    p.add_argument("--qwen3-profile", default="scene_path", help="Qwen3-VL compact grounding profile for --backend llama_cpp (scene_path | door_label_four | array_four)")
    p.add_argument("--static-gate", dest="static_gate", action="store_true", default=True, help="Skip redundant passive VLM inference when camera frame is unchanged")
    p.add_argument("--no-static-gate", dest="static_gate", action="store_false", help="Disable static-scene visual gate")
    p.add_argument("--allow-large-model", action="store_true", help="Allow >4.5GB local Ollama models (only for >=32GB systems)")
    p.add_argument("--keyframe-dist", type=float, default=0.75, help="Min distance (m) between passive mapping VLM keyframes")
    p.add_argument("--keyframe-yaw-deg", type=float, default=25.0, help="Min rotation (deg) between passive mapping VLM keyframes")
    p.add_argument("--periodic-sec", type=float, default=0.0, help="Stationary scene refresh interval in 'map' mode (0=motion-only, prevents stationary wall spam)")
    p.add_argument("--min-confirm-obs", type=int, default=2, help="Min consistent VLM+LiDAR observations before pinning a static landmark")
    p.add_argument("--temp-ttl-sec", type=float, default=120.0, help="Seconds before temporary movable objects (chairs) expire from the map")
    p.add_argument("--reset-map", action="store_true", help="Clear existing semantic_map.yaml on startup for a fresh SLAM session")
    p.add_argument("--map-yaml", default="maps/room.yaml", help="Saved occupancy map YAML for wall-safe approach goals")
    p.add_argument("--semantic-yaml", default="maps/semantic_map.yaml", help="Persistent semantic + hazard map YAML")
    p.add_argument("--stations-yaml", default="maps/stations.yaml", help="Captured ArUco stations YAML")
    p.add_argument("--cogfuse-ckpt", default="", help="Optional trained CogFuseWorldModel .pt checkpoint")
    p.add_argument("--policy-ckpt", default="", help="Optional trained OversightPolicyNet .pt checkpoint")
    p.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = Go2SomaVLMNode(args)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node._stop_event.set()
        try:
            node.sem_map.save()
            executor.shutdown()
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
