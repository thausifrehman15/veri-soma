#!/usr/bin/env python3
"""VERI-SOMA ROS 2 Humble Cognitive Agent Node (Small VLM + L1 LiDAR SLAM + Go2 IMU + Human Oversight)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from builtin_interfaces.msg import Time as BuiltinTime
import cv2
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time as RclTime
import requests
from sensor_msgs.msg import CompressedImage, Imu, LaserScan
from std_msgs.msg import Int32, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
try:
    from action_msgs.msg import GoalStatus
    from nav2_msgs.action import NavigateToPose
except ImportError:
    GoalStatus = None  # type: ignore[assignment]
    NavigateToPose = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ros2_rviz.go2_rviz_bridge import numpy_bgr_to_compressed_image, quaternion_to_rpy, rpy_to_quaternion
from scripts.finalize_run_logs import DEFAULT_STAGING_DIR, append_jsonl, clear_staging_logs
from scripts.go2_goto_marker import resolve_safe_station_goal
try:
    from vlm.cogfuse_model import CognitiveDecision, SomaCognitiveEngine
except ImportError:
    CognitiveDecision = Any  # type: ignore[assignment,misc]
    SomaCognitiveEngine = None  # type: ignore[assignment]
from vlm.belief_state import BeliefStore, compute_vlm_staleness_scale
from vlm.semantic_map import (
    SemanticMapStore,
    classify_object_category,
    classify_object_persistence,
    clear_robot_footprint_on_fused_grid,
    compute_station_approach_pose,
    fuse_lidar_vlm_occupancy_grid,
)
from vlm.sensor_context import (
    GO2_CAMERA_HFOV_RAD,
    GeoStatus,
    GeometricUncertaintyMonitor,
    IMUKeyframeGate,
    IMUStabilityMonitor,
    IMUStatus,
    SOMA_SYSTEM_PROMPT,
    VALID_HAZARD_TYPES,
    build_multimodal_prompt_context,
    detect_straight_pathway_from_scan,
    lookup_lidar_range_at_bearing,
    project_vlm_object_to_map,
    resolve_door_open_state,
    verify_and_filter_vlm_objects,
)
from vlm.vlm_client import VLMConfig, create_vlm_client, rank_frontier_candidates
from vlm.visual_align import VisualLoopClosureMonitor, extract_bbox_visual_descriptor
from live_vlm.go2_vlm_stability import StaticInferenceGate


def parse_bare_human_decision(text: str) -> Optional[str]:
    """Map bare or colon-prefixed operator text to a Situation Card decision ('approve'|'override_safe'|'mark_hazard'|'hold')."""
    t = (text or "").strip().lower()
    if t.startswith(":"):
        t = t[1:].strip()
    if t in ("a", "approve", "yes", "y", "ok", "go", "proceed", "safe go", "approve safe"):
        return "approve"
    if t in ("o", "override", "override_safe", "safe", "it is safe", "its safe", "clear", "clear hazard"):
        return "override_safe"
    if t in ("h", "hazard", "mark_hazard", "slippery", "unsafe"):
        return "mark_hazard"
    if t in ("hold", "n", "no", "wait", "reject"):
        return "hold"
    return None


def split_mission_steps(instruction: str) -> List[str]:
    """Split a compound multi-step command into sequential steps while keeping 'find X and go near it' intact."""
    text = (instruction or "").strip()
    if not text:
        return []
    # Normalize common typos ('adn' -> 'and') and split on sequential connectors
    text = re.sub(r"\badn\b", "and", text, flags=re.IGNORECASE)
    parts = re.split(
        r"\s*(?:,\s*and\s+then\s+|\band\s+then\b|,\s*then\s+|\bthen\b|\bafter\s+that\b|;|->)\s*",
        text,
        flags=re.IGNORECASE,
    )
    # Also split 'X and find Y' / 'X and proceed to Y' / 'X and turn/rotate/take/step/back up/move forward'
    # WITHOUT splitting 'find the nearest person and go near him' (pronoun reference back to the find step!)
    out: List[str] = []
    for p in parts:
        p = p.strip(" ,.")
        if not p:
            continue
        sub = re.split(
            r"\s+\band\s+(?=(?:find|look\s+for|search\s+for|locate|go\s+to\s+(?!(?:him|her|them|it)\b)|proceed\s+to\s+(?!(?:him|her|them|it)\b)|"
            r"navigate\s+to\s+(?!(?:him|her|them|it)\b)|return\s+to|visit|"
            r"turn\b|rotate\b|spin\b|take\s+\d+|take\s+(?:a|one|two|three|four|five)\s+step|step\s+(?:forward|back|left|right)|"
            r"move\s+(?:forward|back|backward|left|right)|walk\s+(?:forward|back|backward)|back\s+up|reverse|"
            r"what\s+do\s+you|tell\s+me|describe|check)\b)",
            p,
            flags=re.IGNORECASE,
        )
        for s in sub:
            s_clean = s.strip(" ,.")
            if s_clean:
                out.append(s_clean)
    return out if out else [text]


def parse_relative_motion_cmd(step: str) -> Optional[Dict[str, Any]]:
    """Parse teleop-style relative motion commands like 'turn left a little bit', 'take 2 steps', 'rotate right 45 deg', 'back up a bit'."""
    low = (step or "").strip().lower()
    if not low:
        return None
    # Do not intercept map-landmark navigation or visual search commands
    if re.search(r"\b(?:find|look\s+for|search\s+for|locate|station|home|base|door|table|desk|chair|person)\b", low):
        return None

    word_nums = {"a": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0, "half": 0.5}
    is_small = bool(re.search(r"\b(?:a\s+little|little\s+bit|a\s+bit|slightly|not\s+too\s+much|small|tiny|bit)\b", low))
    is_large = bool(re.search(r"\b(?:a\s+lot|sharp|wide|far|hard)\b", low))

    # 1. Rotation command ('turn left a little bit', 'rotate right 45 degrees', 'spin around', 'turn around')
    if re.search(r"\b(?:turn|rotate|spin|yaw|pivot)\b", low):
        if re.search(r"\b(?:around|180|back)\b", low):
            deg = 180.0
            sign = -1.0 if re.search(r"\bright\b", low) else 1.0
        else:
            if re.search(r"\bleft\b", low):
                sign = 1.0
            elif re.search(r"\bright\b", low):
                sign = -1.0
            else:
                sign = 1.0
            m_deg = re.search(r"(\d+(?:\.\d+)?)\s*(?:deg|degree|degrees|°)\b", low)
            if m_deg:
                deg = max(10.0, min(180.0, float(m_deg.group(1))))
            elif is_small:
                deg = 30.0
            elif is_large:
                deg = 90.0
            else:
                deg = 55.0
        rad = math.radians(deg) * sign
        dir_lbl = "around" if deg >= 170.0 else ("left" if sign > 0 else "right")
        return {
            "kind": "rotate",
            "dx_m": 0.0,
            "dy_m": 0.0,
            "dyaw_rad": round(rad, 4),
            "label": f"rotate {dir_lbl} {int(round(deg))}deg",
        }

    # 2. Linear steps / forward / backward / lateral strafe ('take 2 steps', 'back up a bit', 'move forward 1.2m', 'step left')
    has_step = bool(re.search(r"\bsteps?\b", low))
    has_back = bool(re.search(r"\b(?:back\s+up|backward|backwards|reverse|step\s+back|move\s+back|walk\s+back|go\s+back)\b", low))
    has_fwd = bool(re.search(r"\b(?:forward|forwards|ahead|straight|advance)\b", low))
    has_strafe_l = bool(re.search(r"\b(?:step|strafe|move|shift|sidestep)\s+left\b", low))
    has_strafe_r = bool(re.search(r"\b(?:step|strafe|move|shift|sidestep)\s+right\b", low))

    if has_step or has_back or has_fwd or has_strafe_l or has_strafe_r:
        m_dist = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|meter|meters|metre|metres)\b", low)
        m_cm = re.search(r"(\d+(?:\.\d+)?)\s*(?:cm|centimeter|centimeters)\b", low)
        m_steps = re.search(r"(\d+(?:\.\d+)?|a|one|two|three|four|five|six|half)\s+steps?\b", low)
        if m_dist:
            dist = max(0.15, min(4.0, float(m_dist.group(1))))
        elif m_cm:
            dist = max(0.15, min(4.0, float(m_cm.group(1)) / 100.0))
        elif m_steps:
            tok = m_steps.group(1)
            n_steps = float(word_nums.get(tok, tok))
            dist = max(0.25, min(3.0, n_steps * 0.40))
        elif is_small:
            dist = 0.45
        elif is_large:
            dist = 1.20
        else:
            dist = 0.65

        dx, dy = 0.0, 0.0
        if has_strafe_l:
            dy = dist
            dir_lbl = "strafe left"
        elif has_strafe_r:
            dy = -dist
            dir_lbl = "strafe right"
        elif has_back:
            dx = -dist
            dir_lbl = "back up"
        else:
            dx = dist
            dir_lbl = "move forward"
        return {
            "kind": "translate",
            "dx_m": round(dx, 3),
            "dy_m": round(dy, 3),
            "dyaw_rad": 0.0,
            "label": f"{dir_lbl} {dist:.2f}m",
        }

    return None


def split_conditional_fallback(step: str) -> Tuple[str, Optional[str]]:
    """Split 'go to the near door and if not found find the near chair' -> ('go to the near door', 'find the near chair')."""
    text = (step or "").strip()
    if not text:
        return "", None
    m = re.split(
        r"\s*(?:,?\s*(?:and\s+)?if\s+(?:it\s+is\s+)?not\s+found(?:\s*,?\s*then)?|,\s*otherwise\b|\botherwise\b|\bor\s+else\b)\s*",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(m) == 2 and m[0].strip() and m[1].strip():
        return m[0].strip(" ,."), m[1].strip(" ,.")
    return text, None


def parse_visual_search_target(step: str, *, allow_go_verb: bool = False) -> Optional[Dict[str, Any]]:
    """Parse a visual-search step like 'find the nearest person and go near him' or (with allow_go_verb) 'go to the second chair'."""
    low = (step or "").strip().lower()
    has_find = bool(re.search(r"\b(?:find|look\s+for|search\s+for|locate|spot)\b", low))
    has_go = bool(re.search(r"\b(?:go\s+to|proceed\s+to|navigate\s+to|move\s+to|walk\s+to|visit|head\s+to)\b", low))
    if not has_find and not (allow_go_verb and has_go):
        return None

    target_aliases = [
        ("person", ("person", "people", "human", "someone", "somebody", "man", "woman", "him", "her")),
        ("door", ("door", "doorway", "exit", "entrance")),
        ("table", ("table", "desk")),
        ("chair", ("chair", "seat", "stool")),
        ("sofa", ("sofa", "couch")),
        ("monitor", ("monitor", "screen", "tv")),
    ]
    target_lbl: Optional[str] = None
    for canonical, words in target_aliases:
        if any(re.search(rf"\b{w}\b", low) for w in words):
            target_lbl = canonical
            break
    if target_lbl is None:
        return None

    state_filter = "open" if re.search(r"\bopen\b", low) else ("closed" if re.search(r"\bclosed\b", low) else None)
    only_report = bool(re.search(r"\b(?:just\s+tell|only\s+tell|report|dont\s+go|don't\s+go)\b", low))
    wants_approach = (not only_report) and (
        bool(re.search(r"\b(?:go\s+near|go\s+to|approach|walk\s+to|move\s+to|near\s+him|near\s+her|near\s+them|near\s+it|next\s+to)\b", low))
        or True
    )
    standoff_m = 1.15 if target_lbl == "person" else 0.80
    return {
        "target": target_lbl,
        "state_filter": state_filter,
        "approach": wants_approach,
        "standoff_m": standoff_m,
        "step_text": step.strip(),
    }


def evaluate_auto_headlight(
    jpeg_bytes: Optional[bytes],
    currently_on: bool,
    dark_streak: int,
    bright_streak: int,
    *,
    dark_luma_thresh: float = 65.0,
    bright_luma_thresh: float = 105.0,
    on_frames: int = 2,
    off_frames: int = 4,
) -> Tuple[bool, int, int, Optional[float], bool]:
    """Compute front camera brightness and hysteresis state for Go2's LED headlight in dark hallways."""
    if not jpeg_bytes:
        return currently_on, dark_streak, bright_streak, None, False
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return currently_on, dark_streak, bright_streak, None, False
    h, w = gray.shape[:2]
    # Focus on center/lower hallway view (ignore ceiling light fixtures at top 20%)
    roi = gray[int(h * 0.22) :, int(w * 0.15) : int(w * 0.85)]
    luma = float(np.mean(roi)) if roi.size else float(np.mean(gray))
    new_on = currently_on
    if luma < dark_luma_thresh:
        dark_streak += 1
        bright_streak = 0
        if not currently_on and dark_streak >= on_frames:
            new_on = True
    elif luma > bright_luma_thresh:
        bright_streak += 1
        dark_streak = 0
        if currently_on and bright_streak >= off_frames:
            new_on = False
    else:
        dark_streak = 0
        bright_streak = 0
    return new_on, dark_streak, bright_streak, round(luma, 1), (new_on != currently_on)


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
        if state == "open":
            return 0.28, 0.95, 1.50, 0.75, (0.10, 1.0, 0.35), 0.55, 0.045
        return 0.28, 0.95, 1.50, 0.75, (1.0, 0.20, 0.15), 0.60, 0.045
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


def compute_vlm_floor_path_ray(
    pose_xy_yaw: Tuple[float, float, float],
    floor_path: Optional[Dict[str, Any]],
    min_area_frac: float = 0.15,
    max_len_m: float = 3.2,
) -> Optional[Dict[str, Any]]:
    """Compute a 3D map-frame directional ray for Qwen3-VL's detected navigable floor_path.

    Returns ``None`` when no walkable floor_path polygon above ``min_area_frac`` is present,
    otherwise returns start/end XY points, world yaw, length, and area percentage for Foxglove 3D.
    """
    if not isinstance(floor_path, dict):
        return None
    try:
        area = float(floor_path.get("polygon_area_fraction") or 0.0)
    except (TypeError, ValueError):
        area = 0.0
    if area < float(min_area_frac):
        return None
    # Derive horizontal bearing from polygon centroid (or bbox_normalized center) using 64 deg camera HFOV
    x_center = 0.5
    poly = floor_path.get("polygon_normalized")
    if isinstance(poly, (list, tuple)) and len(poly) >= 3:
        xs = [float(p[0]) for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
        if xs:
            x_center = sum(xs) / float(len(xs))
    else:
        bb = floor_path.get("bbox_normalized")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            x_center = 0.5 * (float(bb[0]) + float(bb[2]))
    bearing_cam_rad = (0.5 - max(0.0, min(1.0, x_center))) * math.radians(64.0)
    rx, ry, ryaw = float(pose_xy_yaw[0]), float(pose_xy_yaw[1]), float(pose_xy_yaw[2])
    world_yaw = ryaw + bearing_cam_rad
    ray_len = max(1.2, min(float(max_len_m), 1.0 + area * 4.5))
    sx = rx + 0.35 * math.cos(world_yaw)
    sy = ry + 0.35 * math.sin(world_yaw)
    ex = rx + ray_len * math.cos(world_yaw)
    ey = ry + ray_len * math.sin(world_yaw)
    return {
        "start_xy": (sx, sy),
        "end_xy": (ex, ey),
        "world_yaw": world_yaw,
        "length_m": ray_len,
        "area_pct": round(area * 100.0, 1),
    }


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
        if args.reset_map:
            clear_staging_logs(DEFAULT_STAGING_DIR)
            if sem_yaml.exists():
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
        self.belief_store = BeliefStore()
        self._traversed_poses_xy: List[Tuple[float, float]] = []
        self._last_frontier_choice: Optional[Dict[str, Any]] = None
        self._pending_rank_candidates: Optional[Tuple[List[Dict[str, Any]], str]] = None
        self._published_lm_ids: set = set()
        self._published_person_ids: set = set()
        self._vlm_call_count: int = 0
        self.visual_loop = VisualLoopClosureMonitor()
        self.visual_loop.anchors = list(self.sem_map.visual_loop_anchors)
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
        self._map_msg: Optional[OccupancyGrid] = None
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
        self._last_hud_mono: float = 0.0
        self._last_pathway_mono: float = 0.0
        self._last_pathway_save_mono: float = 0.0
        self._last_metric_log_mono: float = 0.0
        self._last_luma_mono: float = 0.0
        self._headlight_on: bool = False
        self._dark_streak: int = 0
        self._bright_streak: int = 0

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
        self._cb_nav = MutuallyExclusiveCallbackGroup()
        self._active_nav_goal_handle: Any = None
        self._active_nav_label: str = ""
        self._active_nav_is_search_turn: bool = False
        self._last_nav_fb_mono: float = 0.0
        self._mission_queue: List[str] = []
        self._mission_total: int = 0
        self._mission_idx: int = 0
        self._active_step_fallback: Optional[str] = None
        self._active_search: Optional[Dict[str, Any]] = None
        self._rel_motion_cancel = threading.Event()
        self._rel_motion_thread: Optional[threading.Thread] = None
        self._mission_log_path = REPO_ROOT / "logs" / "mission_log.jsonl"

        self.create_subscription(CompressedImage, "/go2/camera/image_raw/compressed", self._on_cam_comp, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(CompressedImage, "/go2/camera/aruco_image/compressed", self._on_cam_fallback, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(Imu, "/go2/imu", self._on_imu, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(LaserScan, "/scan", self._on_scan, sensor_qos, callback_group=self._cb_sensors)
        self.create_subscription(Odometry, "/go2/odom", self._on_odom, 10, callback_group=self._cb_sensors)
        self.create_subscription(TwistStamped, "/go2/cmd_vel_applied", self._on_cmd_applied, 10, callback_group=self._cb_sensors)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl, 10, callback_group=self._cb_sensors)
        self.create_subscription(String, "/go2/aruco_detections", self._on_aruco, 10, callback_group=self._cb_sensors)
        map_qos = QoSProfile(
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos, callback_group=self._cb_sensors)
        self.create_subscription(String, "/go2/vlm/command", self._on_vlm_command, 10, callback_group=self._cb_timers)
        self.create_subscription(String, "/go2/vlm/human_response", self._on_human_response, 10, callback_group=self._cb_timers)

        self.pub_scene = self.create_publisher(String, "/go2/vlm/scene", 10)
        self.pub_status = self.create_publisher(String, "/go2/vlm/status", 10)
        self.pub_card = self.create_publisher(String, "/go2/vlm/situation_card", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/go2/vlm/markers", 10)
        self.pub_aruco_markers_mirror = self.create_publisher(MarkerArray, "/go2/aruco_markers", 10)
        self.pub_fused_map = self.create_publisher(OccupancyGrid, "/go2/fused_map", map_qos)
        self.pub_headlight = self.create_publisher(Int32, "/go2/headlight_brightness", 10)
        hud_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self.pub_hud_img = self.create_publisher(CompressedImage, "/go2/vlm/annotated_image/compressed", hud_qos)
        self.pub_goal = self.create_publisher(PoseStamped, "/goal_pose", 10)
        cmd_vel_topic = str(getattr(args, "cmd_vel_topic", "") or "").strip()
        if not cmd_vel_topic:
            cmd_vel_topic = "/cmd_vel_nav" if getattr(args, "mode", "map") == "map" else "/cmd_vel"
        self.pub_cmd_vel = self.create_publisher(Twist, cmd_vel_topic, 10)
        self._nav_client = (
            ActionClient(self, NavigateToPose, "navigate_to_pose", callback_group=self._cb_nav)
            if NavigateToPose is not None
            else None
        )

        self._check_backend_ready()
        self.create_timer(0.25, self._cognitive_tick_cb, callback_group=self._cb_timers)  # 4 Hz cognitive fusion + HUD loop
        self.create_timer(1.0, self._publish_markers_cb, callback_group=self._cb_timers)
        self.create_timer(2.5, self._publish_fused_map_cb, callback_group=self._cb_timers)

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

    def _on_map(self, msg: OccupancyGrid) -> None:
        with self._lock:
            self._map_msg = msg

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
        payload_obj: Optional[Dict[str, Any]] = None
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                payload_obj = obj
                instr = str(obj.get("command") or obj.get("query") or raw)
        except json.JSONDecodeError:
            pass

        # Instant spatial/ordinal map lookup for navigation commands (e.g. "go to the third door on the right")
        low = instr.lower()
        if low == "__mark_open_door__" and isinstance(payload_obj, dict) and payload_obj.get("door_xy"):
            try:
                dxy = payload_obj["door_xy"]
                axy = payload_obj.get("approach_xy") or dxy
                with self._lock:
                    lm = self.sem_map.upsert_landmark(
                        label="door",
                        obj_xy=(float(dxy[0]), float(dxy[1])),
                        robot_xy=(float(axy[0]), float(axy[1])),
                        confidence=0.86,
                        state="open",
                        notes="lidar_wall_gap_vlm_verified",
                        dist_source="lidar_fused",
                    )
                    self.sem_map.save()
                self._publish_fused_map_cb()
                self.get_logger().info(
                    f"[DOOR/WALL-GAP] Marked verified OPEN door #{lm.get('id')} at ({float(dxy[0]):+.2f}, {float(dxy[1]):+.2f})."
                )
            except Exception as exc:
                self.get_logger().error(f"[DOOR/WALL-GAP] Failed to mark open door: {exc}")
            return
        if low == "__rank_frontiers__" and isinstance(payload_obj, dict) and payload_obj.get("candidates"):
            with self._lock:
                self._pending_rank_candidates = (
                    list(payload_obj.get("candidates") or []),
                    str(payload_obj.get("explored_summary", "")),
                )
            self._vlm_wake.set()
            return

        if low == "__mark_closed_door__" and isinstance(payload_obj, dict) and payload_obj.get("door_xy"):
            try:
                dxy = payload_obj["door_xy"]
                axy = payload_obj.get("approach_xy") or dxy
                kind = str(payload_obj.get("kind") or "CLOSED_DOOR")
                lbl = "glass_door" if "glass" in kind.lower() else "door"
                with self._lock:
                    lm = self.sem_map.upsert_landmark(
                        label=lbl,
                        obj_xy=(float(dxy[0]), float(dxy[1])),
                        robot_xy=(float(axy[0]), float(axy[1])),
                        confidence=0.90,
                        state="closed",
                        notes=f"nav2_explorer_{kind.lower()}",
                        dist_source="lidar_fused",
                    )
                    # Keep BeliefStore in sync so _publish_fused_map_cb() immediately stamps a
                    # lethal virtual wall on /go2/fused_map for physically proven glass barriers!
                    if "glass" in kind.lower():
                        b = self.belief_store.update_door(
                            xy=(float(dxy[0]), float(dxy[1])),
                            vlm_state="glass",
                            vlm_conf=1.0,
                            lidar_sees_gap=True,
                            loc_conf=1.0,
                            robot_xy=(float(axy[0]), float(axy[1])),
                            approach_xy=(float(axy[0]), float(axy[1])),
                        )
                        if b.n_vlm_obs < 2 or b.p_glass <= 0.75:
                            self.belief_store.update_door(
                                xy=(float(dxy[0]), float(dxy[1])),
                                vlm_state="glass",
                                vlm_conf=1.0,
                                lidar_sees_gap=True,
                                loc_conf=1.0,
                                robot_xy=(float(axy[0]), float(axy[1])),
                                approach_xy=(float(axy[0]), float(axy[1])),
                            )
                    else:
                        self.belief_store.update_door(
                            xy=(float(dxy[0]), float(dxy[1])),
                            vlm_state="closed",
                            vlm_conf=0.95,
                            lidar_sees_gap=False,
                            loc_conf=1.0,
                            robot_xy=(float(axy[0]), float(axy[1])),
                            approach_xy=(float(axy[0]), float(axy[1])),
                        )
                    self.sem_map.save()
                self._publish_fused_map_cb()
                self.get_logger().info(
                    f"[DOOR/VIRTUAL-WALL] Marked {kind} ({lbl}) #{lm.get('id')} at ({float(dxy[0]):+.2f}, {float(dxy[1]):+.2f}) on /go2/fused_map."
                )
            except Exception as exc:
                self.get_logger().error(f"[DOOR/VIRTUAL-WALL] Failed to mark closed door: {exc}")
            return
        if low in ("__explore_scan__", "explore_scan", "scan"):
            with self._lock:
                self._pending_task = ("__EXPLORE_SCAN__", False)
            self._vlm_wake.set()
            return

        # If a Situation Card is waiting for human confirmation, accept bare 'a'/'yes'/'o'/'safe'/'h'/'hold' directly!
        with self._lock:
            has_pending_card = self._pending_card is not None
        if has_pending_card:
            bare_dec = parse_bare_human_decision(instr)
            if bare_dec is not None:
                resp_msg = String()
                resp_msg.data = json.dumps({"decision": bare_dec, "note": f"operator replied '{instr}'"})
                self._on_human_response(resp_msg)
                return

        if low in ("stop", "cancel", "halt", "abort", "stop moving", "cancel goal"):
            self._cancel_active_navigation()
            return

        if low in ("list", "goals", "stations", "landmarks", "where can you go", "where can you go?"):
            with self._lock:
                items = self.sem_map.list_navigable_goals()
            summary = "Available navigation targets:\n  - " + "\n  - ".join(items) if items else "No stations or landmarks mapped yet."
            self._publish_status("answered", summary, log=True)
            return

        # Decompose compound multi-step missions (e.g. 'turn left a bit, then proceed to home station, then find nearest person')
        steps = split_mission_steps(instr)
        self._rel_motion_cancel.set()
        with self._lock:
            self._active_search = None
            if len(steps) > 1:
                self._mission_queue = list(steps[1:])
                self._mission_total = len(steps)
                self._mission_idx = 1
            else:
                self._mission_queue = []
                self._mission_total = 1
                self._mission_idx = 1

        self._log_mission_event("mission_received", instruction=instr, steps=steps, num_steps=len(steps))
        if len(steps) > 1:
            plan_str = " -> ".join(f"{i + 1}) '{s}'" for i, s in enumerate(steps))
            self._publish_status("mission", f"Starting {len(steps)}-step mission: {plan_str}", log=True)

        self._execute_mission_step(steps[0])

    def _log_mission_event(self, event_type: str, **fields: Any) -> None:
        """Persist every operator command, mission step, relative teleop move, HITL decision, and Nav2 result to disk."""
        frame, rx, ry, ryaw = self._lookup_pose()
        record = {
            "event": event_type,
            "mode": str(self.args.mode),
            "pose": {"frame": frame, "x": round(rx, 3), "y": round(ry, 3), "yaw": round(ryaw, 3)},
            **fields,
        }
        for path in (self._mission_log_path, DEFAULT_STAGING_DIR / "mission_events.jsonl"):
            try:
                append_jsonl(path, record)
            except OSError:
                pass

    def _execute_relative_motion(self, rel_spec: Dict[str, Any]) -> None:
        """Execute a short LiDAR+IMU-guarded relative teleop move/rotation via closed-loop /cmd_vel, then advance mission."""
        self._rel_motion_cancel.set()
        prev = self._rel_motion_thread
        if prev is not None and prev.is_alive() and prev is not threading.current_thread():
            prev.join(timeout=0.5)
        self._rel_motion_cancel.clear()

        def _worker() -> None:
            kind = str(rel_spec["kind"])
            dx_t = float(rel_spec["dx_m"])
            dy_t = float(rel_spec["dy_m"])
            dyaw_t = float(rel_spec["dyaw_rad"])
            lbl = str(rel_spec["label"])

            _, sx, sy, syaw = self._lookup_pose()
            self._log_mission_event("relative_motion_start", label=lbl, dx_m=dx_t, dy_m=dy_t, dyaw_rad=dyaw_t)
            self._publish_status("navigating", f"Executing teleop step: {lbl}...", log=True)

            target_dist = math.hypot(dx_t, dy_t)
            target_yaw = abs(dyaw_t)
            timeout_s = max(4.0, (target_dist / 0.16) + (target_yaw / 0.35) + 2.0)
            t0 = time.monotonic()
            done_status = "completed"
            prev_yaw = syaw
            accum_yaw = 0.0

            try:
                while not self._stop_event.is_set() and not self._rel_motion_cancel.is_set():
                    if (time.monotonic() - t0) > timeout_s:
                        done_status = "timeout"
                        break
                    _, cx, cy, cyaw = self._lookup_pose()
                    step_dyaw = math.atan2(math.sin(cyaw - prev_yaw), math.cos(cyaw - prev_yaw))
                    accum_yaw += step_dyaw
                    prev_yaw = cyaw

                    with self._lock:
                        imu = self.imu_mon.latest
                        sectors = dict(self._last_geo.sectors_m or {})

                    if imu.posture_state == "unsafe_tilt":
                        done_status = f"safety_stop_tilt({imu.tilt_deg:.1f}deg)"
                        break

                    tw = Twist()
                    if kind == "rotate":
                        rem = dyaw_t - accum_yaw
                        if abs(rem) <= 0.08 or (dyaw_t > 0 and accum_yaw >= dyaw_t) or (dyaw_t < 0 and accum_yaw <= dyaw_t):
                            break
                        rate = max(0.38, min(0.68, 1.3 * abs(rem)))
                        tw.angular.z = math.copysign(rate, rem)
                    else:
                        moved = math.hypot(cx - sx, cy - sy)
                        rem = target_dist - moved
                        if rem <= 0.05:
                            break
                        front_m = sectors.get("front")
                        rear_m = sectors.get("rear")
                        left_m = sectors.get("left")
                        right_m = sectors.get("right")
                        if dx_t > 0 and front_m is not None and float(front_m) < 0.62:
                            done_status = f"lidar_stop_front({float(front_m):.2f}m)"
                            break
                        if dx_t < 0 and rear_m is not None and float(rear_m) < 0.75:
                            done_status = f"lidar_stop_rear({float(rear_m):.2f}m)"
                            break
                        if dy_t > 0 and left_m is not None and float(left_m) < 0.45:
                            done_status = f"lidar_stop_left({float(left_m):.2f}m)"
                            break
                        if dy_t < 0 and right_m is not None and float(right_m) < 0.45:
                            done_status = f"lidar_stop_right({float(right_m):.2f}m)"
                            break
                        spd = max(0.22, min(0.35, 0.7 * rem + 0.12))
                        if abs(dx_t) >= abs(dy_t):
                            tw.linear.x = math.copysign(spd, dx_t)
                        else:
                            tw.linear.y = math.copysign(min(0.25, spd), dy_t)
                    self.pub_cmd_vel.publish(tw)
                    time.sleep(0.065)
            finally:
                # Always publish zero Twist on exit/stop/safety trigger
                for _ in range(3):
                    self.pub_cmd_vel.publish(Twist())
                    time.sleep(0.03)

            self._log_mission_event("relative_motion_done", label=lbl, outcome=done_status)
            if self._rel_motion_cancel.is_set() or self._stop_event.is_set():
                return
            if done_status.startswith("lidar_stop") or done_status.startswith("safety_stop"):
                self._publish_status("safety_blocked", f"Stopped teleop step '{lbl}' safely ({done_status}).", log=True)
            else:
                self._publish_status("arrived", f"Completed teleop step: {lbl} ({done_status}).", log=True)
            self._advance_mission_queue()

        self._rel_motion_thread = threading.Thread(target=_worker, daemon=True)
        self._rel_motion_thread.start()

    def _start_visual_search(self, search_spec: Dict[str, Any], *, note_prefix: str = "") -> None:
        with self._lock:
            self._active_search = {
                **search_spec,
                "attempts": 0,
                "max_attempts": 4,
            }
            self._pending_task = ("__VISUAL_SEARCH__", False)
        self._vlm_wake.set()
        st_note = f"{search_spec['state_filter']} " if search_spec.get("state_filter") else ""
        self._publish_status(
            "mission",
            f"{note_prefix}Visual search active: scanning with Qwen3-VL for nearest {st_note}{search_spec['target']} (sweep 1/4)...",
            log=True,
        )

    def _trigger_step_fallback_or_advance(self, reason: str) -> None:
        with self._lock:
            fb = self._active_step_fallback
            self._active_step_fallback = None
        if fb:
            self._log_mission_event("mission_fallback", reason=reason, fallback_step=fb)
            self._publish_status("mission", f"{reason} — executing fallback: '{fb}'", log=True)
            self._execute_mission_step(fb)
        else:
            self._advance_mission_queue()

    def _execute_mission_step(self, step: str) -> None:
        step = (step or "").strip()
        if not step:
            self._advance_mission_queue()
            return
        primary, fallback = split_conditional_fallback(step)
        with self._lock:
            self._active_step_fallback = fallback
        low = primary.lower()
        self._log_mission_event("mission_step_start", step=primary, fallback=fallback, step_idx=self._mission_idx, total=self._mission_total)

        # 1. Teleop-style relative step/rotation (e.g. 'turn left a little bit', 'take 2 steps', 'back up a bit')
        rel_spec = parse_relative_motion_cmd(primary)
        if rel_spec is not None:
            self._execute_relative_motion(rel_spec)
            return

        # 2. Explicit visual search step (e.g. 'find the nearest person and go near him', 'find an open door')
        search_spec = parse_visual_search_target(primary, allow_go_verb=False)
        if search_spec is not None:
            self._start_visual_search(search_spec)
            return

        # 3. Direct map/station/landmark navigation step (also recognizes 'proceed to', 'go back to', 'travel to', or bare station names)
        nav_triggers = (
            "go to", "proceed to", "navigate", "visit", "move to", "walk to", "head to",
            "drive to", "travel to", "take me to", "return to", "go back to", "come back to", "reach",
        )
        frame, rx, ry, ryaw = self._lookup_pose()
        with self._lock:
            imu = self.imu_mon.latest
            dec = self._last_decision
            geo = GeoStatus(frame=frame, x=rx, y=ry, yaw=ryaw, sectors_m=dict(self._last_geo.sectors_m))
            direct_goal = self.sem_map.find_goal(primary, robot_pose=(rx, ry, ryaw))
        if direct_goal is not None and (any(k in low for k in nav_triggers) or direct_goal.get("source") == "aruco_station"):
            self._dispatch_or_escalate_goal(direct_goal, geo, imu, dec)
            return

        # 3b. If 'go to <chair/table/person/door>' isn't currently in static semantic_map.yaml (e.g. expired temporary chair),
        #     automatically fall back to a 360 deg live Qwen3-VL visual search!
        if direct_goal is None and any(k in low for k in nav_triggers):
            go_search = parse_visual_search_target(primary, allow_go_verb=True)
            if go_search is not None:
                self._start_visual_search(
                    go_search,
                    note_prefix=f"No mapped '{go_search['target']}' currently in semantic map — ",
                )
                return

        # 4. General VLM question / scene query step
        with self._lock:
            self._pending_task = (primary, True)
        self._vlm_wake.set()
        self._publish_status("queued_command", f"Queued operator request: {primary}", log=True)

    def _advance_mission_queue(self) -> None:
        with self._lock:
            if not self._mission_queue:
                done_total = self._mission_total
                self._mission_total = 0
                self._mission_idx = 0
                next_step = None
            else:
                next_step = self._mission_queue.pop(0)
                self._mission_idx += 1
                step_num = self._mission_idx
                total = self._mission_total
        if next_step is not None:
            self._publish_status("mission", f"Mission Step {step_num}/{total}: '{next_step}'", log=True)
            self._execute_mission_step(next_step)
        elif done_total > 1:
            self._publish_status("mission", f"Completed all {done_total} mission steps!", log=True)

    def _on_human_response(self, msg: String) -> None:
        try:
            resp = json.loads(msg.data)
        except json.JSONDecodeError:
            resp = {"decision": msg.data.strip().lower()}

        raw_dec = str(resp.get("decision", "")).strip().lower()
        decision = parse_bare_human_decision(raw_dec) or raw_dec
        note = str(resp.get("note", ""))
        with self._lock:
            card = self._pending_card
            self._pending_card = None

        if card is None:
            self._publish_status("idle", f"Received human response '{decision}' (no pending Situation Card).", log=True)
            return

        pose_xy = (float(card["pose"]["x"]), float(card["pose"]["y"]))
        self._log_mission_event("human_decision", card_id=card.get("card_id"), decision=decision, note=note, blocked_goal=card.get("blocked_goal"))
        if decision == "mark_hazard":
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
            self._publish_status("hazard_recorded", f"Operator confirmed hazard #{hz['id']} at {hz['center_xy']} — holding position.", log=True)
        elif decision == "override_safe":
            removed = self.sem_map.clear_hazards_near(tuple(card.get("hazard_xy") or pose_xy))
            self.sem_map.save()
            self._publish_status("override_resumed", f"Operator confirmed area safe (cleared {removed} hazard(s)) — dispatching Nav2 goal.", log=True)
            if card.get("blocked_goal"):
                g = card["blocked_goal"]
                self._dispatch_goal_pose(float(g["x"]), float(g["y"]), float(g["yaw"]), g.get("label", "goal"))
        elif decision == "approve":
            self._publish_status("approved", "Operator approved safe passage — dispatching Nav2 goal.", log=True)
            if card.get("blocked_goal"):
                g = card["blocked_goal"]
                self._dispatch_goal_pose(float(g["x"]), float(g["y"]), float(g["yaw"]), g.get("label", "goal"))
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
            act_v = self._actual_vel
            cmd_v = self._cmd_vel

        # Stage 1 Hz timestamped LiDAR + IMU + pose metrics (committed only on ./scripts/save_go2_map.sh)
        if ranges and (now_m - self._last_metric_log_mono) >= 1.0:
            self._last_metric_log_mono = now_m
            try:
                append_jsonl(
                    DEFAULT_STAGING_DIR / "lidar_imu_metrics.jsonl",
                    {
                        "pose": {"frame": frame, "x": round(rx, 3), "y": round(ry, 3), "yaw": round(ryaw, 3)},
                        "imu": {
                            "tilt_deg": round(imu.tilt_deg, 2),
                            "gyro_norm_rps": round(imu.gyro_norm_rps, 3),
                            "slip_lin_mps": round(imu.slip_lin_mps, 3),
                            "slip_yaw_rps": round(imu.slip_yaw_rps, 3),
                            "slip_detected": bool(imu.slip_detected),
                            "posture_state": imu.posture_state,
                            "u_imu": round(imu.u_imu, 3),
                        },
                        "lidar": {
                            "min_range_m": round(geo.min_range_m, 3) if geo.min_range_m is not None else None,
                            "sectors_m": {k: (round(v, 3) if v is not None else None) for k, v in (geo.sectors_m or {}).items()},
                            "u_geo": round(geo.u_geo, 3),
                        },
                        "actual_vel": [round(act_v[0], 3), round(act_v[1], 3), round(act_v[2], 3)],
                        "cmd_vel": [round(cmd_v[0], 3), round(cmd_v[1], 3), round(cmd_v[2], 3)],
                    },
                )
            except OSError:
                pass

        # Auto-headlight controller for dark hallways (~1 Hz luminance check with hysteresis)
        if jpeg is not None and (now_m - self._last_luma_mono) >= 1.0:
            self._last_luma_mono = now_m
            new_on, d_st, b_st, luma, changed = evaluate_auto_headlight(
                jpeg, self._headlight_on, self._dark_streak, self._bright_streak
            )
            self._headlight_on, self._dark_streak, self._bright_streak = new_on, d_st, b_st
            if changed:
                lmsg = Int32()
                lmsg.data = 8 if new_on else 0
                self.pub_headlight.publish(lmsg)
                self.get_logger().info(
                    f"[HEADLIGHT] {'Dark hallway' if new_on else 'Bright area'} (luma={luma}) -> Go2 LED headlight {'ON (8/10)' if new_on else 'OFF (0/10)'}."
                )

        # Always publish annotated VERI-SOMA HUD video stream at 2 Hz with RELIABLE QoS so Foxglove Studio
        # never misses 2D boxes + cyan floor_path polygon due to late subscription or BEST_EFFORT mismatch.
        if (now_m - self._last_hud_mono) >= 0.50:
            self._last_hud_mono = now_m
            hud_bgr = render_soma_hud_bgr(jpeg, imu, geo, dec, vlm_parsed, lat_ms, self.args.model, inferring)
            if hud_bgr is not None and rclpy.ok() and not self._stop_event.is_set():
                try:
                    self.pub_hud_img.publish(
                        numpy_bgr_to_compressed_image(hud_bgr, self.get_clock().now().to_msg(), "front_camera")
                    )
                except Exception:
                    pass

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
        # Lifelong semantic mapping: in BOTH 'map' AND 'navigate' modes, snap keyframes whenever Go2 moves/turns
        # so new tables, doors, chairs, people, and state changes update maps/semantic_map.yaml on every run!
        if not inferring and self._pending_task is None and self._active_search is None:
            can_passive = (self.args.mode == "map") or (self.args.mode == "navigate" and frame == "map")
            want_passive = can_passive and self.kf_gate.should_trigger((rx, ry, ryaw), imu, now_m, commit=False)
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
                act_v = self._actual_vel
                if task is not None:
                    self._inferring = True

            if task is None:
                continue

            try:
                instruction, is_user_cmd = task
                is_explore_scan = instruction in ("__EXPLORE_SCAN__", "__VISUAL_SEARCH__")
                is_visual_search = instruction == "__VISUAL_SEARCH__"
                frame, rx, ry, ryaw = self._lookup_pose()
                ranges = list(scan_msg.ranges) if scan_msg else []
                ang_min = float(scan_msg.angle_min) if scan_msg else -math.pi
                ang_inc = float(scan_msg.angle_increment) if scan_msg else (2.0 * math.pi) / 360.0
                geo = self.geo_mon.update(frame, (rx, ry, ryaw), ranges, angle_min=ang_min, angle_inc=ang_inc, amcl_cov=amcl_cov)

                if not is_user_cmd and not is_explore_scan and self.static_gate is not None and jpeg is not None:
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
                    user_instruction="" if is_explore_scan else instruction,
                )
                # Handle optional Phase 5 frontier-candidate ranking request before passive scan
                with self._lock:
                    rank_req = self._pending_rank_candidates
                    self._pending_rank_candidates = None
                if rank_req is not None and jpeg is not None:
                    cands_req, exp_sum = rank_req
                    choice_res = rank_frontier_candidates(self.vlm_client, jpeg, cands_req, exp_sum)
                    choice_res["timestamp"] = round(time.time(), 3)
                    with self._lock:
                        self._last_frontier_choice = choice_res
                    self.pub_scene.publish(
                        String(data=json.dumps({"frontier_choice": choice_res, "vlm_seq": self._vlm_call_count}, separators=(",", ":")))
                    )

                self._publish_status("inferring", f"Querying {self.args.backend}:{self.args.model}...", log=(self._last_vlm_mono == 0.0 or is_user_cmd))
                capture_mono = time.monotonic()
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
                # Preserve raw grounded furniture/person detections for collision avoidance EVEN when 2D LiDAR
                # shoots under a tabletop or between thin chair legs (while keeping semantic map strictly LiDAR-verified!).
                vlm_obstacles = []
                for ro in raw_objs:
                    if not isinstance(ro, dict):
                        continue
                    rlbl = str(ro.get("label", "") or "").strip().lower()
                    if rlbl not in ("chair", "table", "desk", "sofa", "couch", "stool", "bench", "cabinet", "bookshelf", "person"):
                        continue
                    try:
                        rconf = float(ro.get("confidence", 0.80) or 0.80)
                        rxn = max(0.0, min(1.0, float(ro.get("x_norm", 0.5) or 0.5)))
                        rdist = float(ro.get("approx_dist_m", 2.0) or 2.0)
                    except (TypeError, ValueError):
                        continue
                    if rconf < 0.65 or rdist > 3.5:
                        continue
                    vlm_obstacles.append(
                        {
                            "label": rlbl,
                            "x_norm": round(rxn, 3),
                            "approx_dist_m": round(rdist, 2),
                            "bbox_1000": ro.get("bbox_1000"),
                            "confidence": round(rconf, 3),
                        }
                    )
                verified_objs = verify_and_filter_vlm_objects(
                    raw_objs,
                    ranges,
                    angle_min=ang_min,
                    angle_inc=ang_inc,
                )
                rejected_n = max(0, len(raw_objs) - len(verified_objs))
                parsed["objects"] = verified_objs

                now_m = time.monotonic()
                capture_age_sec = max(0.0, now_m - capture_mono)
                _, rx_post, ry_post, ryaw_post = self._lookup_pose()
                capture_disp_m = math.hypot(rx_post - rx, ry_post - ry)
                capture_dyaw_deg = math.degrees(abs(math.atan2(math.sin(ryaw_post - ryaw), math.cos(ryaw_post - ryaw))))
                staleness_scale, is_stale_frame = compute_vlm_staleness_scale(
                    capture_age_sec, capture_disp_m, capture_dyaw_deg
                )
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
                            pers = classify_object_persistence(lbl)
                            vis_desc = (
                                extract_bbox_visual_descriptor(jpeg, obj.get("bbox_1000"), x_n)
                                if pers == "static"
                                else None
                            )
                            with self._lock:
                                if vis_desc is not None:
                                    loop_hit = self.visual_loop.check_revisit(
                                        lbl, (mx, my), vis_desc, self.sem_map.landmarks, time.time()
                                    )
                                    if loop_hit is not None:
                                        self.sem_map.visual_loop_anchors = list(self.visual_loop.anchors)
                                        se2 = self.visual_loop.estimate_current_alignment()
                                        self.get_logger().warning(
                                            f"[VISUAL LOOP CLOSURE] Matched {lbl} #{loop_hit['landmark_id']} "
                                            f"(sim={loop_hit['similarity']:.2f}, drift={loop_hit['drift_m']:.2f}m) | "
                                            f"SE2=({se2['dx']:+.2f}m, {se2['dy']:+.2f}m, {math.degrees(se2['dtheta_rad']):+.1f}deg, "
                                            f"pairs={se2['num_pairs']})"
                                        )
                                        map_changed = True
                                is_stationary_shot = (
                                    abs(float(act_v[0])) < 0.05
                                    and abs(float(act_v[1])) < 0.05
                                    and abs(float(act_v[2])) < 0.08
                                    and abs(float(imu.gyro_norm_rps)) < 0.12
                                )
                                obj_conf = float(obj.get("confidence", parsed.get("confidence", 0.82)) or 0.82) * staleness_scale
                                loc_conf_now = max(0.0, min(1.0, 1.0 - float(geo.u_geo)))
                                entry = self.sem_map.upsert_landmark(
                                    label=lbl,
                                    obj_xy=(mx, my),
                                    robot_xy=(rx, ry),
                                    confidence=obj_conf,
                                    state=obj_state,
                                    notes=str(obj.get("notes", "")),
                                    dist_source=dsrc,
                                    visual_desc=vis_desc,
                                    glass_suspect=bool(obj.get("glass_suspect", False)),
                                    door_state_source=str(obj.get("door_state_source", "")),
                                    door_material=str(obj.get("door_material", "")),
                                    stationary_confirm=is_stationary_shot,
                                )
                                if cat == "door":
                                    # Never let an ignored close-up closed misread on an already-OPEN door
                                    # poison BeliefStore with fake glass/closed evidence!
                                    if not entry.get("close_up_closed_ignored"):
                                        is_glass_vlm = (
                                            "glass" in lbl
                                            or bool(obj.get("glass_suspect", False))
                                            or str(obj.get("door_material", "")).strip().lower() == "glass"
                                        )
                                        vlm_door_st = "glass" if is_glass_vlm else (obj_state or "closed")
                                        bearing_cam = (0.5 - float(x_n)) * float(GO2_CAMERA_HFOV_RAD)
                                        lidar_r_door = (
                                            lookup_lidar_range_at_bearing(
                                                bearing_cam, ranges, angle_min=ang_min, angle_inc=ang_inc
                                            )
                                            if ranges
                                            else None
                                        )
                                        lidar_gap: Optional[bool] = None
                                        if ranges:
                                            if lidar_r_door is None or lidar_r_door > (dm + 0.65):
                                                lidar_gap = True
                                            elif lidar_r_door <= (dm + 0.35):
                                                lidar_gap = False
                                        self.belief_store.update_door(
                                            xy=(mx, my),
                                            vlm_state=vlm_door_st,
                                            vlm_conf=obj_conf,
                                            lidar_sees_gap=lidar_gap,
                                            loc_conf=loc_conf_now,
                                            blur_blocked=bool(imu.blur_gate_blocked),
                                            robot_xy=(rx, ry),
                                            approach_xy=(rx, ry),
                                        )
                                else:
                                    self.belief_store.update_object(
                                        label=lbl,
                                        category=cat,
                                        xy=(mx, my),
                                        vlm_conf=obj_conf,
                                        loc_conf=loc_conf_now,
                                        blur_blocked=bool(imu.blur_gate_blocked),
                                        dist_source=dsrc,
                                    )
                            is_pending = bool(entry.get("pending_confirmation"))
                            if is_pending:
                                pending_tags.append(
                                    f"{lbl}[{entry.get('observations', 1)}/{self.args.min_confirm_obs}?]@({mx:+.2f},{my:+.2f})"
                                )
                            else:
                                if obj.get("glass_suspect"):
                                    self.get_logger().warning(
                                        f"[DOOR/GLASS-SUSPECT] VLM saw door(closed) at ({mx:+.2f},{my:+.2f}) "
                                        f"(est={ap_d}m) while LiDAR sees through jambs — keeping CLOSED + glass_suspect=True!"
                                    )
                                if entry.get("close_up_closed_ignored"):
                                    self.get_logger().warning(
                                        f"[DOOR/KEEP-OPEN] Ignored close-up VLM door(closed) on already-OPEN door #{entry['id']} "
                                        f"at {entry['position_xy']} (robot dist={math.hypot(rx - entry['position_xy'][0], ry - entry['position_xy'][1]):.2f}m)."
                                    )
                                if entry.get("open_flip_pending"):
                                    self.get_logger().info(
                                        f"[DOOR/VERIFY-OPEN] Holding closed->open change on door #{entry['id']} at {entry['position_xy']} "
                                        "(1/2 — awaiting 2nd verified open sighting before flipping map state)."
                                    )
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
                            h_conf = float(hz.get("confidence", 0.8) or 0.8)
                            self.sem_map.upsert_hazard_zone(
                                hazard_type=htype,
                                center_xy=(mx, my),
                                severity=h_conf,
                                source="vlm_detected",
                                note=f"VLM detected at ~{dm:.1f}m",
                            )
                            if "glass" in htype and not is_stale_frame:
                                loc_conf_hz = max(0.0, min(1.0, 1.0 - float(geo.u_geo)))
                                self.belief_store.update_door(
                                    xy=(mx, my),
                                    vlm_state="glass",
                                    vlm_conf=h_conf * staleness_scale,
                                    lidar_sees_gap=True,
                                    loc_conf=loc_conf_hz,
                                    blur_blocked=bool(imu.blur_gate_blocked),
                                    robot_xy=(rx, ry),
                                    approach_xy=(rx, ry),
                                )
                        map_changed = True

                if map_changed:
                    with self._lock:
                        self.sem_map.save()
                if map_changed or is_explore_scan:
                    self._publish_fused_map_cb()

                dec = self.cog_engine.step(imu, None, geo, parsed, 0.0, 0.0)
                if close_person_m is not None and close_person_m < 1.8 and dec.action == "CONTINUE_AUTONOMOUS":
                    dec.action = "SLOW_CAUTIOUS"

                room_type = str(parsed.get("room_type", "unknown") or "unknown")
                known_open_doors = [
                    {
                        "id": int(lm["id"]),
                        "position_xy": list(lm["position_xy"]),
                        "pos": list(lm["position_xy"]),
                        "approach_xy": list(lm.get("approach_xy") or lm["position_xy"]),
                        "state": str(lm.get("state", "open")),
                    }
                    for lm in self.sem_map.landmarks
                    if str(lm.get("category") or classify_object_category(str(lm.get("label", "")))).lower() == "door"
                    and str(lm.get("state", "")).lower() == "open"
                ]
                known_closed_doors = [
                    {
                        "id": int(lm["id"]),
                        "position_xy": list(lm["position_xy"]),
                        "pos": list(lm["position_xy"]),
                        "label": str(lm.get("label", "door")),
                        "state": str(lm.get("state", "closed")),
                        "glass_suspect": bool(lm.get("glass_suspect", False)),
                    }
                    for lm in self.sem_map.landmarks
                    if str(lm.get("category") or classify_object_category(str(lm.get("label", "")))).lower() == "door"
                    and str(lm.get("state", "")).lower() != "open"
                ]
                scene_payload = {
                    "vlm_seq": call_num,
                    "timestamp": round(time.time(), 3),
                    "latency_ms": resp.latency_ms,
                    "avg_latency_ms": round(avg_lat_ms, 1),
                    "model": resp.model,
                    "room_type": room_type,
                    "pose": {"frame": frame, "x": geo.x, "y": geo.y, "yaw": geo.yaw},
                    "loc_conf": round(max(0.0, min(1.0, 1.0 - float(dec.u_geo))), 3),
                    "motion_conf": round(max(0.0, min(1.0, 1.0 - float(dec.u_imu))), 3),
                    "uncertainty": {"u_imu": dec.u_imu, "u_geo": dec.u_geo, "u_sem": dec.u_sem},
                    "beliefs": self.belief_store.snapshot(),
                    "frontier_choice": self._last_frontier_choice,
                    "frame_stale": bool(is_stale_frame),
                    "disagreement": dec.disagreement,
                    "conflict_type": dec.conflict_type,
                    "modality_weights": {"imu": dec.modality_weights[0], "lidar": dec.modality_weights[1], "vlm": dec.modality_weights[2]},
                    "risk_prob": dec.risk_prob,
                    "cognitive_action": dec.action,
                    "scene_summary": parsed.get("scene_summary", ""),
                    "answer": parsed.get("answer", ""),
                    "projected_objects": projected_objs,
                    "vlm_obstacles": vlm_obstacles,
                    "known_open_doors": known_open_doors,
                    "known_closed_doors": known_closed_doors,
                    "pending_hold_count": len(pending_tags),
                    "num_landmarks": len(self.sem_map.landmarks),
                    "floor_path": parsed.get("floor_path"),
                    "pathways": self.sem_map.pathways,
                    "room_zones": self.sem_map.room_zones,
                    "visual_alignment": self.visual_loop.estimate_current_alignment(),
                    "hazards": parsed.get("hazards") or [],
                }
                if rclpy.ok() and not self._stop_event.is_set():
                    s_msg = String()
                    s_msg.data = json.dumps(scene_payload)
                    self.pub_scene.publish(s_msg)

                # Stage timestamped VLM & cognitive oversight event (archived only upon map save)
                try:
                    fp_raw = parsed.get("floor_path") or {}
                    append_jsonl(
                        DEFAULT_STAGING_DIR / "vlm_events.jsonl",
                        {
                            "vlm_seq": call_num,
                            "model": resp.model,
                            "latency_ms": resp.latency_ms,
                            "avg_latency_ms": round(avg_lat_ms, 1),
                            "room_type": room_type,
                            "pose": {"frame": frame, "x": round(geo.x, 3), "y": round(geo.y, 3), "yaw": round(geo.yaw, 3)},
                            "uncertainty": {"u_imu": dec.u_imu, "u_geo": dec.u_geo, "u_sem": dec.u_sem},
                            "disagreement": dec.disagreement,
                            "conflict_type": dec.conflict_type,
                            "modality_weights": list(dec.modality_weights),
                            "risk_prob": dec.risk_prob,
                            "cognitive_action": dec.action,
                            "confirmed_objects": [
                                {"label": o["label"], "state": o.get("state", ""), "map_xy": o["map_xy"], "dist_m": round(float(o["dist_m"]), 2)}
                                for o in projected_objs
                            ],
                            "lidar_rejected": rejected_n,
                            "floor_path_area_frac": fp_raw.get("polygon_area_fraction") if isinstance(fp_raw, dict) else None,
                            "hazards": parsed.get("hazards") or [],
                            "scene_summary": parsed.get("scene_summary", ""),
                        },
                    )
                except OSError:
                    pass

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

                if is_visual_search:
                    self._handle_visual_search_result(
                        projected_objs, vlm_obstacles, (rx, ry, ryaw), ranges, ang_min, ang_inc, geo, imu, dec
                    )
                elif is_user_cmd:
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

        if vlm_action == "navigate_landmark" or any(k in instruction.lower() for k in ("go to", "navigate", "visit", "move to", "walk to", "head to", "drive to", "take me to", "return to")):
            query = str(target or instruction)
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
        self._advance_mission_queue()

    def _handle_visual_search_result(
        self,
        projected_objs: List[Dict[str, Any]],
        vlm_obstacles: List[Dict[str, Any]],
        robot_pose: Tuple[float, float, float],
        ranges: List[float],
        ang_min: float,
        ang_inc: float,
        geo: GeoStatus,
        imu: IMUStatus,
        dec,
    ) -> None:
        with self._lock:
            search = dict(self._active_search) if self._active_search is not None else None
        if search is None:
            return

        target = str(search["target"]).lower()
        state_filter = search.get("state_filter")
        rx, ry, ryaw = robot_pose

        # 1. Check live detections in this frame (both LiDAR-confirmed projected_objects and raw grounded vlm_obstacles)
        matches: List[Tuple[float, float, float, str]] = []  # (dist_m, mx, my, label)
        for obj in projected_objs:
            lbl = str(obj.get("label", "")).lower()
            st = str(obj.get("state", "")).lower()
            if (target == "door" and "door" not in lbl) or (target != "door" and lbl != target):
                continue
            if state_filter and st != state_filter:
                continue
            mx, my = float(obj["map_xy"][0]), float(obj["map_xy"][1])
            matches.append((math.hypot(mx - rx, my - ry), mx, my, f"{st} {lbl}".strip() if st else lbl))

        if not matches and state_filter is None:
            for ro in vlm_obstacles:
                lbl = str(ro.get("label", "")).lower()
                if lbl != target:
                    continue
                mx, my, dm, _ = project_vlm_object_to_map(
                    float(ro.get("x_norm", 0.5)),
                    ro.get("approx_dist_m"),
                    robot_pose,
                    ranges,
                    angle_min=ang_min,
                    angle_inc=ang_inc,
                    prefer_lidar=True,
                )
                matches.append((dm, mx, my, lbl))

        if matches:
            matches.sort(key=lambda t: t[0])
            dist_m, mx, my, desc = matches[0]
            with self._lock:
                self._active_search = None
            standoff = float(search.get("standoff_m", 1.15))
            raw_gx, raw_gy, raw_yaw = compute_station_approach_pose((mx, my), (rx, ry), standoff_meters=standoff)
            sx, sy, syaw, _ = resolve_safe_station_goal(raw_gx, raw_gy, raw_yaw, self.map_yaml)
            self._log_mission_event("visual_search_found", target=desc, map_xy=[round(mx, 3), round(my, 3)], dist_m=round(dist_m, 2))
            self._publish_status(
                "mission",
                f"Found {desc} at ({mx:+.2f}, {my:+.2f}) (~{dist_m:.1f}m away) — approaching safely ({standoff:.2f}m standoff)!",
                log=True,
            )
            if search.get("approach", True):
                self._dispatch_or_escalate_goal(
                    {"source": "visual_search", "label": f"nearest {desc}", "x": sx, "y": sy, "yaw": syaw},
                    geo,
                    imu,
                    dec,
                )
            else:
                self._advance_mission_queue()
            return

        # 2. Not visible in this heading -> rotate +90 deg via Nav2 to sweep up to 360 deg!
        attempts = int(search.get("attempts", 0)) + 1
        max_att = int(search.get("max_attempts", 4))
        if attempts < max_att:
            with self._lock:
                if self._active_search is not None:
                    self._active_search["attempts"] = attempts
            next_yaw = math.atan2(math.sin(ryaw + math.pi * 0.5), math.cos(ryaw + math.pi * 0.5))
            self._publish_status(
                "mission",
                f"No {target} visible here (sweep {attempts}/{max_att}) — rotating +90° to look around...",
                log=True,
            )
            self._dispatch_goal_pose(rx, ry, next_yaw, f"visual_search_sweep_{attempts}", is_search_turn=True)
            return

        # 3. Full 360 deg checked -> fallback to recent semantic_map people/landmarks before giving up!
        with self._lock:
            self._active_search = None
            now_u = time.time()
            fallback_goal: Optional[Dict[str, Any]] = None
            if target == "person":
                recent_ppl = [p for p in self.sem_map.people if (now_u - float(p.get("last_seen_unix", 0.0))) <= 180.0]
                if recent_ppl:
                    p0 = min(recent_ppl, key=lambda p: math.hypot(float(p["position_xy"][0]) - rx, float(p["position_xy"][1]) - ry))
                    px, py = float(p0["position_xy"][0]), float(p0["position_xy"][1])
                    rgx, rgy, ryaw_g = compute_station_approach_pose((px, py), (rx, ry), standoff_meters=1.15)
                    sx, sy, syaw, _ = resolve_safe_station_goal(rgx, rgy, ryaw_g, self.map_yaml)
                    fallback_goal = {"source": "semantic_people_fallback", "label": "last seen person", "x": sx, "y": sy, "yaw": syaw}
            else:
                q_fb = f"nearest {state_filter + ' ' if state_filter else ''}{target}"
                fallback_goal = self.sem_map.find_goal(q_fb, robot_pose=robot_pose)

        if fallback_goal is not None:
            self._publish_status(
                "mission",
                f"No live {target} in 360° view — using mapped fallback '{fallback_goal['label']}'.",
                log=True,
            )
            self._dispatch_or_escalate_goal(fallback_goal, geo, imu, dec)
            return

        self._publish_status(
            "mission",
            f"Completed 360° visual search — no {target} spotted nearby.",
            log=True,
        )
        self._trigger_step_fallback_or_advance(f"No {target} found in 360° view")

    def _try_execute_nav_query(self, query: str, geo: GeoStatus, imu: IMUStatus, dec, answer_hint: str = "") -> None:
        goal = self.sem_map.find_goal(query, robot_pose=(geo.x, geo.y, geo.yaw))
        if goal is None:
            avail = self.sem_map.list_navigable_goals()
            avail_hint = (" Available targets: " + ", ".join(avail[:8])) if avail else ""
            self._publish_status("goal_not_found", f"Unknown landmark '{query}'.{avail_hint}".strip(), log=True)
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
                    f"Planned path to '{goal['label']}' crosses '{hz0['hazard_type']}' "
                    f"(source={hz0['source']}, center={hz0['center_xy']}). "
                    "Human intervention requested: is this area safe for Go2 to proceed? "
                    "Reply 'a' (approve & go), 'o' (mark safe & clear hazard), 'h' (confirm hazard & hold), or 'hold'."
                ),
                hazard_xy=tuple(hz0["center_xy"]),
                hazard_type=str(hz0["hazard_type"]),
            )
            self._publish_status("awaiting_human", f"Path to '{goal['label']}' crosses '{hz0['hazard_type']}' — awaiting human confirmation ('a' approve, 'o' safe, 'h' hazard, 'hold').", log=True)
            return

        self._dispatch_goal_pose(float(goal["x"]), float(goal["y"]), float(goal["yaw"]), str(goal["label"]))

    def _cancel_active_navigation(self) -> None:
        self._rel_motion_cancel.set()
        with self._lock:
            gh = self._active_nav_goal_handle
            lbl = self._active_nav_label
            self._active_nav_goal_handle = None
            self._active_nav_label = ""
            self._active_nav_is_search_turn = False
            self._mission_queue = []
            self._mission_total = 0
            self._mission_idx = 0
            self._active_step_fallback = None
            self._active_search = None
        if gh is not None:
            try:
                gh.cancel_goal_async()
            except Exception:
                pass
        # Publish immediate zero Twist safety stop
        self.pub_cmd_vel.publish(Twist())
        self._log_mission_event("mission_canceled", label=lbl)
        self._publish_status("nav_canceled", f"Stopped robot and canceled active goal/mission{(' (' + lbl + ')') if lbl else ''}.", log=True)

    def _dispatch_goal_pose(self, x: float, y: float, yaw: float, label: str, *, is_search_turn: bool = False) -> None:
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

        # Cancel any previous active Nav2 goal before dispatching the new one
        with self._lock:
            prev_gh = self._active_nav_goal_handle
            self._active_nav_goal_handle = None
            self._active_nav_label = label
            self._active_nav_is_search_turn = bool(is_search_turn)
            self._last_nav_fb_mono = 0.0
        if prev_gh is not None:
            try:
                prev_gh.cancel_goal_async()
            except Exception:
                pass

        if self._nav_client is not None and NavigateToPose is not None and self._nav_client.wait_for_server(timeout_sec=1.5):
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = msg
            if not is_search_turn:
                self._log_mission_event("nav_dispatch", label=label, target_xy=[round(x, 3), round(y, 3)], yaw=round(yaw, 3))
                self._publish_status(
                    "navigating",
                    f"Sending Nav2 NavigateToPose -> '{label}' ({x:+.2f}, {y:+.2f}, yaw={yaw:+.2f})...",
                    log=True,
                )
            fut = self._nav_client.send_goal_async(goal_msg, feedback_callback=self._on_nav_feedback)
            fut.add_done_callback(lambda f, lbl=label, gx=x, gy=y, sturn=is_search_turn: self._on_nav_goal_response(f, lbl, gx, gy, sturn))
            return

        # Fallback to /goal_pose topic when Nav2 action server is not yet ready
        self.pub_goal.publish(msg)
        self.get_logger().warning(
            "Nav2 /navigate_to_pose action server not ready — verify launch_go2_nav.sh is active; published fallback /goal_pose."
        )
        self._publish_status(
            "navigating",
            f"Dispatched fallback /goal_pose -> '{label}' ({x:+.2f}, {y:+.2f}, yaw={yaw:+.2f}).",
            log=True,
        )

    def _on_nav_goal_response(self, future, label: str, x: float, y: float, is_search_turn: bool = False) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            self._publish_status("nav_failed", f"Nav2 goal dispatch error for '{label}': {exc}", log=True)
            return
        if not goal_handle or not goal_handle.accepted:
            self._publish_status(
                "nav_failed",
                f"Nav2 REJECTED goal '{label}' ({x:+.2f}, {y:+.2f}) — check AMCL localization or costmap obstacles.",
                log=True,
            )
            return
        with self._lock:
            self._active_nav_goal_handle = goal_handle
            self._active_nav_label = label
        if not is_search_turn:
            self._publish_status("navigating", f"Nav2 ACCEPTED '{label}' ({x:+.2f}, {y:+.2f}) — robot navigating!", log=True)
        res_fut = goal_handle.get_result_async()
        res_fut.add_done_callback(lambda f, lbl=label, sturn=is_search_turn: self._on_nav_result(f, lbl, sturn))

    def _on_nav_feedback(self, feedback_msg) -> None:
        now_m = time.monotonic()
        if (now_m - self._last_nav_fb_mono) < 3.0:
            return
        self._last_nav_fb_mono = now_m
        try:
            dist_rem = float(feedback_msg.feedback.distance_remaining)
            with self._lock:
                lbl = self._active_nav_label or "goal"
                if self._active_nav_is_search_turn:
                    return
            self._publish_status("nav_progress", f"Navigating to '{lbl}' — {dist_rem:.2f}m remaining.", log=True)
        except Exception:
            pass

    def _on_nav_result(self, future, label: str, is_search_turn: bool = False) -> None:
        with self._lock:
            self._active_nav_goal_handle = None
        try:
            res = future.result()
            status = int(res.status)
        except Exception as exc:
            self._publish_status("nav_failed", f"Nav2 result error for '{label}': {exc}", log=True)
            return
        if GoalStatus is not None and status == GoalStatus.STATUS_SUCCEEDED:
            if is_search_turn:
                with self._lock:
                    if self._active_search is not None:
                        self._pending_task = ("__VISUAL_SEARCH__", False)
                self._vlm_wake.set()
                return
            self._log_mission_event("nav_arrived", label=label)
            with self._lock:
                self._active_step_fallback = None
            self._publish_status("arrived", f"Arrived at '{label}'!", log=True)
            self._advance_mission_queue()
        elif GoalStatus is not None and status == GoalStatus.STATUS_CANCELED:
            self._log_mission_event("nav_canceled", label=label)
            self._publish_status("nav_canceled", f"Navigation to '{label}' was canceled.", log=True)
        else:
            if is_search_turn:
                # Even if in-place Nav2 turn aborted, still inspect current camera view!
                with self._lock:
                    if self._active_search is not None:
                        self._pending_task = ("__VISUAL_SEARCH__", False)
                self._vlm_wake.set()
                return
            self._log_mission_event("nav_failed", label=label, status=status)
            self._publish_status(
                "nav_failed",
                f"Navigation to '{label}' failed (Nav2 status={status}) — path may be blocked or goal inside obstacle.",
                log=True,
            )
            self._trigger_step_fallback_or_advance(f"Navigation to '{label}' failed")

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
        if not rclpy.ok() or self._stop_event.is_set():
            return
        now = self.get_clock().now().to_msg()
        arr = MarkerArray()

        with self._lock:
            dec = self._last_decision
            geo = self._last_geo
            inferring = self._inferring
            vlm_parsed = self._last_vlm_parsed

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

            # 2c. Floating object label above the box top (eye-level high-contrast label for open/closed doors)
            txt = Marker()
            txt.header.stamp = now
            txt.header.frame_id = m_frame
            txt.ns = "vlm_landmark_label"
            txt.id = lid * 10 + 2
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = px
            txt.pose.position.y = py
            txt.pose.position.z = 1.05 if cat == "door" else (cz + 0.5 * sz + 0.18)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.22 if cat == "door" else 0.16
            if cat == "door":
                if st == "open":
                    txt.color.r, txt.color.g, txt.color.b, txt.color.a = 0.20, 1.0, 0.45, 1.0
                    txt.text = f"DOOR: OPEN ({px:+.1f},{py:+.1f})"
                else:
                    txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 0.35, 0.30, 1.0
                    txt.text = f"DOOR: CLOSED ({px:+.1f},{py:+.1f})"
            elif pers == "temporary":
                txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 0.90, 0.45, 1.0
                txt.text = f"{lbl} [TEMP] ({px:+.1f},{py:+.1f})"
            else:
                txt.color.r, txt.color.g, txt.color.b, txt.color.a = 0.98, 0.99, 1.0, 1.0
                st_str = f" [{st.upper()}]" if st else ""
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

        # 4b. Straight Office Pathways (thin, compact, de-cluttered corridor centerlines — top 6 verified corridors only)
        verified_pws = [
            pw for pw in list(self.sem_map.pathways)
            if int(pw.get("observations", 1)) >= 2 and float(pw.get("length_m", 0.0)) >= 3.0
        ]
        verified_pws.sort(key=lambda pw: (int(pw.get("observations", 1)), float(pw.get("length_m", 0.0))), reverse=True)
        for pw in verified_pws[:6]:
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
            line.scale.x = 0.035
            line.color.r, line.color.g, line.color.b, line.color.a = 0.12, 0.90, 0.65, 0.55
            line.points = [Point(x=sx, y=sy, z=0.04), Point(x=ex, y=ey, z=0.04)]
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
            arrow.pose.position.z = 0.06
            qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, pyaw)
            arrow.pose.orientation.x, arrow.pose.orientation.y, arrow.pose.orientation.z, arrow.pose.orientation.w = qx, qy, qz, qw
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.28, 0.05, 0.05
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.12, 0.90, 0.65, 0.72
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
            pwtxt.pose.position.z = 0.30
            pwtxt.pose.orientation.w = 1.0
            pwtxt.scale.z = 0.12
            pwtxt.color.r, pwtxt.color.g, pwtxt.color.b, pwtxt.color.a = 0.55, 0.98, 0.80, 0.78
            pwtxt.text = f"Corridor ({float(pw.get('length_m', 0.0)):.0f}m)"
            arr.markers.append(pwtxt)

        # 5. Visual-Semantic Loop Closure Links (Gold lines connecting drifted revisit -> anchor landmark)
        if self.visual_loop.anchors:
            vlink = Marker()
            vlink.header.stamp = now
            vlink.header.frame_id = m_frame
            vlink.ns = "soma_visual_loop"
            vlink.id = 1
            vlink.type = Marker.LINE_LIST
            vlink.action = Marker.ADD
            vlink.pose.orientation.w = 1.0
            vlink.scale.x = 0.04
            vlink.color.r, vlink.color.g, vlink.color.b, vlink.color.a = 1.0, 0.85, 0.15, 0.90
            pts = []
            for a in list(self.visual_loop.anchors):
                ax, ay = float(a["anchor_xy"][0]), float(a["anchor_xy"][1])
                ox, oy = float(a["observed_xy"][0]), float(a["observed_xy"][1])
                pts.append(Point(x=ax, y=ay, z=0.90))
                pts.append(Point(x=ox, y=oy, z=0.90))
            vlink.points = pts
            arr.markers.append(vlink)

        # 6. Dynamic Felt-IMU & VLM Hazard Zones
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

        # 6. Live 3D VLM navigable floor_path directional arrow on the SLAM map
        fp_ray = compute_vlm_floor_path_ray(
            (float(geo.x), float(geo.y), float(geo.yaw)),
            (vlm_parsed or {}).get("floor_path") if isinstance(vlm_parsed, dict) else None,
        )
        fp_arrow = Marker()
        fp_arrow.header.stamp = now
        fp_arrow.header.frame_id = m_frame
        fp_arrow.ns = "vlm_floor_path"
        fp_arrow.id = 1
        fp_arrow.type = Marker.ARROW
        fp_lbl = Marker()
        fp_lbl.header.stamp = now
        fp_lbl.header.frame_id = m_frame
        fp_lbl.ns = "vlm_floor_path"
        fp_lbl.id = 2
        fp_lbl.type = Marker.TEXT_VIEW_FACING
        if fp_ray is not None:
            fp_arrow.action = Marker.ADD
            fp_arrow.points = [
                Point(x=float(fp_ray["start_xy"][0]), y=float(fp_ray["start_xy"][1]), z=0.06),
                Point(x=float(fp_ray["end_xy"][0]), y=float(fp_ray["end_xy"][1]), z=0.06),
            ]
            fp_arrow.scale.x = 0.14  # shaft diameter
            fp_arrow.scale.y = 0.30  # head diameter
            fp_arrow.scale.z = 0.35  # head length
            fp_arrow.color.r, fp_arrow.color.g, fp_arrow.color.b, fp_arrow.color.a = 0.05, 0.85, 0.95, 0.85
            fp_lbl.action = Marker.ADD
            fp_lbl.pose.position.x = float(fp_ray["end_xy"][0])
            fp_lbl.pose.position.y = float(fp_ray["end_xy"][1])
            fp_lbl.pose.position.z = 0.28
            fp_lbl.pose.orientation.w = 1.0
            fp_lbl.scale.z = 0.15
            fp_lbl.color.r, fp_lbl.color.g, fp_lbl.color.b, fp_lbl.color.a = 0.25, 0.95, 1.0, 0.95
            fp_lbl.text = f"VLM FLOOR PATH ({fp_ray['area_pct']:.0f}%)"
        else:
            fp_arrow.action = Marker.DELETE
            fp_lbl.action = Marker.DELETE
        arr.markers.append(fp_arrow)
        arr.markers.append(fp_lbl)

        try:
            self.pub_markers.publish(arr)
            self.pub_aruco_markers_mirror.publish(arr)
        except Exception:
            pass

    def _publish_fused_map_cb(self) -> None:
        with self._lock:
            src = self._map_msg
            # Only pass open-door landmarks to fuse_lidar_vlm_occupancy_grid; solid closed doors
            # are already mapped by LiDAR /scan, while LiDAR-invisible glass doors are stamped
            # strictly from BeliefStore.confirmed_glass_doors (p_glass > 0.65, min_vlm_obs >= 2)!
            landmarks = [
                lm
                for lm in self.sem_map.landmarks
                if str(lm.get("category") or classify_object_category(str(lm.get("label", "")))).lower() != "door"
                or str(lm.get("state", "")).strip().lower() == "open"
            ]
            # Keep transient imu_felt tilt/slip blips in semantic_map/markers only so a single
            # doorway-threshold step never paints a permanent lethal plug inside an open doorway!
            hazards = [
                hz for hz in self.sem_map.hazard_zones
                if str(hz.get("source", "")).strip().lower() != "imu_felt"
            ]
            pathways = list(self.sem_map.pathways)
            belief_v_walls = [
                {
                    "active": True,
                    "center_xy": list(b.xy),
                    "normal_yaw": (
                        math.atan2(b.xy[1] - b.approach_xy[1], b.xy[0] - b.approach_xy[0])
                        if b.approach_xy is not None
                        else 0.0
                    ),
                    "width_m": 2.00,
                }
                for b in self.belief_store.confirmed_glass_doors(p_glass_thresh=0.65, min_vlm_obs=2)
            ]
            traversed_snapshot = list(self._traversed_poses_xy)
        if src is None or src.info.width == 0 or src.info.height == 0:
            return
        try:
            p_frame_t, r_xt, r_yt, _ = self._lookup_pose()
            if p_frame_t == "map":
                with self._lock:
                    if not self._traversed_poses_xy or math.hypot(
                        r_xt - self._traversed_poses_xy[-1][0], r_yt - self._traversed_poses_xy[-1][1]
                    ) >= 0.40:
                        self._traversed_poses_xy.append((round(r_xt, 2), round(r_yt, 2)))
                        if len(self._traversed_poses_xy) > 600:
                            self._traversed_poses_xy = self._traversed_poses_xy[-600:]
                        traversed_snapshot = list(self._traversed_poses_xy)
        except Exception:
            pass
        fused_data, _ = fuse_lidar_vlm_occupancy_grid(
            src.data,
            int(src.info.width),
            int(src.info.height),
            float(src.info.resolution),
            (float(src.info.origin.position.x), float(src.info.origin.position.y)),
            landmarks,
            hazards,
            pathways=pathways,
            virtual_walls=belief_v_walls,
            paint_furniture=False,
            traversed_xy=traversed_snapshot,
        )
        # Keep Go2's live physical footprint free on /go2/fused_map: clear <= 0.22 m inner belly
        # unconditionally (removes stray < min_laser_range raw speckles), and clear VLM-only stamps
        # out to 0.32 m while preserving real raw SLAM walls beside Go2's shoulders.
        try:
            p_frame, r_x, r_y, _ = self._lookup_pose()
            if p_frame == "map":
                clear_robot_footprint_on_fused_grid(
                    fused_data,
                    src.data,
                    int(src.info.width),
                    int(src.info.height),
                    float(src.info.resolution),
                    (float(src.info.origin.position.x), float(src.info.origin.position.y)),
                    (float(r_x), float(r_y)),
                    inner_radius_m=0.22,
                    outer_radius_m=0.32,
                )
        except Exception:
            pass
        out = OccupancyGrid()
        out.header = src.header
        out.header.stamp = self.get_clock().now().to_msg()
        out.info = src.info
        out.data = fused_data
        if not rclpy.ok() or self._stop_event.is_set():
            return
        try:
            self.pub_fused_map.publish(out)
        except Exception:
            pass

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
    p.add_argument("--cmd-vel-topic", default="", help="Velocity output topic (default: /cmd_vel_nav in map mode, /cmd_vel otherwise)")
    p.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = Go2SomaVLMNode(args)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    rc = 0
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        import traceback
        rc = 1
        try:
            node.get_logger().error(f"Fatal unhandled exception in go2_vlm_node: {exc}\n{traceback.format_exc()}")
        except Exception:
            traceback.print_exc()
    finally:
        node._rel_motion_cancel.set()
        node._stop_event.set()
        try:
            node.pub_cmd_vel.publish(Twist())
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
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
