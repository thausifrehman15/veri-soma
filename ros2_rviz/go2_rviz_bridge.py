#!/usr/bin/env python3
"""ROS 2 Humble bridge for Unitree Go2 SLAM, ArUco station capture, RViz2, and Nav2.

Subscribes natively to ROS 2 Unitree Go2 topics on enP8p1s0 (no CycloneDDS domain collision!):
  - /utlidar/cloud        -> /go2/lidar/points (PointCloud2) + /scan (360-deg LaserScan for SLAM/Nav2)
  - /lf/sportmodestate    -> TF odom -> base_link + /go2/odom
  - /lf/lowstate          -> /joint_states (animates all 12 legs of the Go2 URDF live)
  - /cmd_vel              -> isolated go2_motion_worker.py -> SportClient.Move (when --enable-cmd-vel)

Streams built-in Go2 front camera via isolated subprocess (go2_camera_worker.py):
  - /go2/camera/image_raw
  - /go2/camera/aruco_image (with ArUco boxes, IDs, distances)
  - /go2/aruco_markers (MarkerArray pinned in the SLAM map frame)
  - Auto-saves captured ArUco station poses to --stations-yaml (default: maps/stations.yaml)
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Set

import cv2
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Time as BuiltinTime
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TransformStamped, Twist, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time as RclTime
from sensor_msgs.msg import CompressedImage, Image, Imu, JointState, LaserScan, PointCloud2, PointField
from std_msgs.msg import Int32, String
from std_srvs.srv import Empty as EmptySrv, Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.aruco_navigation import ArUcoDetector
from backend.unitree_base import HeadingHoldController
from backend.unitree_camera import decode_jpeg_bgr
from backend.unitree_lidar import parse_pointcloud2
from ros2_rviz.aruco_docking import compute_marker_lateral_offset
from ros2_rviz.global_localizer import (
    OccupancyGridGlobalLocalizer,
    should_relocalize_from_aruco_drift,
)

GO2_JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
GO2_DEFAULT_JOINTS = [
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
    0.0, 0.8, -1.5,
]

# Static sensor mount offsets in base_link frame (matching ros2_rviz/go2_robot.urdf)
LIDAR_OFFSET_IN_BASE = np.array([0.289, 0.0, -0.047], dtype=np.float32)
CAM_OFFSET_IN_BASE = np.array([0.300, 0.0, 0.030], dtype=np.float32)

# Axis-aligned bounding box in base_link covering Go2's legs, feet, trunk, head & top mounts.
# Points inside this box are stripped from both /scan and /go2/lidar/points so the robot does
# not see its own body/legs in the LiDAR view or SLAM map.
GO2_SELF_FILTER_BOUNDS = (
    (-0.48, 0.48),  # x_min, x_max (rear legs to front head/swinging front paws during trotting)
    (-0.32, 0.32),  # y_min, y_max (right leg to left leg)
    (-0.50, 0.40),  # z_min, z_max (feet/ground under belly to top payload)
)


def filter_robot_self_points(
    pts_base: np.ndarray,
    x_bounds: tuple[float, float] = GO2_SELF_FILTER_BOUNDS[0],
    y_bounds: tuple[float, float] = GO2_SELF_FILTER_BOUNDS[1],
    z_bounds: tuple[float, float] = GO2_SELF_FILTER_BOUNDS[2],
) -> np.ndarray:
    """Remove LiDAR returns hitting Go2's own legs, trunk, head, and mounted top hardware."""
    if pts_base is None or pts_base.ndim != 2 or pts_base.shape[1] < 3 or pts_base.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)
    in_body = (
        (pts_base[:, 0] >= x_bounds[0]) & (pts_base[:, 0] <= x_bounds[1])
        & (pts_base[:, 1] >= y_bounds[0]) & (pts_base[:, 1] <= y_bounds[1])
        & (pts_base[:, 2] >= z_bounds[0]) & (pts_base[:, 2] <= z_bounds[1])
    )
    return pts_base[~in_body]


def should_gate_scan_for_slam(
    roll_rad: float,
    pitch_rad: float,
    *,
    max_tilt_deg: float = 10.0,
) -> bool:
    """Return True when body roll/pitch is too large for planar 2D /scan projection (prevents tilted floor ghosts)."""
    return (
        abs(math.degrees(float(roll_rad))) > float(max_tilt_deg)
        or abs(math.degrees(float(pitch_rad))) > float(max_tilt_deg)
    )


def extract_wall_points_odom(
    pts_odom: np.ndarray,
    robot_z: float,
    rel_z_min: float = -0.16,
    rel_z_max: float = 1.50,
) -> np.ndarray:
    """Strip (0,0,0) padding from /utlidar/cloud_deskewed and keep wall hits relative to robot_z.

    Filtering relative to robot_z (instead of hardcoded absolute z >= 0.06) prevents vertical
    L1 odometry drift from dropping all wall points and starving /scan -> AMCL map->odom TF.
    """
    if pts_odom is None or pts_odom.ndim != 2 or pts_odom.shape[1] < 3 or pts_odom.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)
    non_zero = (pts_odom[:, 0] * pts_odom[:, 0] + pts_odom[:, 1] * pts_odom[:, 1] + pts_odom[:, 2] * pts_odom[:, 2]) > 1e-6
    z_lo = float(robot_z) + float(rel_z_min)
    z_hi = float(robot_z) + float(rel_z_max)
    mask = non_zero & (pts_odom[:, 2] >= z_lo) & (pts_odom[:, 2] <= z_hi)
    return pts_odom[mask]


def detect_overhead_canopy(
    pts_base: np.ndarray,
    *,
    x_min: float = 0.10,
    x_max: float = 1.05,
    y_half: float = 0.26,
    z_min: float = 0.14,
    z_max: float = 0.82,
    min_pts: int = 10,
    max_z_std: float = 0.12,
    min_span_m: float = 0.22,
) -> Dict[str, Any]:
    """Detect low horizontal overhanging tabletops/desks/shelves directly above/ahead of Go2 in base_link.

    Distinguishes overhanging canopies (tight z_std <= 0.12m, clear beneath at leg height) from vertical walls
    (broad vertical spread + dense hits in the lower center lane) and high door headers (> 0.82m above base_link).
    """
    empty: Dict[str, Any] = {"overhead_blocked": False, "min_x_m": 9.9, "mean_z_m": 0.0, "pts": 0}
    if pts_base is None or pts_base.ndim != 2 or pts_base.shape[1] < 3 or pts_base.shape[0] < min_pts:
        return empty
    in_xy = (
        (pts_base[:, 0] >= float(x_min))
        & (pts_base[:, 0] <= float(x_max))
        & (np.abs(pts_base[:, 1]) <= float(y_half))
    )
    canopy = pts_base[in_xy & (pts_base[:, 2] >= float(z_min)) & (pts_base[:, 2] <= float(z_max))]
    n_pts = int(canopy.shape[0])
    if n_pts < int(min_pts):
        return empty
    z_std = float(np.std(canopy[:, 2]))
    x_span = float(np.max(canopy[:, 0]) - np.min(canopy[:, 0]))
    y_span = float(np.max(canopy[:, 1]) - np.min(canopy[:, 1]))
    # Reject solid vertical walls (which also have dense returns directly underneath in the center lane)
    low_wall = pts_base[
        (pts_base[:, 0] >= float(x_min))
        & (pts_base[:, 0] <= float(x_max))
        & (np.abs(pts_base[:, 1]) <= 0.16)
        & (pts_base[:, 2] >= -0.15)
        & (pts_base[:, 2] <= 0.08)
    ]
    is_canopy = (
        z_std <= float(max_z_std)
        and max(x_span, y_span) >= float(min_span_m)
        and int(low_wall.shape[0]) < 8
    )
    return {
        "overhead_blocked": bool(is_canopy),
        "min_x_m": round(float(np.min(canopy[:, 0])), 3),
        "mean_z_m": round(float(np.mean(canopy[:, 2])), 3),
        "pts": n_pts,
    }


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert Euler roll/pitch/yaw (radians) to quaternion (x, y, z, w)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return x, y, z, w


def quaternion_to_rpy(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    """Convert quaternion (x, y, z, w) to Euler (roll, pitch, yaw) in radians."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi * 0.5, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract yaw angle (radians) around Z from quaternion (x, y, z, w)."""
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def sport_imu_to_ros_imu(
    quat_wxyz: tuple[float, float, float, float] | list[float],
    gyro_xyz: tuple[float, float, float] | list[float],
    accel_xyz: tuple[float, float, float] | list[float],
    stamp: BuiltinTime,
    frame_id: str = "imu_link",
) -> Imu:
    """Convert Unitree Go2 SportModeState imu_state (quaternion=[w, x, y, z]) to ROS sensor_msgs/Imu."""
    msg = Imu()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    qw, qx, qy, qz = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm > 1e-6:
        qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    else:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    msg.orientation.x = qx
    msg.orientation.y = qy
    msg.orientation.z = qz
    msg.orientation.w = qw
    msg.orientation_covariance = [0.0025, 0.0, 0.0, 0.0, 0.0025, 0.0, 0.0, 0.0, 0.0050]

    msg.angular_velocity.x = float(gyro_xyz[0])
    msg.angular_velocity.y = float(gyro_xyz[1])
    msg.angular_velocity.z = float(gyro_xyz[2])
    msg.angular_velocity_covariance = [0.0016, 0.0, 0.0, 0.0, 0.0016, 0.0, 0.0, 0.0, 0.0016]

    msg.linear_acceleration.x = float(accel_xyz[0])
    msg.linear_acceleration.y = float(accel_xyz[1])
    msg.linear_acceleration.z = float(accel_xyz[2])
    msg.linear_acceleration_covariance = [0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.04]
    return msg


def camera_optical_to_map_point(
    tvec_optical: np.ndarray,
    robot_xy_yaw: tuple[float, float, float],
    robot_z: float = 0.32,
) -> tuple[float, float, float]:
    """Transform a marker tvec from OpenCV optical frame (X right, Y down, Z forward)
    into the 2D/3D map frame given robot base_link pose (x, y, yaw) and z.
    """
    tx, ty, tz = float(tvec_optical[0]), float(tvec_optical[1]), float(tvec_optical[2])
    # OpenCV optical -> ROS front_camera (+X fwd, +Y left, +Z up) -> base_link
    bx = tz + float(CAM_OFFSET_IN_BASE[0])
    by = -tx + float(CAM_OFFSET_IN_BASE[1])
    bz = -ty + float(CAM_OFFSET_IN_BASE[2])

    rx, ry, ryaw = robot_xy_yaw
    cy, sy = math.cos(ryaw), math.sin(ryaw)
    mx = rx + cy * bx - sy * by
    my = ry + sy * bx + cy * by
    mz = robot_z + bz
    return mx, my, mz


def world_vel_to_body(vx_world: float, vy_world: float, yaw: float) -> tuple[float, float]:
    """Rotate 2D linear velocity from odom/world frame into robot base_link frame (+X fwd, +Y left)."""
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    vx_b = c * float(vx_world) + s * float(vy_world)
    vy_b = -s * float(vx_world) + c * float(vy_world)
    return vx_b, vy_b


def transform_2d_pose_with_tf(
    pose_x: float,
    pose_y: float,
    pose_yaw: float,
    tf_tx: float,
    tf_ty: float,
    tf_yaw: float,
) -> tuple[float, float, float]:
    """Transform a 2D pose (x, y, yaw) from a child frame into a target frame given T_target_child."""
    c, s = math.cos(tf_yaw), math.sin(tf_yaw)
    out_x = tf_tx + c * pose_x - s * pose_y
    out_y = tf_ty + s * pose_x + c * pose_y
    out_yaw = math.atan2(math.sin(tf_yaw + pose_yaw), math.cos(tf_yaw + pose_yaw))
    return out_x, out_y, out_yaw


def needs_pose_sanitization(
    frame_id: str,
    stamp_sec: float,
    now_sec: float,
    max_skew_sec: float = 1.5,
) -> bool:
    """Return True if an incoming /goal_pose needs frame conversion to 'map' or laptop clock-skew repair."""
    norm_frame = (frame_id or "").strip().lstrip("/")
    if norm_frame and norm_frame != "map":
        return True
    if stamp_sec > 0.0 and abs(now_sec - stamp_sec) > max_skew_sec:
        return True
    return False


def compute_station_approach_pose(
    marker_xy: tuple[float, float],
    robot_xy: tuple[float, float],
    standoff_meters: float = 0.60,
) -> tuple[float, float, float]:
    """Compute a navigation goal (x, y, yaw) standing ``standoff_meters`` in front of the marker, facing it."""
    mx, my = marker_xy
    rx, ry = robot_xy
    dx = rx - mx
    dy = ry - my
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return rx, ry, 0.0
    ux, uy = dx / dist, dy / dist
    gx = mx + ux * standoff_meters
    gy = my + uy * standoff_meters
    gyaw = math.atan2(my - gy, mx - gx)
    return gx, gy, gyaw


def estimate_robot_pose_from_station_marker(
    tvec_optical: np.ndarray,
    rvec_optical: Optional[np.ndarray],
    station_info: dict,
) -> tuple[float, float, float]:
    """Invert a known station ArUco detection into robot base_link pose (x, y, yaw) in 'map' frame.

    Uses ``station_info['marker_xyz']`` and ``station_info['goal_pose']['yaw']`` (direction from
    approach point toward the marker's front face). Blends ``rvec_optical`` marker normal when
    consistent within +/-45 deg of the head-on geometric yaw to reject planar PnP sign-flip ambiguity.
    """
    mx = float(station_info["marker_xyz"][0])
    my = float(station_info["marker_xyz"][1])
    gyaw = float(station_info["goal_pose"]["yaw"])

    tx = float(tvec_optical[0])
    tz = float(tvec_optical[2])
    # OpenCV optical -> ROS front_camera (+X fwd, +Y left) -> base_link
    bx = tz + float(CAM_OFFSET_IN_BASE[0])
    by = -tx + float(CAM_OFFSET_IN_BASE[1])

    # Geometric yaw assuming robot is roughly on the marker's approach axis (exact for any robot turn!)
    bearing_in_base = math.atan2(by, bx)
    ryaw = math.atan2(math.sin(gyaw - bearing_in_base), math.cos(gyaw - bearing_in_base))

    # Refine with marker normal from rvec when cleanly observable (clamped to reject PnP flip)
    if rvec_optical is not None:
        try:
            rvec_arr = np.asarray(rvec_optical, dtype=np.float64).reshape((3, 1))
            rot_m, _ = cv2.Rodrigues(rvec_arr)
            # Marker +Z points out of the marker face toward the camera in OpenCV frame
            z_cam = rot_m[:, 2]
            nx_b = float(z_cam[2])
            ny_b = -float(z_cam[0])
            if math.hypot(nx_b, ny_b) > 0.35:
                normal_yaw_map = gyaw + math.pi
                normal_yaw_base = math.atan2(ny_b, nx_b)
                ryaw_rvec = math.atan2(
                    math.sin(normal_yaw_map - normal_yaw_base),
                    math.cos(normal_yaw_map - normal_yaw_base),
                )
                delta = math.atan2(math.sin(ryaw_rvec - ryaw), math.cos(ryaw_rvec - ryaw))
                if abs(delta) <= math.radians(45.0):
                    ryaw = math.atan2(math.sin(ryaw + 0.5 * delta), math.cos(ryaw + 0.5 * delta))
        except Exception:
            pass

    cy, sy = math.cos(ryaw), math.sin(ryaw)
    rx = mx - (cy * bx - sy * by)
    ry = my - (sy * bx + cy * by)
    return rx, ry, ryaw


def numpy_bgr_to_ros_image(bgr: np.ndarray, stamp, frame_id: str) -> Image:
    """Convert an HxWx3 uint8 BGR numpy array to a ROS 2 sensor_msgs/Image."""
    arr = np.ascontiguousarray(bgr, dtype=np.uint8)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(arr.shape[0])
    msg.width = int(arr.shape[1])
    msg.encoding = "bgr8"
    msg.is_bigendian = False
    msg.step = int(arr.shape[1] * 3)
    msg.data = arr.tobytes()
    return msg


def numpy_bgr_to_compressed_image(
    bgr: np.ndarray,
    stamp,
    frame_id: str,
    jpeg_quality: int = 75,
) -> CompressedImage:
    """Encode an HxWx3 uint8 BGR array as JPEG ROS 2 sensor_msgs/CompressedImage (ideal for Foxglove over Wi-Fi)."""
    msg = CompressedImage()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.format = "jpeg"
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    msg.data = buf.tobytes() if ok else b""
    return msg


def numpy_xyz_to_ros_pointcloud2(xyz: np.ndarray, stamp, frame_id: str) -> PointCloud2:
    """Convert an (N, 3) float32 array to a ROS 2 sensor_msgs/PointCloud2."""
    pts = np.ascontiguousarray(xyz, dtype=np.float32)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(pts.shape[0])
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * int(pts.shape[0])
    msg.is_dense = True
    msg.data = pts.tobytes()
    return msg


def odom_cloud_to_base_link(
    pts_odom: np.ndarray,
    robot_odom: tuple[float, float, float, float, float, float],
) -> np.ndarray:
    """Transform gravity-aligned odom-frame points (e.g. /utlidar/cloud_deskewed) into base_link frame."""
    if pts_odom is None or pts_odom.ndim != 2 or pts_odom.shape[1] < 3 or pts_odom.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float32)
    rx, ry, rz, _roll, _pitch, yaw = robot_odom
    dx = pts_odom[:, 0] - np.float32(rx)
    dy = pts_odom[:, 1] - np.float32(ry)
    dz = pts_odom[:, 2] - np.float32(rz)
    c = np.float32(math.cos(yaw))
    s = np.float32(math.sin(yaw))
    bx = c * dx + s * dy
    by = -s * dx + c * dy
    return np.column_stack((bx, by, dz)).astype(np.float32, copy=False)


def occupancy_grid_to_clouds(
    msg: OccupancyGrid,
    stamp,
    max_free_points: int = 25000,
) -> tuple[PointCloud2, PointCloud2]:
    """Convert a 2D OccupancyGrid (/map) into (walls_cloud, free_cloud) PointCloud2 in map frame.

    Renders cleanly on Jetson/NVIDIA OpenGL 4.5 where RViz2's GLSL 1.20 indexed_8bit_image shader fails.
    """
    w = int(msg.info.width)
    h = int(msg.info.height)
    res = float(msg.info.resolution)
    ox = float(msg.info.origin.position.x)
    oy = float(msg.info.origin.position.y)
    frame_id = msg.header.frame_id or "map"

    if w <= 0 or h <= 0 or len(msg.data) < w * h:
        empty = np.empty((0, 3), dtype=np.float32)
        return (
            numpy_xyz_to_ros_pointcloud2(empty, stamp, frame_id),
            numpy_xyz_to_ros_pointcloud2(empty, stamp, frame_id),
        )

    grid = np.asarray(msg.data, dtype=np.int8).reshape((h, w))

    occ_y, occ_x = np.nonzero(grid >= 50)
    if occ_x.size > 0:
        wx = ox + (occ_x.astype(np.float32) + 0.5) * res
        wy = oy + (occ_y.astype(np.float32) + 0.5) * res
        wz = np.full_like(wx, 0.05)
        walls_xyz = np.column_stack((wx, wy, wz))
    else:
        walls_xyz = np.empty((0, 3), dtype=np.float32)

    free_y, free_x = np.nonzero((grid >= 0) & (grid < 50))
    if free_x.size > 0:
        stride = max(1, int(free_x.size) // max_free_points)
        fx = ox + (free_x[::stride].astype(np.float32) + 0.5) * res
        fy = oy + (free_y[::stride].astype(np.float32) + 0.5) * res
        fz = np.full_like(fx, 0.01)
        free_xyz = np.column_stack((fx, fy, fz))
    else:
        free_xyz = np.empty((0, 3), dtype=np.float32)

    return (
        numpy_xyz_to_ros_pointcloud2(walls_xyz, stamp, frame_id),
        numpy_xyz_to_ros_pointcloud2(free_xyz, stamp, frame_id),
    )


def xyz_to_laserscan(
    xyz_in_base: np.ndarray,
    stamp,
    frame_id: str = "base_link",
    min_z: float = -0.15,
    max_z: float = 1.10,
    min_range: float = 0.20,
    max_range: float = 12.0,
    num_bins: int = 720,
) -> LaserScan:
    """Project an (N, 3) point cloud in ``base_link`` into a 360-degree 2D LaserScan for SLAM/Nav2."""
    scan = LaserScan()
    scan.header.stamp = stamp
    scan.header.frame_id = frame_id
    scan.angle_min = -math.pi
    scan.angle_max = math.pi
    scan.angle_increment = (2.0 * math.pi) / num_bins
    scan.time_increment = 0.0
    scan.scan_time = 0.05
    scan.range_min = float(min_range)
    scan.range_max = float(max_range)

    ranges = np.full(num_bins, np.inf, dtype=np.float32)
    if xyz_in_base is not None and xyz_in_base.ndim == 2 and xyz_in_base.shape[1] >= 3 and xyz_in_base.shape[0] > 0:
        z = xyz_in_base[:, 2]
        mask = (z >= min_z) & (z <= max_z)
        if np.any(mask):
            xy = xyz_in_base[mask, :2]
            r = np.hypot(xy[:, 0], xy[:, 1])
            rmask = (r >= min_range) & (r <= max_range)
            if np.any(rmask):
                xy = xy[rmask]
                r = r[rmask]
                angles = np.arctan2(xy[:, 1], xy[:, 0])
                bins = np.floor((angles - scan.angle_min) / scan.angle_increment).astype(np.int32)
                bins = np.clip(bins, 0, num_bins - 1)
                np.minimum.at(ranges, bins, r)

    scan.ranges = ranges.tolist()
    return scan


def draw_aruco_overlay(bgr: np.ndarray, detections, allowed_ids: Optional[Set[int]] = None) -> np.ndarray:
    """Draw detected ArUco marker corners, IDs, and distance on a copy of the BGR frame."""
    vis = bgr.copy()
    for det in detections:
        mid = int(det.id)
        pts = np.asarray(det.corners, dtype=np.int32).reshape((-1, 1, 2))
        is_target = (allowed_ids is None) or (mid in allowed_ids)
        color = (0, 255, 128) if is_target else (140, 140, 140)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
        cx, cy = int(np.mean(det.corners[:, 0])), int(np.mean(det.corners[:, 1]))
        dist = float(np.linalg.norm(det.position_world))
        tag = "SAVED" if is_target else "SKIP"
        label = f"ID:{mid} ({dist:.2f}m) {tag}"
        cv2.putText(vis, label, (max(5, cx - 50), max(20, cy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return vis


def _read_exact(stream, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def apply_go2_stiction_floor(
    vx: float,
    vy: float,
    vyaw: float,
    *,
    min_inplace_vyaw: float = 0.48,
    active_vyaw_thresh: float = 0.08,
) -> Tuple[float, float, float]:
    """Boost small pure in-place rotation commands above Unitree Go2's carpet stiction deadband.

    Leaves zero stops, tiny noise (< active_vyaw_thresh), and forward/curved driving untouched.
    """
    if abs(float(vx)) < 0.03 and abs(float(vy)) < 0.03:
        av = abs(float(vyaw))
        if float(active_vyaw_thresh) <= av < float(min_inplace_vyaw):
            vyaw = math.copysign(float(min_inplace_vyaw), float(vyaw))
    return float(vx), float(vy), float(vyaw)


class MotionSafetyGuard:
    """Proprioceptive rear-contact/stall guard and forward glass-bump stall detector.

    Because Go2's Unitree L1 LiDAR is front-mounted (cannot reliably see behind), rear
    obstruction is detected purely from proprioceptive sensors (odom movement stall,
    IMU pitch/deceleration spike, and foot_force rear-load imbalance). Forward stall
    against clear front LiDAR proves an invisible glass barrier.
    """

    def __init__(
        self,
        *,
        rev_cmd_thresh: float = -0.10,
        rev_stall_vx_thresh: float = 0.04,
        rev_move_stall_sec: float = 0.75,
        rev_contact_sec: float = 0.30,
        rev_pitch_deg_thresh: float = 6.5,
        rev_accel_x_thresh: float = 3.5,
        rev_force_imbalance_thresh: float = 60.0,
        rev_lockout_sec: float = 2.5,
        fwd_cmd_thresh: float = 0.16,
        fwd_stall_vx_thresh: float = 0.04,
        fwd_stall_sec: float = 1.35,
        fwd_clear_lidar_m: float = 0.85,
        fwd_lockout_sec: float = 2.0,
        straight_cmd_vyaw_max: float = 0.25,
        still_actual_vyaw_max: float = 0.12,
    ) -> None:
        self.rev_cmd_thresh = float(rev_cmd_thresh)
        self.rev_stall_vx_thresh = float(rev_stall_vx_thresh)
        self.rev_move_stall_sec = float(rev_move_stall_sec)
        self.rev_contact_sec = float(rev_contact_sec)
        self.rev_pitch_deg_thresh = float(rev_pitch_deg_thresh)
        self.rev_accel_x_thresh = float(rev_accel_x_thresh)
        self.rev_force_imbalance_thresh = float(rev_force_imbalance_thresh)
        self.rev_lockout_sec = float(rev_lockout_sec)
        self.fwd_cmd_thresh = float(fwd_cmd_thresh)
        self.fwd_stall_vx_thresh = float(fwd_stall_vx_thresh)
        self.fwd_stall_sec = float(fwd_stall_sec)
        self.fwd_clear_lidar_m = float(fwd_clear_lidar_m)
        self.fwd_lockout_sec = float(fwd_lockout_sec)
        self.straight_cmd_vyaw_max = float(straight_cmd_vyaw_max)
        self.still_actual_vyaw_max = float(still_actual_vyaw_max)

        self._rev_stall_since: Optional[float] = None
        self._rev_contact_since: Optional[float] = None
        self._rev_lockout_until: float = 0.0
        self._fwd_stall_since: Optional[float] = None
        self._fwd_lockout_until: float = 0.0

    def evaluate(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        now_mono: float,
        *,
        actual_vx: float,
        actual_vyaw: float = 0.0,
        pitch_deg: float = 0.0,
        accel_x: float = 0.0,
        foot_forces: Optional[Sequence[float]] = None,
        front_lidar_m: Optional[float] = None,
    ) -> Tuple[float, float, float, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Return (safe_vx, safe_vy, safe_vyaw, rear_blocked_event, forward_stall_event)."""
        now = float(now_mono)
        rear_ev: Optional[Dict[str, Any]] = None
        fwd_ev: Optional[Dict[str, Any]] = None
        is_straight_cmd = abs(float(vyaw)) < self.straight_cmd_vyaw_max
        is_not_rotating = abs(float(actual_vyaw)) < self.still_actual_vyaw_max

        # 1. Proprioceptive Rear Contact / Stall Guard (straight reverse only — never during turns!)
        if vx < 0.0 and now < self._rev_lockout_until:
            vx = 0.0
        elif vx <= self.rev_cmd_thresh and is_straight_cmd:
            abs_act = abs(float(actual_vx))
            if abs_act < self.rev_stall_vx_thresh and is_not_rotating:
                if self._rev_stall_since is None:
                    self._rev_stall_since = now
            else:
                self._rev_stall_since = None

            imu_hit = abs(float(pitch_deg)) >= self.rev_pitch_deg_thresh or abs(float(accel_x)) >= self.rev_accel_x_thresh
            force_hit = False
            rear_imbalance = 0.0
            if foot_forces is not None and len(foot_forces) >= 4:
                fr, fl, rr, rl = [float(foot_forces[i]) for i in range(4)]
                rear_imbalance = abs((rr + rl) - (fr + fl))
                force_hit = rear_imbalance >= self.rev_force_imbalance_thresh

            if (imu_hit or force_hit) and abs_act < 0.08 and is_not_rotating:
                if self._rev_contact_since is None:
                    self._rev_contact_since = now
            else:
                self._rev_contact_since = None

            reason = ""
            if self._rev_contact_since is not None and (now - self._rev_contact_since) >= self.rev_contact_sec:
                reason = "rear_force_contact" if force_hit else "rear_imu_contact"
            elif self._rev_stall_since is not None and (now - self._rev_stall_since) >= self.rev_move_stall_sec:
                reason = "rear_movement_stall"

            if reason:
                vx = 0.0
                self._rev_lockout_until = now + self.rev_lockout_sec
                self._rev_stall_since = None
                self._rev_contact_since = None
                rear_ev = {
                    "blocked": True,
                    "reason": reason,
                    "actual_vx": round(float(actual_vx), 3),
                    "pitch_deg": round(float(pitch_deg), 2),
                    "accel_x": round(float(accel_x), 2),
                    "rear_force_imbalance": round(rear_imbalance, 1),
                }
        else:
            self._rev_stall_since = None
            self._rev_contact_since = None

        # 2. Forward Stall Detector (straight forward ONLY — never false-triggers on curved turns!)
        if vx > 0.0 and now < self._fwd_lockout_until:
            vx = 0.0
        elif vx >= self.fwd_cmd_thresh and is_straight_cmd:
            abs_act = abs(float(actual_vx))
            lidar_clear = (front_lidar_m is None) or (float(front_lidar_m) >= self.fwd_clear_lidar_m)
            fwd_imu_hit = abs(float(pitch_deg)) >= self.rev_pitch_deg_thresh or abs(float(accel_x)) >= self.rev_accel_x_thresh
            fwd_force_hit = False
            if foot_forces is not None and len(foot_forces) >= 4:
                fr, fl, rr, rl = [float(foot_forces[i]) for i in range(4)]
                fwd_force_hit = ((fr + fl) - (rr + rl)) >= self.rev_force_imbalance_thresh
            if abs_act < self.fwd_stall_vx_thresh and is_not_rotating:
                if self._fwd_stall_since is None:
                    self._fwd_stall_since = now
                elapsed_fwd = now - self._fwd_stall_since
                stall_reason = ""
                if lidar_clear and (
                    elapsed_fwd >= self.fwd_stall_sec
                    or ((fwd_imu_hit or fwd_force_hit) and elapsed_fwd >= 0.45)
                ):
                    stall_reason = "glass_bump_stall"
                elif (not lidar_clear) and (
                    elapsed_fwd >= 1.00 or ((fwd_imu_hit or fwd_force_hit) and elapsed_fwd >= 0.35)
                ):
                    stall_reason = "front_legs_stall"
                if stall_reason:
                    vx = 0.0
                    self._fwd_lockout_until = now + self.fwd_lockout_sec
                    self._fwd_stall_since = None
                    fwd_ev = {
                        "stalled": True,
                        "reason": stall_reason,
                        "actual_vx": round(float(actual_vx), 3),
                        "front_lidar_m": round(float(front_lidar_m), 2) if front_lidar_m is not None else None,
                    }
            else:
                self._fwd_stall_since = None
        else:
            self._fwd_stall_since = None

        return float(vx), float(vy), float(vyaw), rear_ev, fwd_ev


class Go2RVizBridgeNode(Node):
    def __init__(
        self,
        iface: str,
        aruco_dict: str = "DICT_6X6_250",
        marker_size: float = 0.06,
        camera_hz: float = 12.0,
        mock: bool = False,
        stations_yaml: Optional[Path] = None,
        allowed_marker_ids: Optional[Set[int]] = None,
        standoff_meters: float = 0.60,
        enable_cmd_vel: bool = False,
        capture_markers: bool = True,
        fresh_stations: bool = False,
        heading_hold_kp: float = 1.2,
        yaw_trim_per_vx: float = 0.0,
        auto_localize: bool = False,
        start_station: Optional[int] = None,
        map_yaml: Optional[Path] = None,
        spin_localize: bool = False,
        use_ekf: bool = False,
    ):
        super().__init__("go2_rviz_bridge")
        self.iface = iface
        self.camera_hz = camera_hz
        self.mock = mock
        self.stations_yaml = stations_yaml
        self.allowed_marker_ids = allowed_marker_ids
        self.standoff_meters = standoff_meters
        self.enable_cmd_vel = enable_cmd_vel
        self.capture_markers = capture_markers
        self.fresh_stations = fresh_stations
        self.auto_localize = auto_localize
        self.start_station = start_station
        self.map_yaml = map_yaml
        self.spin_localize = bool(spin_localize)
        self.use_ekf = bool(use_ekf)
        self.heading_hold_kp = float(heading_hold_kp)
        self._heading_hold = HeadingHoldController(
            kp_yaw=self.heading_hold_kp,
            yaw_trim_per_vx=float(yaw_trim_per_vx),
        )
        self._motion_guard = MotionSafetyGuard()
        self._latest_imu_pitch_deg: float = 0.0
        self._latest_imu_ax: float = 0.0
        self._latest_foot_forces: Optional[List[float]] = None
        self._latest_front_lidar_m: Optional[float] = None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        scan_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.pub_cam_raw = self.create_publisher(Image, "/go2/camera/image_raw", sensor_qos)
        self.pub_cam_raw_comp = self.create_publisher(CompressedImage, "/go2/camera/image_raw/compressed", sensor_qos)
        self.pub_cam_aruco = self.create_publisher(Image, "/go2/camera/aruco_image", sensor_qos)
        self.pub_cam_aruco_comp = self.create_publisher(CompressedImage, "/go2/camera/aruco_image/compressed", sensor_qos)
        self.pub_lidar = self.create_publisher(PointCloud2, "/go2/lidar/points", sensor_qos)
        self.pub_scan = self.create_publisher(LaserScan, "/scan", scan_qos)
        self.pub_overhead = self.create_publisher(String, "/go2/safety/overhead_obstacle", 10)
        self.pub_rear_blocked = self.create_publisher(String, "/go2/safety/rear_blocked", 10)
        self.pub_forward_stall = self.create_publisher(String, "/go2/safety/forward_stall", 10)
        self.pub_map_walls = self.create_publisher(PointCloud2, "/go2/map_walls", map_qos)
        self.pub_map_free = self.create_publisher(PointCloud2, "/go2/map_free", map_qos)
        self.pub_odom = self.create_publisher(Odometry, "/go2/odom", 10)
        self.pub_imu = self.create_publisher(Imu, "/go2/imu", 10)
        self.pub_cmd_applied = self.create_publisher(TwistStamped, "/go2/cmd_vel_applied", 10)
        self.pub_joints = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/go2/aruco_markers", 10)
        self.pub_aruco_detections = self.create_publisher(String, "/go2/aruco_detections", 10)
        self.pub_initialpose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.pub_goal_pose = self.create_publisher(PoseStamped, "/goal_pose", 10)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        dict_id = int(getattr(cv2.aruco, aruco_dict, cv2.aruco.DICT_6X6_250))
        self.detector = ArUcoDetector(dictionary_id=dict_id, marker_size=marker_size)

        self._lock = threading.Lock()
        self._state_cb_group = MutuallyExclusiveCallbackGroup()
        self._lidar_cb_group = MutuallyExclusiveCallbackGroup()
        self._cam_cb_group = MutuallyExclusiveCallbackGroup()
        self._cmd_cb_group = MutuallyExclusiveCallbackGroup()
        self._latest_odom: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.32, 0.0, 0.0, 0.0)
        self._latest_twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._has_sport_twist = False
        self._has_sport_imu = False
        self._prev_odom_sample: Optional[tuple[float, float, float, float]] = None
        self._last_cmd_log_mono = 0.0
        self._latest_joints: list[float] = list(GO2_DEFAULT_JOINTS)
        self._latest_bgr: Optional[np.ndarray] = None
        self._cam_proc: Optional[subprocess.Popen] = None
        self._motion_proc: Optional[subprocess.Popen] = None
        self._stop_event = threading.Event()
        self._captured_stations: Dict[int, dict] = {}
        self._last_yaml_save = 0.0
        self._last_lidar_mono = 0.0
        self._last_lidar_rx_mono = 0.0
        self._last_scan_pub_mono = 0.0
        self._last_lidar_warn_mono = 0.0
        self._last_odom_tf_stamp: Optional[BuiltinTime] = None
        self._last_odom_tf_mono = 0.0
        self._last_scan_yaw: Optional[float] = None
        self._last_scan_xy: Optional[tuple[float, float]] = None
        self._has_utlidar_odom = False
        self._recent_wall_clouds: deque[np.ndarray] = deque(maxlen=4)
        self._latest_wall_base: Optional[np.ndarray] = None
        self._spin_accum_active = False
        self._spin_wall_clouds_odom: deque[np.ndarray] = deque(maxlen=80)
        self._last_cmd_vyaw = 0.0
        self._localized_once = False
        self._last_reloc_mono = 0.0
        self._reloc_worker_lock = threading.Lock()
        self._reloc_worker_running = False
        self._loc_samples: Dict[int, list[tuple[float, float, float]]] = {}
        self._global_localizer: Optional[OccupancyGridGlobalLocalizer] = None
        self._vlm_overlay_scene: Optional[dict] = None
        self._vlm_overlay_status: str = ""
        self._vlm_overlay_mono: float = 0.0

        self._load_existing_stations()
        if self.map_yaml is not None and self.map_yaml.exists():
            try:
                self._global_localizer = OccupancyGridGlobalLocalizer.from_yaml(self.map_yaml)
                self.get_logger().info(
                    f"Loaded 2D LiDAR global localizer from {self.map_yaml} "
                    f"({self._global_localizer.coarse_cols.size} valid corridor cells)."
                )
            except Exception as exc:
                self.get_logger().warning(f"Could not initialize global LiDAR localizer from {self.map_yaml}: {exc}")

        if not self.mock:
            self._subscribe_ros2_go2_topics()
            self._start_camera_worker()
            if self.enable_cmd_vel:
                self._start_motion_worker()
        else:
            self.get_logger().info("Running Go2 RViz bridge in --mock mode (synthetic URDF + camera + LiDAR).")

        if self.enable_cmd_vel:
            self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10, callback_group=self._cmd_cb_group)
            self.create_subscription(Int32, "/go2/headlight_brightness", self._on_headlight_brightness, 10, callback_group=self._cmd_cb_group)
        self.create_subscription(
            PoseWithCovarianceStamped,
            "/initialpose",
            self._on_initialpose_frame_relay,
            10,
            callback_group=self._state_cb_group,
        )
        self.create_subscription(
            PoseStamped,
            "/goal_pose",
            self._on_goal_pose_relay,
            10,
            callback_group=self._state_cb_group,
        )
        self.create_subscription(
            String,
            "/go2/vlm/scene",
            self._on_vlm_scene_overlay,
            10,
            callback_group=self._state_cb_group,
        )
        self.create_subscription(
            String,
            "/go2/vlm/status",
            self._on_vlm_status_overlay,
            10,
            callback_group=self._state_cb_group,
        )
        self._nomotion_client = self.create_client(
            EmptySrv,
            "/request_nomotion_update",
            callback_group=self._state_cb_group,
        )
        self.create_service(
            Trigger,
            "/go2/relocalize",
            self._on_relocalize_srv,
            callback_group=self._state_cb_group,
        )

        self.create_timer(1.0 / max(1.0, camera_hz), self._camera_publish_cb, callback_group=self._cam_cb_group)
        self.create_timer(0.03, self._state_publish_cb, callback_group=self._state_cb_group)  # ~33 Hz TF + Odom + JointState
        self.create_timer(0.5, self._publish_station_markers_cb, callback_group=self._state_cb_group)
        if self.start_station is not None:
            self.create_timer(0.5, self._start_station_localize_cb, callback_group=self._state_cb_group)
        elif self.auto_localize and self._global_localizer is not None:
            self._start_global_localize_worker(allow_spin=self.spin_localize)

    def _load_existing_stations(self) -> None:
        if not self.stations_yaml or not self.stations_yaml.exists():
            return
        if self.fresh_stations:
            backup = self.stations_yaml.with_suffix(self.stations_yaml.suffix + ".bak")
            try:
                backup.write_text(self.stations_yaml.read_text(encoding="utf-8"), encoding="utf-8")
                self.get_logger().info(
                    f"Starting fresh SLAM station capture (backed up previous stations to {backup})."
                )
            except Exception as exc:
                self.get_logger().warning(f"Could not back up {self.stations_yaml}: {exc}")
            return
        try:
            data = yaml.safe_load(self.stations_yaml.read_text(encoding="utf-8")) or {}
            for raw_id, info in (data.get("stations") or {}).items():
                mid = int(raw_id)
                self._captured_stations[mid] = dict(info)
            if self._captured_stations:
                self.get_logger().info(
                    f"Loaded {len(self._captured_stations)} existing ArUco stations from {self.stations_yaml}."
                )
        except Exception as exc:
            self.get_logger().warning(f"Could not read {self.stations_yaml}: {exc}")

    def _save_stations_yaml(self, force: bool = False) -> None:
        if not self.stations_yaml or not self._captured_stations:
            return
        now = time.monotonic()
        if not force and (now - self._last_yaml_save) < 1.0:
            return
        self._last_yaml_save = now
        self.stations_yaml.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "frame_id": "map",
            "stations": {int(k): v for k, v in sorted(self._captured_stations.items())},
        }
        self.stations_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    def _subscribe_ros2_go2_topics(self) -> None:
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        # /utlidar/cloud_deskewed is dense (~10k pts), motion-deskewed, and gravity-aligned in odom frame
        # (unlike raw /utlidar/cloud which is in the tilted chin-mounted L1 sensor frame).
        self.create_subscription(
            PointCloud2,
            "/utlidar/cloud_deskewed",
            self._on_utlidar_cloud_deskewed,
            sensor_qos,
            callback_group=self._lidar_cb_group,
        )
        # /utlidar/robot_odom runs at ~150 Hz synchronized with /utlidar/cloud_deskewed
        # (much lower latency during turns than 20 Hz /lf/sportmodestate).
        self.create_subscription(
            Odometry,
            "/utlidar/robot_odom",
            self._on_utlidar_odom,
            sensor_qos,
            callback_group=self._state_cb_group,
        )
        self.create_subscription(
            Imu,
            "/utlidar/imu",
            self._on_utlidar_imu,
            sensor_qos,
            callback_group=self._state_cb_group,
        )
        self.create_subscription(
            OccupancyGrid,
            "/map",
            self._on_slam_map,
            map_qos,
            callback_group=self._lidar_cb_group,
        )
        try:
            from unitree_go.msg import LowState, SportModeState
            self.create_subscription(
                SportModeState,
                "/lf/sportmodestate",
                self._on_sport_state,
                sensor_qos,
                callback_group=self._state_cb_group,
            )
            self.create_subscription(
                LowState,
                "/lf/lowstate",
                self._on_low_state,
                sensor_qos,
                callback_group=self._state_cb_group,
            )
            self.get_logger().info(
                "Subscribed natively to /utlidar/cloud_deskewed, /utlidar/robot_odom, /map, /lf/sportmodestate, and /lf/lowstate."
            )
        except ImportError as exc:
            self.get_logger().warning(f"unitree_go ROS 2 msgs unavailable ({exc}); using default standing joints.")

    def _on_slam_map(self, msg: OccupancyGrid) -> None:
        now = self.get_clock().now().to_msg()
        walls_cloud, free_cloud = occupancy_grid_to_clouds(msg, now)
        self.pub_map_walls.publish(walls_cloud)
        self.pub_map_free.publish(free_cloud)

    def _on_vlm_scene_overlay(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self._lock:
                self._vlm_overlay_scene = data
                self._vlm_overlay_mono = time.monotonic()
        except Exception:
            pass

    def _on_vlm_status_overlay(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self._lock:
                self._vlm_overlay_status = f"[{data.get('state', '')}] {data.get('message', '')}"
                self._vlm_overlay_mono = time.monotonic()
        except Exception:
            pass

    def _get_sync_tf_stamp(self) -> BuiltinTime:
        """Return latest odom->base_link TF stamp (if fresh) so /scan and /initialpose never outrun TF."""
        if self.use_ekf:
            try:
                tf = self.tf_buffer.lookup_transform("odom", "base_link", RclTime())
                return tf.header.stamp
            except Exception:
                return self.get_clock().now().to_msg()
        with self._lock:
            tf_stamp = self._last_odom_tf_stamp
            tf_mono = self._last_odom_tf_mono
        if tf_stamp is not None and (time.monotonic() - tf_mono) < 0.25:
            return tf_stamp
        return self.get_clock().now().to_msg()

    def _on_utlidar_cloud_deskewed(self, msg: PointCloud2) -> None:
        # Throttle heavy 3D point cloud processing to ~10 Hz so slam_toolbox & RViz2 stay responsive
        t_mono = time.monotonic()
        self._last_lidar_rx_mono = t_mono
        if (t_mono - self._last_lidar_mono) < 0.095:
            return
        self._last_lidar_mono = t_mono

        pts_odom = parse_pointcloud2(msg)
        if pts_odom.size == 0:
            return

        # Strip zero-padded (0,0,0) slots present in Go2's /utlidar/cloud_deskewed (~95% padding)
        nz_mask = (pts_odom[:, 0] * pts_odom[:, 0] + pts_odom[:, 1] * pts_odom[:, 1] + pts_odom[:, 2] * pts_odom[:, 2]) > 1e-6
        pts_odom = pts_odom[nz_mask]

        with self._lock:
            robot_odom = self._latest_odom

        # Skip skewed 2D /scan updates during severe body tilt (>10 deg) so tilted floor/ceiling
        # points never corrupt slam_toolbox with ghost walls (keepalive still guards TF silence).
        if should_gate_scan_for_slam(float(robot_odom[3]), float(robot_odom[4])):
            self._recent_wall_clouds.clear()
            return

        scan_stamp = self._get_sync_tf_stamp()

        # Filter floor & ceiling relative to Go2's odom Z so vertical odometry drift never empties /scan.
        # Flush multi-frame accumulation on fast yaw turns (>0.85 deg/frame) or jumps (>12 cm/frame);
        # keep 4-frame helical accumulation during normal straight walking (wall_odom is already deskewed in odom frame!).
        cur_x, cur_y, cur_yaw = float(robot_odom[0]), float(robot_odom[1]), float(robot_odom[5])
        if self._last_scan_yaw is not None and self._last_scan_xy is not None:
            dyaw = abs(math.atan2(math.sin(cur_yaw - self._last_scan_yaw), math.cos(cur_yaw - self._last_scan_yaw)))
            ddist = math.hypot(cur_x - self._last_scan_xy[0], cur_y - self._last_scan_xy[1])
            if dyaw > 0.015 or ddist > 0.12:
                self._recent_wall_clouds.clear()
        self._last_scan_yaw = cur_yaw
        self._last_scan_xy = (cur_x, cur_y)

        wall_odom = extract_wall_points_odom(pts_odom, float(robot_odom[2]))
        if wall_odom.shape[0] > 0:
            self._recent_wall_clouds.append(wall_odom)
            accum_odom = (
                np.concatenate(list(self._recent_wall_clouds), axis=0)
                if len(self._recent_wall_clouds) > 1
                else self._recent_wall_clouds[0]
            )
            pts_walls_base = filter_robot_self_points(odom_cloud_to_base_link(accum_odom, robot_odom))
            with self._lock:
                self._latest_wall_base = pts_walls_base
                if self._spin_accum_active:
                    stride_s = max(1, wall_odom.shape[0] // 800)
                    self._spin_wall_clouds_odom.append(wall_odom[::stride_s])
        else:
            pts_walls_base = np.empty((0, 3), dtype=np.float32)

        # Always publish /scan (even an all-inf scan if momentarily no wall points) so AMCL keeps
        # refreshing map->odom TF and never stalls Nav2 with TF extrapolation errors.
        scan = xyz_to_laserscan(
            pts_walls_base,
            scan_stamp,
            frame_id="base_link",
            min_z=-1.0,
            max_z=2.5,
            min_range=0.25,
            max_range=12.0,
            num_bins=360,
        )
        self.pub_scan.publish(scan)
        self._last_scan_pub_mono = t_mono
        # Cache front +/-20 deg minimum valid LiDAR range for forward glass-bump stall detection
        try:
            n_r = len(scan.ranges)
            if n_r >= 36:
                half_w = max(4, int(round(math.radians(20.0) / max(1e-6, abs(scan.angle_increment)))))
                mid = int(round((0.0 - scan.angle_min) / max(1e-6, abs(scan.angle_increment))))
                i0, i1 = max(0, mid - half_w), min(n_r, mid + half_w + 1)
                vals = [float(r) for r in scan.ranges[i0:i1] if math.isfinite(float(r)) and float(r) >= 0.15]
                with self._lock:
                    self._latest_front_lidar_m = min(vals) if vals else 12.0
        except Exception:
            pass

        # Publish real-time 3D overhead tabletop/canopy safety check from deskewed base_link cloud
        ov_msg = String()
        ov_msg.data = json.dumps(detect_overhead_canopy(pts_walls_base))
        self.pub_overhead.publish(ov_msg)

        # Republish compact 3D point cloud in base_link (legs & body cut out) for RViz2 only when subscribed
        if pts_odom.shape[0] > 0 and self.pub_lidar.get_subscription_count() > 0:
            stride = max(1, pts_odom.shape[0] // 6000)
            pts_rviz_base = filter_robot_self_points(odom_cloud_to_base_link(pts_odom[::stride], robot_odom))
            self.pub_lidar.publish(numpy_xyz_to_ros_pointcloud2(pts_rviz_base, scan_stamp, "base_link"))

    def _on_utlidar_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        roll, pitch, yaw = quaternion_to_rpy(float(q.x), float(q.y), float(q.z), float(q.w))
        now_m = time.monotonic()
        with self._lock:
            self._has_utlidar_odom = True
            self._latest_odom = (float(p.x), float(p.y), float(p.z), roll, pitch, yaw)
            if not self._has_sport_twist:
                tw = msg.twist.twist
                if abs(float(tw.linear.x)) > 1e-4 or abs(float(tw.linear.y)) > 1e-4 or abs(float(tw.angular.z)) > 1e-4:
                    self._latest_twist = (float(tw.linear.x), float(tw.linear.y), float(tw.angular.z))
                elif self._prev_odom_sample is not None:
                    dt = now_m - self._prev_odom_sample[0]
                    if dt >= 0.04:
                        vx_w = (float(p.x) - self._prev_odom_sample[1]) / dt
                        vy_w = (float(p.y) - self._prev_odom_sample[2]) / dt
                        dyaw = math.atan2(
                            math.sin(yaw - self._prev_odom_sample[3]),
                            math.cos(yaw - self._prev_odom_sample[3]),
                        )
                        vx_b, vy_b = world_vel_to_body(vx_w, vy_w, yaw)
                        self._latest_twist = (vx_b, vy_b, dyaw / dt)
                        self._prev_odom_sample = (now_m, float(p.x), float(p.y), yaw)
                else:
                    self._prev_odom_sample = (now_m, float(p.x), float(p.y), yaw)

    def _on_utlidar_imu(self, msg: Imu) -> None:
        with self._lock:
            if self._has_sport_imu:
                return
        out = Imu()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "imu_link"
        out.orientation = msg.orientation
        out.orientation_covariance = [0.004, 0.0, 0.0, 0.0, 0.004, 0.0, 0.0, 0.0, 0.008]
        out.angular_velocity = msg.angular_velocity
        out.angular_velocity_covariance = [0.0025, 0.0, 0.0, 0.0, 0.0025, 0.0, 0.0, 0.0, 0.0025]
        out.linear_acceleration = msg.linear_acceleration
        out.linear_acceleration_covariance = [0.06, 0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.06]
        self.pub_imu.publish(out)

    def _on_sport_state(self, msg) -> None:
        pos = msg.position
        imu = msg.imu_state
        rpy = imu.rpy
        vel = msg.velocity
        yaw_speed = float(msg.yaw_speed)
        # Unitree Go2 SportModeState.velocity is already in robot body frame (+X fwd, +Y left)
        vx_b, vy_b = float(vel[0]), float(vel[1])
        imu_msg = sport_imu_to_ros_imu(
            imu.quaternion,
            imu.gyroscope,
            imu.accelerometer,
            self.get_clock().now().to_msg(),
            frame_id="imu_link",
        )
        self.pub_imu.publish(imu_msg)
        with self._lock:
            self._has_sport_imu = True
            self._latest_twist = (vx_b, vy_b, yaw_speed)
            self._has_sport_twist = True
            try:
                self._latest_imu_pitch_deg = math.degrees(float(rpy[1]))
                self._latest_imu_ax = float(imu.accelerometer[0])
            except Exception:
                pass
            if self._has_utlidar_odom:
                return
            self._latest_odom = (
                float(pos[0]), float(pos[1]), float(pos[2]),
                float(rpy[0]), float(rpy[1]), float(rpy[2]),
            )

    def _on_low_state(self, msg) -> None:
        motors = msg.motor_state
        ff = getattr(msg, "foot_force", None)
        with self._lock:
            if len(motors) >= 12:
                self._latest_joints = [float(motors[i].q) for i in range(12)]
            if ff is not None and len(ff) >= 4:
                self._latest_foot_forces = [float(ff[i]) for i in range(4)]

    def _start_camera_worker(self) -> None:
        worker_script = Path(__file__).resolve().parent / "go2_camera_worker.py"
        env = dict(os.environ)
        env.pop("CYCLONEDDS_URI", None)
        try:
            self._cam_proc = subprocess.Popen(
                [sys.executable, str(worker_script), "--iface", self.iface, "--hz", str(self.camera_hz)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
            )
            threading.Thread(target=self._camera_reader_loop, daemon=True).start()
            self.get_logger().info(f"Started isolated Go2 camera worker subprocess (iface={self.iface}).")
        except Exception as exc:
            self.get_logger().warning(f"Could not start Go2 camera worker: {exc}")

    def _start_motion_worker(self) -> None:
        worker_script = Path(__file__).resolve().parent / "go2_motion_worker.py"
        env = dict(os.environ)
        env.pop("CYCLONEDDS_URI", None)
        try:
            self._motion_proc = subprocess.Popen(
                [sys.executable, str(worker_script), "--iface", self.iface],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=None,
                text=True,
                bufsize=1,
                env=env,
            )
            self.get_logger().info(f"Started isolated Go2 motion worker (/cmd_vel -> SportClient, iface={self.iface}).")
        except Exception as exc:
            self.get_logger().warning(f"Could not start Go2 motion worker: {exc}")

    def _send_motion_cmd(self, vx: float, vy: float, vyaw: float) -> bool:
        cmd_msg = TwistStamped()
        cmd_msg.header.stamp = self.get_clock().now().to_msg()
        cmd_msg.header.frame_id = "base_link"
        cmd_msg.twist.linear.x = float(vx)
        cmd_msg.twist.linear.y = float(vy)
        cmd_msg.twist.angular.z = float(vyaw)
        self.pub_cmd_applied.publish(cmd_msg)

        proc = self._motion_proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return False
        self._last_cmd_vyaw = float(vyaw)
        line = json.dumps({
            "vx": float(vx),
            "vy": float(vy),
            "vyaw": float(vyaw),
        }) + "\n"
        try:
            proc.stdin.write(line)
            proc.stdin.flush()
            return True
        except Exception:
            return False

    def _on_headlight_brightness(self, msg: Int32) -> None:
        proc = self._motion_proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            return
        lvl = max(0, min(10, int(msg.data)))
        try:
            proc.stdin.write(json.dumps({"led": lvl}) + "\n")
            proc.stdin.flush()
            self.get_logger().info(f"[headlight] Set Go2 front LED brightness -> {lvl}/10")
        except Exception:
            pass

    def _on_cmd_vel(self, msg: Twist) -> None:
        if self._motion_proc is None or self._motion_proc.stdin is None or self._motion_proc.poll() is not None:
            return
        vx = float(msg.linear.x)
        vy = float(msg.linear.y)
        vyaw = float(msg.angular.z)
        if self.heading_hold_kp > 0.0:
            with self._lock:
                current_yaw = float(self._latest_odom[5])
            vx, vy, vyaw = self._heading_hold.apply(vx, vy, vyaw, current_yaw)
        now_m = time.monotonic()
        with self._lock:
            ovx_cur = float(self._latest_twist[0])
            ow_cur = float(self._latest_twist[2])
            pitch_cur = float(self._latest_imu_pitch_deg)
            ax_cur = float(self._latest_imu_ax)
            ff_cur = list(self._latest_foot_forces) if self._latest_foot_forces is not None else None
            front_m_cur = self._latest_front_lidar_m
        vx, vy, vyaw, rear_ev, fwd_ev = self._motion_guard.evaluate(
            vx,
            vy,
            vyaw,
            now_m,
            actual_vx=ovx_cur,
            actual_vyaw=ow_cur,
            pitch_deg=pitch_cur,
            accel_x=ax_cur,
            foot_forces=ff_cur,
            front_lidar_m=front_m_cur,
        )
        if rear_ev is not None:
            m = String()
            m.data = json.dumps(rear_ev)
            self.pub_rear_blocked.publish(m)
            self.get_logger().warning(f"[SAFETY/REAR-GUARD] Halted reverse: {rear_ev}")
        if fwd_ev is not None:
            m = String()
            m.data = json.dumps(fwd_ev)
            self.pub_forward_stall.publish(m)
            self.get_logger().warning(f"[SAFETY/GLASS-BUMP] Forward stall vs clear LiDAR: {fwd_ev}")
        vx, vy, vyaw = apply_go2_stiction_floor(vx, vy, vyaw)
        self._send_motion_cmd(vx, vy, vyaw)
        if (abs(vx) > 0.01 or abs(vy) > 0.01 or abs(vyaw) > 0.01) and (now_m - self._last_cmd_log_mono) >= 1.0:
            self._last_cmd_log_mono = now_m
            with self._lock:
                ovx, _ovy, ow = self._latest_twist
            self.get_logger().info(
                f"[{time.strftime('%H:%M:%S')}] [cmd_vel] cmd=(vx={vx:+.2f}, vy={vy:+.2f}, vyaw={vyaw:+.2f}) | "
                f"actual=(vx={ovx:+.2f}, vyaw={ow:+.2f})"
            )

    def _camera_reader_loop(self) -> None:
        proc = self._cam_proc
        if proc is None or proc.stdout is None:
            return
        while not self._stop_event.is_set():
            hdr = _read_exact(proc.stdout, 4)
            if hdr is None:
                break
            length = struct.unpack(">I", hdr)[0]
            if length == 0 or length > 10_000_000:
                continue
            jpg = _read_exact(proc.stdout, length)
            if jpg is None:
                break
            bgr = decode_jpeg_bgr(jpg)
            if bgr is not None:
                with self._lock:
                    self._latest_bgr = bgr

    def _lookup_robot_in_map(self) -> tuple[str, float, float, float, float]:
        """Return (frame, x, y, z, yaw) of base_link in 'map' if SLAM is active, else 'odom'."""
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", RclTime(), timeout=Duration(seconds=0.02))
            tr = tf.transform.translation
            rot = tf.transform.rotation
            yaw = quaternion_to_yaw(rot.x, rot.y, rot.z, rot.w)
            return "map", float(tr.x), float(tr.y), float(tr.z), yaw
        except Exception:
            with self._lock:
                x, y, z, _, _, yaw = self._latest_odom
            return "odom", x, y, z, yaw

    def _record_aruco_detections(self, detections) -> None:
        if not self.capture_markers or not detections:
            return
        frame, rx, ry, rz, ryaw = self._lookup_robot_in_map()
        changed = False
        for det in detections:
            mid = int(det.id)
            if self.allowed_marker_ids is not None and mid not in self.allowed_marker_ids:
                continue
            dist = float(np.linalg.norm(det.position_world))
            # Ignore unreliable ultra-close or very far detections (> 4.5 m / ~15 ft)
            if dist < 0.15 or dist > 4.5:
                continue
            mx, my, mz = camera_optical_to_map_point(det.position_world, (rx, ry, ryaw), robot_z=rz)
            gx, gy, gyaw = compute_station_approach_pose((mx, my), (rx, ry), standoff_meters=self.standoff_meters)

            prev = self._captured_stations.get(mid)
            if prev is None or prev.get("frame") != frame:
                station_name = "home_station" if mid == 0 else f"station_{mid}"
                station_role = "home" if mid == 0 else "station"
                self._captured_stations[mid] = {
                    "id": mid,
                    "name": station_name,
                    "role": station_role,
                    "frame": frame,
                    "marker_xyz": [round(mx, 3), round(my, 3), round(mz, 3)],
                    "goal_pose": {"x": round(gx, 3), "y": round(gy, 3), "yaw": round(gyaw, 3)},
                    "observations": 1,
                }
                self.get_logger().info(
                    f"Captured {station_name} (ArUco ID {mid}) in '{frame}' at marker=({mx:.2f}, {my:.2f}) -> goal=({gx:.2f}, {gy:.2f}, yaw={gyaw:.2f})"
                )
            else:
                # Exponential moving average refinement as robot views marker from multiple angles
                alpha = 0.25
                pm = prev["marker_xyz"]
                pg = prev["goal_pose"]
                nmx = pm[0] * (1 - alpha) + mx * alpha
                nmy = pm[1] * (1 - alpha) + my * alpha
                nmz = pm[2] * (1 - alpha) + mz * alpha
                ngx = pg["x"] * (1 - alpha) + gx * alpha
                ngy = pg["y"] * (1 - alpha) + gy * alpha
                ngyaw = math.atan2(nmy - ngy, nmx - ngx)
                prev["marker_xyz"] = [round(nmx, 3), round(nmy, 3), round(nmz, 3)]
                prev["goal_pose"] = {"x": round(ngx, 3), "y": round(ngy, 3), "yaw": round(ngyaw, 3)}
                prev["observations"] = int(prev.get("observations", 1)) + 1
            changed = True

        if changed:
            self._save_stations_yaml()

    def _publish_station_markers_cb(self) -> None:
        if not self._captured_stations:
            return
        now = self.get_clock().now().to_msg()
        arr = MarkerArray()
        for mid, info in self._captured_stations.items():
            frame = info.get("frame", "map")
            mx, my, mz = info["marker_xyz"]
            goal = info["goal_pose"]

            # Sphere at exact ArUco marker position
            sphere = Marker()
            sphere.header.stamp = now
            sphere.header.frame_id = frame
            sphere.ns = "aruco_marker"
            sphere.id = mid * 10 + 1
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = float(mx)
            sphere.pose.position.y = float(my)
            sphere.pose.position.z = max(0.15, float(mz))
            sphere.pose.orientation.w = 1.0
            sphere.scale.x = sphere.scale.y = sphere.scale.z = 0.16
            if mid == 0:
                sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = 0.95, 0.25, 0.75, 0.95
            else:
                sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = 0.1, 0.9, 0.45, 0.95
            arr.markers.append(sphere)

            # Arrow at robot approach / docking goal pose
            arrow = Marker()
            arrow.header.stamp = now
            arrow.header.frame_id = frame
            arrow.ns = "aruco_goal"
            arrow.id = mid * 10 + 2
            arrow.type = Marker.ARROW
            arrow.action = Marker.ADD
            arrow.pose.position.x = float(goal["x"])
            arrow.pose.position.y = float(goal["y"])
            arrow.pose.position.z = 0.08
            qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, float(goal["yaw"]))
            arrow.pose.orientation.x, arrow.pose.orientation.y, arrow.pose.orientation.z, arrow.pose.orientation.w = qx, qy, qz, qw
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.35, 0.08, 0.08
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 0.22, 0.74, 0.97, 0.95
            arr.markers.append(arrow)

            # Floating label
            text = Marker()
            text.header.stamp = now
            text.header.frame_id = frame
            text.ns = "aruco_label"
            text.id = mid * 10 + 3
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = float(mx)
            text.pose.position.y = float(my)
            text.pose.position.z = max(0.40, float(mz) + 0.25)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.18
            text.color.r, text.color.g, text.color.b, text.color.a = 1.0, 0.95, 0.2, 1.0
            text.text = "Home Station (ID 0)" if mid == 0 else f"Station ID {mid}"
            arr.markers.append(text)

        self.pub_markers.publish(arr)

    def _on_initialpose_frame_relay(self, msg: PoseWithCovarianceStamped) -> None:
        """If Foxglove/RViz publishes /initialpose in a non-'map' frame (e.g. 'base_link'), transform it into 'map' for AMCL."""
        src_frame = (msg.header.frame_id or "").strip().lstrip("/")
        if not src_frame or src_frame == "map":
            return
        try:
            tf = self.tf_buffer.lookup_transform("map", src_frame, RclTime(), timeout=Duration(seconds=0.1))
        except Exception as exc:
            self.get_logger().warning(
                f"Cannot transform /initialpose from '{src_frame}' to 'map' ({exc}); switch Foxglove Display Frame to 'map'."
            )
            return

        tr = tf.transform.translation
        rot = tf.transform.rotation
        tf_yaw = quaternion_to_yaw(rot.x, rot.y, rot.z, rot.w)
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        pose_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        mx, my, myaw = transform_2d_pose_with_tf(float(p.x), float(p.y), pose_yaw, float(tr.x), float(tr.y), tf_yaw)

        out = PoseWithCovarianceStamped()
        out.header.stamp = BuiltinTime(sec=0, nanosec=0)
        out.header.frame_id = "map"
        out.pose.pose.position.x = mx
        out.pose.pose.position.y = my
        out.pose.pose.position.z = 0.0
        qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, myaw)
        out.pose.pose.orientation.x = qx
        out.pose.pose.orientation.y = qy
        out.pose.pose.orientation.z = qz
        out.pose.pose.orientation.w = qw
        out.pose.covariance = list(msg.pose.covariance)
        if out.pose.covariance[0] == 0.0 and out.pose.covariance[7] == 0.0:
            out.pose.covariance[0] = 0.25
            out.pose.covariance[7] = 0.25
            out.pose.covariance[35] = 0.15
        self.pub_initialpose.publish(out)
        self.get_logger().info(
            f"Converted /initialpose from '{src_frame}' -> 'map' (x={mx:.2f}, y={my:.2f}, yaw={myaw:.2f}) for AMCL."
        )

    def _on_goal_pose_relay(self, msg: PoseStamped) -> None:
        """Sanitize /goal_pose from remote Foxglove clients (fix non-'map' frame or laptop clock skew)."""
        src_frame = (msg.header.frame_id or "").strip().lstrip("/")
        stamp_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        now_sec = float(self.get_clock().now().nanoseconds) * 1e-9
        if not needs_pose_sanitization(src_frame, stamp_sec, now_sec):
            return

        p = msg.pose.position
        q = msg.pose.orientation
        mx, my = float(p.x), float(p.y)
        myaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)

        if src_frame and src_frame != "map":
            try:
                tf = self.tf_buffer.lookup_transform("map", src_frame, RclTime(), timeout=Duration(seconds=0.1))
            except Exception as exc:
                self.get_logger().warning(
                    f"Cannot transform /goal_pose from '{src_frame}' to 'map' ({exc}); switch Foxglove Display Frame to 'map'."
                )
                return
            tr = tf.transform.translation
            rot = tf.transform.rotation
            tf_yaw = quaternion_to_yaw(rot.x, rot.y, rot.z, rot.w)
            mx, my, myaw = transform_2d_pose_with_tf(mx, my, myaw, float(tr.x), float(tr.y), tf_yaw)

        out = PoseStamped()
        out.header.stamp = BuiltinTime(sec=0, nanosec=0)
        out.header.frame_id = "map"
        out.pose.position.x = mx
        out.pose.position.y = my
        out.pose.position.z = 0.0
        qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, myaw)
        out.pose.orientation.x = qx
        out.pose.orientation.y = qy
        out.pose.orientation.z = qz
        out.pose.orientation.w = qw
        self.pub_goal_pose.publish(out)
        self.get_logger().info(
            f"Sanitized /goal_pose (frame='{src_frame or 'map'}', skew={now_sec - stamp_sec:+.2f}s) -> 'map' "
            f"(x={mx:.2f}, y={my:.2f}, yaw={myaw:.2f}) with latest-TF stamp."
        )

    def _trigger_amcl_nomotion_updates(self, count: int = 4, delay_sec: float = 0.15) -> None:
        """Snap AMCL particles onto the live /scan immediately after seeding /initialpose without moving."""
        def _worker() -> None:
            for _ in range(count):
                if self._stop_event.is_set():
                    return
                time.sleep(delay_sec)
                try:
                    if self._nomotion_client.service_is_ready():
                        self._nomotion_client.call_async(EmptySrv.Request())
                except Exception:
                    return

        threading.Thread(target=_worker, daemon=True).start()

    def _publish_initial_pose(
        self,
        x: float,
        y: float,
        yaw: float,
        source: str,
        pos_var: float = 0.20,
        yaw_var: float = 0.10,
    ) -> None:
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self._get_sync_tf_stamp()
        msg.header.frame_id = "map"
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = 0.0
        qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, float(yaw))
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        # Tight-to-moderate covariance so AMCL immediately tightens onto nearby LiDAR corridor walls
        cov = [0.0] * 36
        cov[0] = float(pos_var)   # x variance (m^2)
        cov[7] = float(pos_var)   # y variance (m^2)
        cov[35] = float(yaw_var)  # yaw variance (rad^2)
        msg.pose.covariance = cov
        self.pub_initialpose.publish(msg)
        self._localized_once = True
        self._last_reloc_mono = time.monotonic()
        self._trigger_amcl_nomotion_updates()
        self.get_logger().info(
            f"Auto-localized in 'map' from {source} at x={x:.2f}, y={y:.2f}, yaw={yaw:.2f} -> published /initialpose to AMCL."
        )

    def _on_relocalize_srv(self, _req, resp):
        if self._global_localizer is None and not self._captured_stations:
            resp.success = False
            resp.message = "No map YAML or stations loaded for self-localization."
            return resp
        self._localized_once = False
        self._loc_samples.clear()
        started = self._start_global_localize_worker(allow_spin=self.spin_localize or self.enable_cmd_vel)
        resp.success = True
        resp.message = (
            "Started hybrid ArUco + 2D LiDAR self-localization."
            if started
            else "Self-localization already in progress."
        )
        return resp

    def _start_global_localize_worker(self, allow_spin: bool = False) -> bool:
        with self._reloc_worker_lock:
            if self._reloc_worker_running:
                return False
            self._reloc_worker_running = True
        threading.Thread(
            target=self._run_global_localize_cascade,
            args=(allow_spin,),
            daemon=True,
        ).start()
        return True

    def _run_global_localize_cascade(self, allow_spin: bool) -> None:
        try:
            # Wait up to 25 s for AMCL to subscribe to /initialpose and LiDAR wall cloud to arrive
            deadline = time.monotonic() + 25.0
            while not self._stop_event.is_set() and time.monotonic() < deadline:
                if self._localized_once:
                    return
                with self._lock:
                    has_scan = self._latest_wall_base is not None and self._latest_wall_base.shape[0] >= 40
                if self.pub_initialpose.get_subscription_count() > 0 and has_scan:
                    break
                time.sleep(0.25)

            if self._stop_event.is_set() or self._localized_once:
                return
            if self.pub_initialpose.get_subscription_count() == 0:
                self.get_logger().warning("Global self-localization timed out waiting for AMCL /initialpose subscriber.")
                return

            # Give front camera ~1.2 s first so Stage 1A ArUco gets priority if standing in front of a marker
            aruco_wait_end = time.monotonic() + 1.2
            while not self._stop_event.is_set() and time.monotonic() < aruco_wait_end:
                if self._localized_once:
                    return
                time.sleep(0.10)

            if self._global_localizer is None:
                return

            # Stage 1B: Passive instant 2D LiDAR global scan match (zero robot motion)
            with self._lock:
                pts_passive = None if self._latest_wall_base is None else self._latest_wall_base.copy()
            if pts_passive is not None:
                res = self._global_localizer.localize_scan(pts_passive, min_rays=40, min_score=0.72, min_margin=0.08)
                if self._localized_once:
                    return
                self.get_logger().info(
                    f"Stage 1B passive 2D LiDAR match: pose=({res.x:.2f}, {res.y:.2f}, yaw={res.yaw:.2f}) "
                    f"score={res.score:.3f} runner_up={res.runner_up_score:.3f} margin={res.margin:+.3f} "
                    f"rays={res.num_rays} ({res.elapsed_ms:.0f} ms)"
                )
                if res.is_confident and not self._localized_once:
                    self._publish_initial_pose(
                        res.x,
                        res.y,
                        res.yaw,
                        f"Stage 1B passive 2D LiDAR match (score={res.score:.3f}, margin={res.margin:+.3f})",
                        pos_var=0.18,
                        yaw_var=0.08,
                    )
                    return

            if self._localized_once:
                return

            # Stage 2: Gentle 360-deg look-around spin fallback when passive match is ambiguous
            if not allow_spin or not self.enable_cmd_vel or self._motion_proc is None or self._motion_proc.poll() is not None:
                self.get_logger().info(
                    "Passive LiDAR match ambiguous and auto-spin disabled/unavailable; "
                    "waiting for ArUco marker, Foxglove /initialpose, or /go2/relocalize."
                )
                return

            self.get_logger().info(
                "Stage 2 active self-localization: starting gentle 360-deg look-around spin (0.45 rad/s) "
                "to spot any ArUco station or build a full 360-deg LiDAR map match..."
            )
            with self._lock:
                self._spin_wall_clouds_odom.clear()
                self._spin_accum_active = True
                prev_yaw = float(self._latest_odom[5])

            total_yaw = 0.0
            spin_deadline = time.monotonic() + 14.5
            try:
                while not self._stop_event.is_set() and time.monotonic() < spin_deadline:
                    if self._localized_once:
                        self.get_logger().info("Stage 2 spin stopped early: ArUco station marker locked pose!")
                        return
                    self._send_motion_cmd(0.0, 0.0, 0.45)
                    time.sleep(0.15)
                    with self._lock:
                        cur_yaw = float(self._latest_odom[5])
                    dyaw = abs(math.atan2(math.sin(cur_yaw - prev_yaw), math.cos(cur_yaw - prev_yaw)))
                    total_yaw += dyaw
                    prev_yaw = cur_yaw
                    if total_yaw >= math.radians(340.0):
                        break
            finally:
                self._send_motion_cmd(0.0, 0.0, 0.0)
                with self._lock:
                    self._spin_accum_active = False

            if self._stop_event.is_set() or self._localized_once:
                return

            time.sleep(0.30)
            with self._lock:
                clouds = list(self._spin_wall_clouds_odom)
                cur_odom = self._latest_odom
            if not clouds:
                return

            accum_360_odom = np.concatenate(clouds, axis=0)
            pts_360_base = filter_robot_self_points(odom_cloud_to_base_link(accum_360_odom, cur_odom))
            res360 = self._global_localizer.localize_scan(pts_360_base, min_rays=60, min_score=0.68, min_margin=0.05)
            self.get_logger().info(
                f"Stage 2 360-deg LiDAR match: pose=({res360.x:.2f}, {res360.y:.2f}, yaw={res360.yaw:.2f}) "
                f"score={res360.score:.3f} runner_up={res360.runner_up_score:.3f} margin={res360.margin:+.3f} "
                f"rays={res360.num_rays} ({res360.elapsed_ms:.0f} ms)"
            )
            if not self._localized_once and res360.score >= 0.65 and res360.margin >= 0.04:
                self._publish_initial_pose(
                    res360.x,
                    res360.y,
                    res360.yaw,
                    f"Stage 2 360-deg LiDAR scan match (score={res360.score:.3f}, margin={res360.margin:+.3f})",
                    pos_var=0.16,
                    yaw_var=0.07,
                )
            else:
                self.get_logger().warning(
                    "360-deg LiDAR scan match remained ambiguous; walk near any ArUco station (0–4) or set pose in Foxglove."
                )
        except Exception as exc:
            self.get_logger().warning(f"Global self-localization worker error: {exc}")
        finally:
            with self._reloc_worker_lock:
                self._reloc_worker_running = False

    def _start_station_localize_cb(self) -> None:
        if self._localized_once or self.start_station is None:
            return
        if self.pub_initialpose.get_subscription_count() == 0:
            return
        info = self._captured_stations.get(int(self.start_station))
        if info is None:
            self.get_logger().warning(
                f"--start-station {self.start_station} not found in loaded stations {sorted(self._captured_stations.keys())}."
            )
            self._localized_once = True
            return
        goal = info["goal_pose"]
        name = info.get("name", f"station_{self.start_station}")
        self._publish_initial_pose(
            float(goal["x"]),
            float(goal["y"]),
            float(goal["yaw"]),
            f"--start-station {self.start_station} ({name})",
        )

    def _try_auto_localize_from_aruco(self, detections) -> None:
        if not self.auto_localize or not detections:
            return
        if self.pub_initialpose.get_subscription_count() == 0:
            return
        now_mono = time.monotonic()
        is_recovery_mode = self._localized_once
        if is_recovery_mode:
            # Stage 3 continuous drift / kidnapped-robot watchdog (30 s cooldown, low turn rate)
            if (now_mono - self._last_reloc_mono) < 30.0 or abs(self._last_cmd_vyaw) > 0.20:
                return
        max_dist = 2.5 if is_recovery_mode else 3.5
        max_spread = 0.20 if is_recovery_mode else 0.25

        for det in detections:
            mid = int(det.id)
            info = self._captured_stations.get(mid)
            if info is None:
                continue
            dist = float(np.linalg.norm(det.position_world))
            if dist < 0.20 or dist > max_dist:
                continue
            rx, ry, ryaw = estimate_robot_pose_from_station_marker(det.position_world, det.rvec, info)
            buf = self._loc_samples.setdefault(mid, [])
            if buf:
                px, py, _ = buf[-1]
                if math.hypot(rx - px, ry - py) > 0.35:
                    buf.clear()
            buf.append((rx, ry, ryaw))
            if len(buf) >= 5:
                xs = [p[0] for p in buf]
                ys = [p[1] for p in buf]
                spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                if spread <= max_spread:
                    avg_x = float(np.mean(xs))
                    avg_y = float(np.mean(ys))
                    avg_yaw = math.atan2(
                        float(np.mean([math.sin(p[2]) for p in buf])),
                        float(np.mean([math.cos(p[2]) for p in buf])),
                    )
                    name = info.get("name", f"station_{mid}")
                    buf.clear()
                    if is_recovery_mode:
                        frame, cx, cy, _, cyaw = self._lookup_robot_in_map()
                        if frame != "map" or not should_relocalize_from_aruco_drift((cx, cy, cyaw), (avg_x, avg_y, avg_yaw)):
                            return
                        self._publish_initial_pose(
                            avg_x,
                            avg_y,
                            avg_yaw,
                            f"Stage 3 ArUco drift/kidnap recovery ({name}, ID {mid})",
                            pos_var=0.16,
                            yaw_var=0.08,
                        )
                        return
                    self._publish_initial_pose(
                        avg_x,
                        avg_y,
                        avg_yaw,
                        f"Stage 1A {name} (ArUco ID {mid})",
                        pos_var=0.16,
                        yaw_var=0.08,
                    )
                    return
                buf.pop(0)

    def _camera_publish_cb(self) -> None:
        if self.mock:
            bgr = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(bgr, "Go2 Camera Mock Feed", (160, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (56, 189, 248), 2)
        else:
            with self._lock:
                bgr = self._latest_bgr
                self._latest_bgr = None

        if bgr is None:
            return

        now = self.get_clock().now().to_msg()
        need_raw = self.pub_cam_raw.get_subscription_count() > 0
        need_raw_comp = self.pub_cam_raw_comp.get_subscription_count() > 0
        if need_raw or need_raw_comp:
            if need_raw:
                self.pub_cam_raw.publish(numpy_bgr_to_ros_image(bgr, now, "front_camera"))
            if need_raw_comp:
                raw_small = bgr
                if raw_small.shape[1] > 640:
                    scale = 640.0 / float(raw_small.shape[1])
                    raw_small = cv2.resize(raw_small, (640, max(1, int(raw_small.shape[0] * scale))), interpolation=cv2.INTER_AREA)
                self.pub_cam_raw_comp.publish(numpy_bgr_to_compressed_image(raw_small, now, "front_camera"))

        detections = self.detector.detect(bgr)
        self._record_aruco_detections(detections)
        self._try_auto_localize_from_aruco(detections)

        if self.pub_aruco_detections.get_subscription_count() > 0:
            fh, fw = bgr.shape[:2]
            map_frame, _rx, _ry, _rz, robot_yaw_map = self._lookup_robot_in_map()
            det_list = []
            for d in detections:
                pts = np.asarray(d.corners, dtype=np.float32).reshape((-1, 2))
                cx = float(pts[:, 0].mean()) / max(1.0, float(fw))
                cy = float(pts[:, 1].mean()) / max(1.0, float(fh))
                tx_v = float(d.position_world[0])
                tz_v = float(d.position_world[2])
                lat_m = None
                st_info = self._captured_stations.get(int(d.id))
                if map_frame == "map" and st_info is not None and "goal_pose" in st_info:
                    lat_m = round(
                        compute_marker_lateral_offset(
                            tx_v,
                            tz_v,
                            robot_yaw_map,
                            float(st_info["goal_pose"]["yaw"]),
                            cam_x_offset=float(CAM_OFFSET_IN_BASE[0]),
                        ),
                        4,
                    )
                det_list.append({
                    "id": int(d.id),
                    "cx_norm": round(cx, 4),
                    "cy_norm": round(cy, 4),
                    "tx": round(tx_v, 4),
                    "tz": round(tz_v, 4),
                    "lateral_m": lat_m,
                })
            s_msg = String()
            s_msg.data = json.dumps({
                "stamp": round(time.monotonic(), 3),
                "width": int(fw),
                "height": int(fh),
                "detections": det_list,
            })
            self.pub_aruco_detections.publish(s_msg)

        need_aruco = self.pub_cam_aruco.get_subscription_count() > 0
        need_aruco_comp = self.pub_cam_aruco_comp.get_subscription_count() > 0
        if need_aruco or need_aruco_comp:
            vis = draw_aruco_overlay(bgr, detections, allowed_ids=self.allowed_marker_ids)
            if vis.shape[1] > 640:
                scale = 640.0 / float(vis.shape[1])
                vis = cv2.resize(vis, (640, max(1, int(vis.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            with self._lock:
                vlm_sc = self._vlm_overlay_scene
                vlm_st = self._vlm_overlay_status
                vlm_age = time.monotonic() - self._vlm_overlay_mono if self._vlm_overlay_mono > 0 else 999.0
            if vlm_age <= 90.0 and (vlm_sc is not None or vlm_st):
                vh, vw = vis.shape[:2]
                bar = vis.copy()
                cv2.rectangle(bar, (0, vh - 46), (vw, vh), (18, 24, 36), -1)
                cv2.addWeighted(bar, 0.76, vis, 0.24, 0, vis)
                if vlm_sc is not None:
                    # Draw 2D bounding boxes around detected objects (tables, doors, chairs — never people!) on mirrored camera feed
                    for obj in (vlm_sc.get("projected_objects") or [])[:8]:
                        cat = str(obj.get("category") or "").lower()
                        lbl = str(obj.get("label") or "obj")
                        if cat == "person" or "person" in lbl.lower():
                            continue
                        st = str(obj.get("state") or "").strip().lower()
                        pers = str(obj.get("persistence") or ("temporary" if "chair" in lbl.lower() else "static"))
                        bbox = obj.get("bbox_1000")
                        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                            bx1 = int(max(2, min(vw - 6, round(float(bbox[0]) / 1000.0 * vw))))
                            by1 = int(max(4, min(vh - 52, round(float(bbox[1]) / 1000.0 * vh))))
                            bx2 = int(max(bx1 + 8, min(vw - 2, round(float(bbox[2]) / 1000.0 * vw))))
                            by2 = int(max(by1 + 8, min(vh - 48, round(float(bbox[3]) / 1000.0 * vh))))
                        else:
                            xc = int(max(24, min(vw - 24, float(obj.get("x_norm", 0.5) or 0.5) * vw)))
                            dm = max(0.7, min(4.5, float(obj.get("approx_dist_m", obj.get("dist_m", 2.0)) or 2.0)))
                            sc = 1.8 / dm
                            bw = max(44, min(int(vw * 0.42), int(vw * (0.22 if cat == "surface" else 0.16) * sc)))
                            bh = max(40, min(int(vh * 0.58), int(vh * (0.42 if cat == "door" else 0.25) * sc)))
                            bx1 = max(2, min(vw - bw - 2, xc - bw // 2))
                            by1 = max(4, min(vh - bh - 50, int(vh * 0.48) - bh // 2))
                            bx2, by2 = min(vw - 2, bx1 + bw), min(vh - 48, by1 + bh)
                        if cat == "door":
                            bcol = (94, 197, 34) if st == "open" else (45, 145, 255)
                        elif pers == "temporary":
                            bcol = (45, 210, 255)
                        else:
                            bcol = (255, 215, 40)
                        cv2.rectangle(vis, (bx1, by1), (bx2, by2), bcol, 2, cv2.LINE_AA)
                        tag = f"{lbl}{('[' + st.upper() + ']') if st else ('[TEMP]' if pers == 'temporary' else '')}"
                        cv2.putText(vis, tag, (bx1 + 2, max(16, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, bcol, 1, cv2.LINE_AA)

                    top_txt = (
                        f"VERI-SOMA [{vlm_sc.get('model', 'vlm')} {vlm_sc.get('latency_ms', 0):.0f}ms] "
                        f"{vlm_sc.get('cognitive_action', '')} | Risk:{float(vlm_sc.get('risk_prob', 0))*100:.0f}% "
                        f"D:{float(vlm_sc.get('disagreement', 0)):.2f}"
                    )
                    bot_txt = str(vlm_sc.get("scene_summary") or vlm_st)[:88]
                else:
                    top_txt = "VERI-SOMA Active"
                    bot_txt = vlm_st[:88]
                cv2.putText(vis, top_txt, (8, vh - 27), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (80, 230, 140), 1, cv2.LINE_AA)
                cv2.putText(vis, bot_txt, (8, vh - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 245, 255), 1, cv2.LINE_AA)
            if need_aruco:
                self.pub_cam_aruco.publish(numpy_bgr_to_ros_image(vis, now, "front_camera"))
            if need_aruco_comp:
                self.pub_cam_aruco_comp.publish(numpy_bgr_to_compressed_image(vis, now, "front_camera"))

    def _state_publish_cb(self) -> None:
        if self._stop_event.is_set() or not rclpy.ok():
            return
        now = self.get_clock().now().to_msg()
        with self._lock:
            x, y, z, roll, pitch, yaw = self._latest_odom
            vx_b, vy_b, vyaw_b = self._latest_twist
            joints = list(self._latest_joints)

        qx, qy, qz, qw = rpy_to_quaternion(roll, pitch, yaw)

        now_m = time.monotonic()
        if not self.use_ekf:
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = "odom"
            t.child_frame_id = "base_link"
            t.transform.translation.x = x
            t.transform.translation.y = y
            t.transform.translation.z = z
            t.transform.rotation.x = qx
            t.transform.rotation.y = qy
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            self.tf_broadcaster.sendTransform(t)
            with self._lock:
                self._last_odom_tf_stamp = now
                self._last_odom_tf_mono = now_m

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = z
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.pose.covariance = [
            0.04, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.04, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.09, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.02, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.02, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.005,
        ]
        odom.twist.twist.linear.x = float(vx_b)
        odom.twist.twist.linear.y = float(vy_b)
        odom.twist.twist.angular.z = float(vyaw_b)
        odom.twist.covariance = [
            0.04, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.04, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.09, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.02, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.02, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.04,
        ]
        self.pub_odom.publish(odom)

        js = JointState()
        js.header.stamp = now
        js.name = GO2_JOINT_NAMES
        js.position = joints
        self.pub_joints.publish(js)

        if self.mock:
            self.pub_imu.publish(
                sport_imu_to_ros_imu((qw, qx, qy, qz), (0.0, 0.0, float(vyaw_b)), (0.0, 0.0, 9.81), now, "imu_link")
            )
            angles = np.linspace(-math.pi, math.pi, 180, dtype=np.float32)
            pts = np.column_stack((1.8 * np.cos(angles), 1.8 * np.sin(angles), np.full_like(angles, 0.25)))
            self.pub_lidar.publish(numpy_xyz_to_ros_pointcloud2(pts, now, "utlidar_lidar"))
            self.pub_scan.publish(xyz_to_laserscan(pts + LIDAR_OFFSET_IN_BASE, now, frame_id="base_link"))
        elif (now_m - self._last_scan_pub_mono) >= 0.35:
            # Keepalive all-inf /scan if /utlidar/cloud_deskewed stalls so AMCL keeps refreshing map->odom TF
            self.pub_scan.publish(
                xyz_to_laserscan(
                    np.empty((0, 3), dtype=np.float32),
                    now,
                    frame_id="base_link",
                    min_z=-1.0,
                    max_z=2.5,
                    min_range=0.25,
                    max_range=12.0,
                    num_bins=360,
                )
            )
            self._last_scan_pub_mono = now_m
            if (
                self._last_lidar_rx_mono > 0.0
                and (now_m - self._last_lidar_rx_mono) >= 1.0
                and (now_m - self._last_lidar_warn_mono) >= 5.0
            ):
                self._last_lidar_warn_mono = now_m
                self.get_logger().warning(
                    f"/utlidar/cloud_deskewed silent for {now_m - self._last_lidar_rx_mono:.1f}s — "
                    "publishing keepalive /scan so AMCL map->odom TF stays active."
                )

    def destroy_node(self) -> None:
        self._save_stations_yaml(force=True)
        self._stop_event.set()
        for proc in (self._cam_proc, self._motion_proc):
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
        super().destroy_node()


def parse_marker_ids(raw: str) -> Optional[Set[int]]:
    if not raw or not raw.strip():
        return None
    return {int(tok.strip()) for tok in raw.split(",") if tok.strip()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unitree Go2 SLAM + ArUco Station Capture + RViz2 Bridge")
    parser.add_argument("--iface", default="enP8p1s0", help="Unitree Go2 SDK2 DDS interface (default: enP8p1s0)")
    parser.add_argument("--aruco-dict", default="DICT_6X6_250", help="OpenCV ArUco dictionary (default: DICT_6X6_250)")
    parser.add_argument("--marker-size", type=float, default=0.06, help="Physical ArUco marker side length in metres (default: 0.06)")
    parser.add_argument("--camera-hz", type=float, default=12.0, help="Camera publish rate in Hz (default: 12)")
    parser.add_argument("--stations-yaml", default="maps/stations.yaml", help="YAML file to save/load ArUco stations")
    parser.add_argument("--marker-ids", default="0,1,2,3,4", help="Comma-separated ArUco IDs to capture (default: 0,1,2,3,4)")
    parser.add_argument("--standoff", type=float, default=0.60, help="Goal standoff distance in front of marker (m)")
    parser.add_argument("--enable-cmd-vel", action="store_true", help="Bridge /cmd_vel -> Go2 SportClient.Move")
    parser.add_argument("--heading-hold-kp", type=float, default=1.2, help="IMU heading-hold gain when walking straight (0 disables)")
    parser.add_argument("--yaw-trim-per-vx", type=float, default=0.0, help="Feedforward yaw trim rad/s per m/s forward (+ turns left)")
    parser.add_argument("--no-capture", action="store_true", help="Display loaded stations without overwriting YAML")
    parser.add_argument("--fresh-stations", action="store_true", help="Start a fresh station list for a new SLAM map (backs up prior YAML)")
    parser.add_argument("--auto-localize", action="store_true", help="Auto-publish /initialpose via ArUco + 2D LiDAR global scan matcher")
    parser.add_argument("--start-station", type=int, default=None, help="Immediately localize AMCL at this station ID from stations.yaml")
    parser.add_argument("--map-yaml", default=None, help="Saved map .yaml path for 2D LiDAR global scan matching (e.g. maps/room.yaml)")
    parser.add_argument("--spin-localize", action="store_true", help="Allow gentle 360-deg look-around spin if passive self-localization is ambiguous")
    parser.add_argument("--use-ekf", action="store_true", help="Defer odom->base_link TF broadcast to robot_localization ekf_node")
    parser.add_argument("--mock", action="store_true", help="Publish synthetic URDF + camera + LiDAR + IMU for offline testing")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stations_path = (REPO_ROOT / args.stations_yaml) if args.stations_yaml else None
    map_yaml_path = None
    if args.map_yaml:
        raw_mp = Path(args.map_yaml)
        map_yaml_path = raw_mp if raw_mp.is_absolute() else (REPO_ROOT / raw_mp)
    rclpy.init()
    node = Go2RVizBridgeNode(
        iface=args.iface,
        aruco_dict=args.aruco_dict,
        marker_size=args.marker_size,
        camera_hz=args.camera_hz,
        mock=args.mock,
        stations_yaml=stations_path,
        allowed_marker_ids=parse_marker_ids(args.marker_ids),
        standoff_meters=args.standoff,
        enable_cmd_vel=args.enable_cmd_vel,
        capture_markers=not args.no_capture,
        fresh_stations=args.fresh_stations,
        heading_hold_kp=args.heading_hold_kp,
        yaw_trim_per_vx=args.yaw_trim_per_vx,
        auto_localize=args.auto_localize,
        start_station=args.start_station,
        map_yaml=map_yaml_path,
        spin_localize=args.spin_localize,
        use_ekf=args.use_ekf,
    )
    executor = MultiThreadedExecutor(num_threads=5)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node._stop_event.set()
        try:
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
