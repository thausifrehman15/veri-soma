"""Robot-independent interfaces and sensor data structures for Unitree Go2 SLAM & VLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np


@dataclass(frozen=True)
class RobotPose:
    position: np.ndarray
    orientation: np.ndarray


@dataclass(frozen=True)
class RobotMotionCommand:
    forward_meters_per_second: float = 0.0
    lateral_meters_per_second: float = 0.0
    yaw_radians_per_second: float = 0.0


@dataclass(frozen=True)
class CameraFrame:
    pixels: np.ndarray
    timestamp_seconds: float
    camera_name: str = "camera"


@dataclass(frozen=True)
class LidarScan:
    points: np.ndarray
    timestamp_seconds: float
    lidar_name: str = "lidar"


class MobileRobotAdapter(Protocol):
    """Minimal interface used by navigation and mission code."""

    def read_robot_pose(self) -> RobotPose:
        ...

    def send_motion_command(self, command: RobotMotionCommand) -> None:
        ...

    def stop_robot(self) -> None:
        ...


class CameraAdapter(Protocol):
    """Minimal interface for a robot camera."""

    def read_camera_frame(self) -> Optional[CameraFrame]:
        ...


class LidarAdapter(Protocol):
    """Minimal interface for a 3D or 2D LiDAR."""

    def read_lidar_scan(self) -> Optional[LidarScan]:
        ...
