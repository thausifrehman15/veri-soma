"""SDK2 DDS adapter for Unitree Go2 L1 LiDAR with 2D horizontal slice."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

try:
    from .interfaces import LidarScan
    from .unitree_base import init_sdk2_channel
except ImportError:
    from interfaces import LidarScan
    from unitree_base import init_sdk2_channel

logger = logging.getLogger(__name__)


def extract_2d_slice(points: np.ndarray, min_height: float = 0.01, max_height: float = 0.30) -> np.ndarray:
    """Extract a 2D horizontal slice from a 3D point cloud.

    Keeps points whose ``z`` coordinate lies within ``[min_height, max_height]``
    and projects them to the ``(x, y)`` plane.
    """
    if points.ndim != 2 or points.shape[1] < 3:
        return np.empty((0, 2), dtype=np.float32)

    mask = (points[:, 2] >= min_height) & (points[:, 2] <= max_height)
    slice_2d = points[mask, :2]
    return slice_2d


def parse_pointcloud2(msg) -> np.ndarray:
    """Unpack a sensor_msgs/PointCloud2 DDS/ROS2 message into an (N, 3) float32 array."""
    point_step = int(getattr(msg, "point_step", 0) or 0)
    raw_data = getattr(msg, "data", None)
    if point_step < 12 or raw_data is None or len(raw_data) < point_step:
        return np.empty((0, 3), dtype=np.float32)

    # Use zero-copy buffer protocol when raw_data is array.array / bytes / bytearray / memoryview / ndarray
    try:
        buf = memoryview(raw_data)
        if buf.format != "B" or buf.ndim != 1:
            buf = buf.cast("B")
    except TypeError:
        buf = memoryview(bytes(raw_data))

    num_points = len(buf) // point_step
    if num_points <= 0:
        return np.empty((0, 3), dtype=np.float32)

    offsets = {"x": 0, "y": 4, "z": 8}
    for field in getattr(msg, "fields", []) or []:
        name = getattr(field, "name", "")
        if name in offsets:
            offsets[name] = int(getattr(field, "offset", offsets[name]))

    endian = ">" if bool(getattr(msg, "is_bigendian", False)) else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": point_step,
        }
    )
    structured = np.frombuffer(buf[: num_points * point_step], dtype=dtype)
    xyz = np.empty((num_points, 3), dtype=np.float32)
    xyz[:, 0] = structured["x"]
    xyz[:, 1] = structured["y"]
    xyz[:, 2] = structured["z"]
    finite_mask = np.isfinite(xyz).all(axis=1)
    return xyz[finite_mask]


class UnitreeGo2LidarAdapter:
    """Adapter that reads the Go2 L1 LiDAR point cloud via SDK2 DDS and
    provides a 2D horizontal slice suitable for obstacle-filter checks.
    """

    def __init__(
        self,
        pointcloud_topic: str = "rt/utlidar/cloud",
        *,
        min_height: float = 0.05,
        max_height: float = 1.50,
    ):
        self.pointcloud_topic = pointcloud_topic
        self.min_height = min_height
        self.max_height = max_height
        self._last_points_3d: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._lock = threading.Lock()
        self._subscriber = None
        self.sdk2_connected: bool = False

    def connect_sdk2(self, network_interface: str = "", topic: Optional[str] = None) -> bool:
        """Subscribe to the Go2 L1 LiDAR PointCloud2_ DDS topic."""
        if not init_sdk2_channel(network_interface):
            return False

        try:
            from unitree_sdk2py.core.channel import ChannelSubscriber
            from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
        except ImportError as exc:
            logger.warning("Failed to import Unitree Go2 PointCloud2_ DDS types: %s", exc)
            return False

        sub_topic = topic or self.pointcloud_topic

        def _on_cloud(msg) -> None:
            try:
                pts = parse_pointcloud2(msg)
                if pts.size > 0:
                    self.set_last_points(pts)
            except Exception as exc:
                logger.debug("Error parsing L1 LiDAR PointCloud2_: %s", exc)

        self._subscriber = ChannelSubscriber(sub_topic, PointCloud2_)
        self._subscriber.Init(_on_cloud, 10)
        self.sdk2_connected = True
        logger.info("Connected UnitreeGo2LidarAdapter to SDK2 DDS topic %s.", sub_topic)
        return True

    @staticmethod
    def _default_point_reader() -> np.ndarray:
        """Return an empty Nx3 array."""
        return np.empty((0, 3), dtype=np.float32)

    def read_lidar_scan(self) -> Optional[LidarScan]:
        """Return the latest LiDAR scan as a ``LidarScan`` with a 2D slice."""
        with self._lock:
            points_3d = self._last_points_3d
        points_2d = extract_2d_slice(points_3d, self.min_height, self.max_height)

        return LidarScan(
            points=points_2d,
            timestamp_seconds=time.time(),
            lidar_name="unitree_go2_l1",
        )

    def set_last_points(self, points_3d: np.ndarray) -> None:
        """Inject the latest 3D point cloud (N, 3) from the SDK2 subscriber."""
        arr = np.asarray(points_3d, dtype=np.float32)
        with self._lock:
            self._last_points_3d = arr
