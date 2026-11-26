"""SDK2 DDS adapter for Unitree Go2 built-in camera."""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import numpy as np

try:
    from .interfaces import CameraFrame
    from .unitree_base import init_sdk2_channel
except ImportError:
    from interfaces import CameraFrame
    from unitree_base import init_sdk2_channel

logger = logging.getLogger(__name__)


def decode_jpeg_bgr(data) -> Optional[np.ndarray]:
    """Decode JPEG bytes returned by Go2 VideoClient.GetImageSample() into a BGR ndarray."""
    if not data:
        return None
    try:
        import cv2
    except ImportError:
        logger.warning("OpenCV (cv2) is required to decode Go2 camera JPEG frames.")
        return None

    buf = np.frombuffer(bytes(data), dtype=np.uint8)
    if buf.size == 0:
        return None
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return image


class UnitreeGo2CameraAdapter:
    """Adapter that pulls frames from the Go2 built-in front camera via SDK2 VideoClient."""

    def __init__(
        self,
        image_topic: str = "/rt/usbcam/image",
        *,
        frame_reader: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ):
        self.image_topic = image_topic
        self._frame_reader: Callable[[], Optional[np.ndarray]] = frame_reader or self._default_reader
        self._video_client = None
        self.sdk2_connected: bool = False

    def connect_sdk2(self, network_interface: str = "", timeout_seconds: float = 3.0) -> bool:
        """Connect to the built-in Go2 front camera via unitree_sdk2py VideoClient."""
        if not init_sdk2_channel(network_interface):
            return False

        try:
            from unitree_sdk2py.go2.video.video_client import VideoClient
        except ImportError as exc:
            logger.warning("Failed to import Unitree Go2 VideoClient: %s", exc)
            return False

        client = VideoClient()
        client.SetTimeout(timeout_seconds)
        client.Init()
        self._video_client = client
        self._frame_reader = self._sdk2_frame_reader
        self.sdk2_connected = True
        logger.info("Connected UnitreeGo2CameraAdapter to SDK2 VideoClient.")
        return True

    def _sdk2_frame_reader(self) -> Optional[np.ndarray]:
        if self._video_client is None:
            return None
        try:
            code, data = self._video_client.GetImageSample()
            if code != 0 or not data:
                return None
            return decode_jpeg_bgr(data)
        except Exception as exc:
            logger.debug("Go2 VideoClient frame fetch failed: %s", exc)
            return None

    @staticmethod
    def _default_reader() -> np.ndarray:
        """Placeholder default reader – returns an empty array."""
        return np.empty((480, 640, 3), dtype=np.uint8)

    def read_camera_frame(self) -> Optional[CameraFrame]:
        """Return the latest camera frame wrapped in a ``CameraFrame`` (BGR uint8)."""
        pixels = self._frame_reader()
        if pixels is None:
            return None
        return CameraFrame(
            pixels=np.asarray(pixels, dtype=np.uint8),
            timestamp_seconds=time.time(),
            camera_name="unitree_go2_camera",
        )
