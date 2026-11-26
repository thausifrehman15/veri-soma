"""ArUco marker detection, pose estimation, and navigation for Unitree Go2."""

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import cv2
from cv2 import aruco

try:
    from .interfaces import CameraFrame
except ImportError:
    from interfaces import CameraFrame


class MarkerType(Enum):
    PICKUP = "pickup"
    DROPOFF = "dropoff"
    HOME = "home"
    WAYPOINT = "waypoint"


@dataclass
class ArUcoMarker:
    """ArUco marker definition with position and metadata."""
    id: int
    marker_type: MarkerType
    position: np.ndarray  # [x, y, z] in world frame
    size: float = 0.15  # marker size in meters
    orientation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))  # roll, pitch, yaw
    name: str = ""
    description: str = ""
    
    def __post_init__(self):
        if not self.name:
            self.name = f"{self.marker_type.value}_{self.id}"


@dataclass
class DetectedMarker:
    """Detected marker with pose estimation."""
    id: int
    corners: np.ndarray  # 4x2 pixel coordinates
    rvec: np.ndarray  # rotation vector
    tvec: np.ndarray  # translation vector
    position_world: np.ndarray  # [x, y, z] in world frame
    orientation_world: np.ndarray  # roll, pitch, yaw
    confidence: float = 1.0
    timestamp: float = 0.0


class ArUcoDetector:
    """ArUco marker detector using OpenCV."""
    
    def __init__(self, dictionary_id: int = aruco.DICT_6X6_250, marker_size: float = 0.06):
        self.dictionary = aruco.getPredefinedDictionary(dictionary_id)
        self.parameters = aruco.DetectorParameters()
        self.detector = aruco.ArucoDetector(self.dictionary, self.parameters)
        self.marker_size = float(marker_size)
        
        # Default 640x480 camera calibration (auto-scaled to actual frame resolution in detect())
        self.camera_matrix = np.array([
            [640.0, 0.0, 320.0],
            [0.0, 640.0, 240.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float32)

    def _camera_matrix_for_image(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if w == 640 and h == 480:
            return self.camera_matrix
        f = float(w) * 0.65  # ~75-85 deg HFOV approximation for Go2 1280x720 front camera
        return np.array([
            [f, 0.0, w * 0.5],
            [0.0, f, h * 0.5],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        
    def detect(self, image: np.ndarray) -> List[DetectedMarker]:
        """Detect ArUco markers in image."""
        corners, ids, rejected = self.detector.detectMarkers(image)
        cam_mtx = self._camera_matrix_for_image(image)
        half = self.marker_size * 0.5
        obj_pts = np.array([
            [-half,  half, 0.0],
            [ half,  half, 0.0],
            [ half, -half, 0.0],
            [-half, -half, 0.0],
        ], dtype=np.float32)
        
        detected = []
        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                img_pts = corners[i][0].astype(np.float32)
                if hasattr(aruco, "estimatePoseSingleMarkers"):
                    rvec, tvec, _ = aruco.estimatePoseSingleMarkers(
                        corners[i], self.marker_size, cam_mtx, self.dist_coeffs
                    )
                    rvec_1 = rvec[0]
                    tvec_1 = tvec[0]
                else:
                    ok, rvec_s, tvec_s = cv2.solvePnP(
                        obj_pts, img_pts, cam_mtx, self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE
                    )
                    if not ok:
                        continue
                    rvec_1 = rvec_s.reshape((1, 3))
                    tvec_1 = tvec_s.reshape((1, 3))
                
                detected.append(DetectedMarker(
                    id=int(marker_id),
                    corners=corners[i][0],
                    rvec=rvec_1,
                    tvec=tvec_1,
                    position_world=tvec_1.flatten(),
                    orientation_world=self._rvec_to_euler(rvec_1),
                    timestamp=0.0  # Will be set by caller
                ))
        
        return detected

    def detect_from_camera_frame(self, camera_frame: CameraFrame) -> List[DetectedMarker]:
        """Detect markers from a robot-independent camera frame."""
        detections = self.detect(camera_frame.pixels)
        for detection in detections:
            detection.timestamp = camera_frame.timestamp_seconds
        return detections
    
    def _rvec_to_euler(self, rvec: np.ndarray) -> np.ndarray:
        """Convert rotation vector to Euler angles (roll, pitch, yaw)."""
        R, _ = cv2.Rodrigues(rvec)
        sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
        
        if sy > 1e-6:
            roll = math.atan2(R[2,1], R[2,2])
            pitch = math.atan2(-R[2,0], sy)
            yaw = math.atan2(R[1,0], R[0,0])
        else:
            roll = math.atan2(-R[1,2], R[1,1])
            pitch = math.atan2(-R[2,0], sy)
            yaw = 0.0
            
        return np.array([roll, pitch, yaw])


class ArUcoNavigator:
    """Navigation system using ArUco markers for localization and path planning."""
    
    def __init__(self, markers: Dict[int, ArUcoMarker]):
        self.markers = markers
        self.detected_markers: Dict[int, DetectedMarker] = {}
        self.robot_position = np.array([0.0, 0.0, 0.0])
        self.robot_orientation = np.array([0.0, 0.0, 0.0])  # roll, pitch, yaw
        self.current_target: Optional[ArUcoMarker] = None
        self.path: List[np.ndarray] = []
        self.path_index = 0
        
    def update_detections(self, detections: List[DetectedMarker]) -> None:
        """Update detected markers and estimate robot pose."""
        self.detected_markers = {d.id: d for d in detections}
        
        # Estimate robot pose from detected markers (simple averaging for now)
        if detections:
            positions = []
            for det in detections:
                if det.id in self.markers:
                    marker = self.markers[det.id]
                    # Transform marker position to robot frame
                    robot_pos = marker.position - det.position_world
                    positions.append(robot_pos)
            
            if positions:
                self.robot_position = np.mean(positions, axis=0)
    
    def set_target(self, marker_id: int) -> bool:
        """Set navigation target to a specific marker."""
        if marker_id in self.markers:
            self.current_target = self.markers[marker_id]
            self._plan_path()
            return True
        return False
    
    def _plan_path(self) -> None:
        """Plan path to current target using straight line / waypoint navigation."""
        if not self.current_target:
            return

        goal = self._ground_position(self.current_target.position)
        # Goal is the navigation destination
        self.path = [goal]
        self.path_index = 0

    @staticmethod
    def _ground_position(position: np.ndarray) -> np.ndarray:
        """Return the x/z ground plane coordinates from a 3D position (X forward, Z lateral)."""
        return np.array([position[0], position[2]], dtype=np.float32)
    
    def get_next_waypoint(self) -> Optional[np.ndarray]:
        """Get next waypoint in path."""
        if self.path_index < len(self.path):
            return self.path[self.path_index]
        return None
    
    def advance_path(self) -> bool:
        """Advance to next waypoint if close enough."""
        if self.path_index >= len(self.path):
            return False

        waypoint = self.path[self.path_index]
        ground_position = self._ground_position(self.robot_position)
        dist = np.linalg.norm(ground_position - waypoint)

        if dist < 0.25:
            self.path_index += 1
            return True
        return False
    
    def get_navigation_command(self) -> Tuple[float, float]:
        """Get velocity command for navigation (vx, vyaw).
        
        Uses unicycle kinematic steering matching the engine's coordinate frame:
        +X is Forward, +Y is Up, +Z is Right, and positive Yaw (rot.y) turns left toward -Z.
        """
        if not self.current_target or self.path_index >= len(self.path):
            return (0.0, 0.0)

        # Advance waypoint if already close
        self.advance_path()
        if self.path_index >= len(self.path):
            return (0.0, 0.0)

        waypoint = self.path[self.path_index]
        dx = float(waypoint[0] - self.robot_position[0])
        dz = float(waypoint[1] - self.robot_position[2])
        dist = math.sqrt(dx * dx + dz * dz)
        
        if dist < 0.10:
            return (0.0, 0.0)

        # In +X forward coordinate system, turning left (+yaw) rotates toward -Z
        target_yaw = math.atan2(-dz, dx)
        
        # robot_orientation is [roll (rot.x), yaw (rot.y), pitch (rot.z)]
        if hasattr(self.robot_orientation, "__len__") and len(self.robot_orientation) >= 2:
            current_yaw = float(self.robot_orientation[1])
        else:
            current_yaw = float(self.robot_orientation)
            
        yaw_error = target_yaw - current_yaw
        # Normalize yaw error to [-pi, pi]
        yaw_error = math.atan2(math.sin(yaw_error), math.cos(yaw_error))
        
        # If heading angle error is large (> 45 deg), pivot first to align
        if abs(yaw_error) > 0.75:
            vx = 0.0
            vyaw = float(np.clip(1.5 * yaw_error, -1.2, 1.2))
        else:
            vx = float(np.clip(0.6 * math.cos(yaw_error), 0.1, 0.6))
            vyaw = float(np.clip(1.2 * yaw_error, -1.0, 1.0))
        
        return (vx, vyaw)
    
    def is_at_target(self, threshold: float = 0.2) -> bool:
        """Check if robot is at target marker."""
        if not self.current_target:
            return False

        ground_position = self._ground_position(self.robot_position)
        target_position = self._ground_position(self.current_target.position)
        dist = np.linalg.norm(
            ground_position - target_position
        )
        return dist < threshold


def load_markers_from_config(config_path: str) -> Dict[int, ArUcoMarker]:
    """Load marker definitions from YAML config file."""
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    markers = {}
    for name, data in config.get('markers', {}).items():
        marker_type = MarkerType(data.get('type', 'waypoint'))
        markers[data['id']] = ArUcoMarker(
            id=data['id'],
            marker_type=marker_type,
            position=np.array(data['position'], dtype=np.float32),
            size=data.get('size', 0.15),
            orientation=np.array(data.get('orientation', [0, 0, 0]), dtype=np.float32),
            name=name,
            description=data.get('description', '')
        )
    
    return markers


# Default marker configuration for Unitree Go2 stations
DEFAULT_MARKERS = {
    10: ArUcoMarker(
        id=10,
        marker_type=MarkerType.PICKUP,
        position=np.array([2.0, 0.0, 0.0]),
        size=0.15,
        name="pickup_zone_1",
        description="Primary pickup location"
    ),
    20: ArUcoMarker(
        id=20,
        marker_type=MarkerType.DROPOFF,
        position=np.array([-2.0, 0.0, 3.0]),
        size=0.15,
        name="dropoff_zone_1",
        description="First dropoff location"
    ),
    21: ArUcoMarker(
        id=21,
        marker_type=MarkerType.DROPOFF,
        position=np.array([3.0, 0.0, -2.0]),
        size=0.15,
        name="dropoff_zone_2",
        description="Second dropoff location"
    ),
    0: ArUcoMarker(
        id=0,
        marker_type=MarkerType.HOME,
        position=np.array([0.0, 0.0, 0.0]),
        size=0.2,
        name="home_base",
        description="Home/charging station"
    )
}