"""SDK2 DDS adapter for Unitree Go2 base locomotion."""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

try:
    from .interfaces import MobileRobotAdapter, RobotMotionCommand, RobotPose
except ImportError:
    from interfaces import MobileRobotAdapter, RobotMotionCommand, RobotPose

logger = logging.getLogger(__name__)

_dds_initialized = False
_dds_lock = threading.Lock()


def init_sdk2_channel(network_interface: str = "", domain_id: int = 0) -> bool:
    """Initialize Unitree SDK2 CycloneDDS channel factory once per process."""
    global _dds_initialized
    with _dds_lock:
        if _dds_initialized:
            return True
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        except ImportError:
            logger.warning("unitree_sdk2py is not installed; SDK2 channel disabled.")
            return False

        if network_interface:
            ChannelFactoryInitialize(domain_id, network_interface)
        else:
            ChannelFactoryInitialize(domain_id)
        _dds_initialized = True
        logger.info("Initialized Unitree SDK2 DDS channel (domain=%d, iface=%r).", domain_id, network_interface or "default")
        return True


def go2_sport_state_to_nav_pose(msg) -> RobotPose:
    """Convert Unitree Go2 SportModeState_ (Z-up: +X fwd, +Y left, +Z up)
    into the planner/navigator Y-up frame (+X fwd, +Y up, +Z right, rot[1]=yaw).
    """
    pos_raw = msg.position
    x_nav = float(pos_raw[0])
    y_nav = float(pos_raw[2])
    z_nav = -float(pos_raw[1])

    rpy = msg.imu_state.rpy
    roll = float(rpy[0])
    pitch = float(rpy[1])
    yaw = float(rpy[2])

    return RobotPose(
        position=np.array([x_nav, y_nav, z_nav], dtype=np.float32),
        orientation=np.array([roll, yaw, pitch], dtype=np.float32),
    )


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians into [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class HeadingHoldController:
    """Closed-loop IMU heading hold + optional speed-scaled trim for straight walking.

    When commanded straight (|vx| or |vy| active and |vyaw| below turn_deadband),
    locks onto the starting IMU yaw and applies proportional yaw feedback so slight
    leg-zero or surface asymmetries do not cause the Go2 to curve right/left.
    """

    def __init__(
        self,
        kp_yaw: float = 1.2,
        max_correction: float = 0.28,
        yaw_trim_per_vx: float = 0.0,
        vy_trim_per_vx: float = 0.0,
        turn_deadband: float = 0.03,
        move_threshold: float = 0.02,
    ):
        self.kp_yaw = float(kp_yaw)
        self.max_correction = abs(float(max_correction))
        self.yaw_trim_per_vx = float(yaw_trim_per_vx)
        self.vy_trim_per_vx = float(vy_trim_per_vx)
        self.turn_deadband = abs(float(turn_deadband))
        self.move_threshold = abs(float(move_threshold))
        self._target_yaw: Optional[float] = None

    def reset(self) -> None:
        self._target_yaw = None

    def apply(
        self,
        vx: float,
        vy: float,
        vyaw: float,
        current_yaw: float,
    ) -> tuple[float, float, float]:
        if abs(vx) < self.move_threshold and abs(vy) < self.move_threshold:
            self._target_yaw = None
            return vx, vy, vyaw

        if abs(vyaw) >= self.turn_deadband:
            self._target_yaw = None
            return vx, vy, vyaw

        if self._target_yaw is None:
            self._target_yaw = float(current_yaw)

        err = wrap_angle_rad(self._target_yaw - float(current_yaw))
        corr = self.kp_yaw * err + self.yaw_trim_per_vx * vx
        corr = max(-self.max_correction, min(self.max_correction, corr))
        vy_out = vy + self.vy_trim_per_vx * vx
        return vx, vy_out, corr


@dataclass
class Go2BaseConfig:
    """Configuration for the Go2 base SDK2 DDS connection."""
    state_topic: str = "rt/sportmodestate"
    cmd_vel_topic: str = "/rt/roboticdog/cmd_vel"
    odometry_frame: str = "world"
    network_interface: str = ""
    max_vx: float = 0.5
    max_vy: float = 0.3
    max_vyaw: float = 0.8
    enable_heading_hold: bool = True
    heading_hold_kp: float = 1.2
    heading_hold_max_vyaw: float = 0.28
    yaw_trim_per_vx: float = 0.0
    vy_trim_per_vx: float = 0.0


class UnitreeGo2BaseAdapter(MobileRobotAdapter):
    """Adapter that reads Go2 base pose via SDK2 DDS and sends SportClient velocity commands."""

    def __init__(
        self,
        config: Optional[Go2BaseConfig] = None,
        *,
        state_reader: Optional[Callable[[], RobotPose]] = None,
        cmd_vel_writer: Optional[Callable[[RobotMotionCommand], None]] = None,
    ):
        self.config = config or Go2BaseConfig()
        self._state_reader: Callable[[], RobotPose] = state_reader or self._default_state_read
        self._cmd_vel_writer: Callable[[RobotMotionCommand], None] = cmd_vel_writer or self._default_cmd_vel_write
        self._pose: RobotPose = RobotPose(
            position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            orientation=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        self._pose_lock = threading.Lock()
        self._sport_client = None
        self._state_subscriber = None
        self.sdk2_connected: bool = False
        self._heading_hold = HeadingHoldController(
            kp_yaw=self.config.heading_hold_kp,
            max_correction=self.config.heading_hold_max_vyaw,
            yaw_trim_per_vx=self.config.yaw_trim_per_vx,
            vy_trim_per_vx=self.config.vy_trim_per_vx,
        )

    def connect_sdk2(self, network_interface: Optional[str] = None) -> bool:
        """Connect to the physical Unitree Go2 via unitree_sdk2py SportClient + rt/sportmodestate."""
        iface = self.config.network_interface if network_interface is None else network_interface
        if not init_sdk2_channel(iface):
            return False

        try:
            from unitree_sdk2py.core.channel import ChannelSubscriber
            from unitree_sdk2py.go2.sport.sport_client import SportClient
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        except ImportError as exc:
            logger.warning("Failed to import Unitree Go2 SDK2 sport modules: %s", exc)
            return False

        def _on_sport_state(msg) -> None:
            try:
                pose = go2_sport_state_to_nav_pose(msg)
                with self._pose_lock:
                    self._pose = pose
            except Exception as exc:
                logger.debug("Error parsing SportModeState_: %s", exc)

        self._state_subscriber = ChannelSubscriber(self.config.state_topic, SportModeState_)
        self._state_subscriber.Init(_on_sport_state, 10)

        client = SportClient()
        client.SetTimeout(5.0)
        client.Init()
        self._sport_client = client

        self._state_reader = self._sdk2_state_read
        self._cmd_vel_writer = self._sdk2_cmd_vel_write
        self.sdk2_connected = True
        logger.info("Connected UnitreeGo2BaseAdapter to SDK2 (topic=%s).", self.config.state_topic)
        return True

    def _sdk2_state_read(self) -> RobotPose:
        with self._pose_lock:
            return self._pose

    def _sdk2_cmd_vel_write(self, command: RobotMotionCommand) -> None:
        if self._sport_client is None:
            return
        vx = float(command.forward_meters_per_second)
        vy = float(command.lateral_meters_per_second)
        vyaw = float(command.yaw_radians_per_second)
        if self.config.enable_heading_hold and self.config.heading_hold_kp > 0.0:
            with self._pose_lock:
                current_yaw = float(self._pose.orientation[1])
            vx, vy, vyaw = self._heading_hold.apply(vx, vy, vyaw, current_yaw)
        vx = float(np.clip(vx, -self.config.max_vx, self.config.max_vx))
        vy = float(np.clip(vy, -self.config.max_vy, self.config.max_vy))
        vyaw = float(np.clip(vyaw, -self.config.max_vyaw, self.config.max_vyaw))
        if abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(vyaw) < 1e-3:
            self._heading_hold.reset()
            self._sport_client.StopMove()
        else:
            self._sport_client.Move(vx, vy, vyaw)

    def _default_state_read(self) -> RobotPose:
        return self._pose

    def _default_cmd_vel_write(self, command: RobotMotionCommand) -> None:
        vx = command.forward_meters_per_second
        vy = command.lateral_meters_per_second
        vyaw = command.yaw_radians_per_second
        print(
            f"[UnitreeGo2BaseAdapter] cmd_vel -> linear_x={vx:.3f} m/s, "
            f"linear_y={vy:.3f} m/s, angular_z={vyaw:.3f} rad/s"
        )

    def read_robot_pose(self) -> RobotPose:
        self._pose = self._state_reader()
        return self._pose

    def send_motion_command(self, command: RobotMotionCommand) -> None:
        self._cmd_vel_writer(command)

    def stop_robot(self) -> None:
        self._heading_hold.reset()
        if self._sport_client is not None:
            self._sport_client.StopMove()
        else:
            self.send_motion_command(RobotMotionCommand(0.0, 0.0, 0.0))

    @staticmethod
    def from_odometry_message(msg) -> "UnitreeGo2BaseAdapter":
        pos = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], dtype=np.float32)
        q = msg.pose.orientation
        sin_cy = 2.0 * (q.w * q.z + q.x * q.y)
        cos_cy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = float(np.arctan2(sin_cy, cos_cy))
        orientation = np.array([0.0, 0.0, yaw], dtype=np.float32)
        pose = RobotPose(position=pos, orientation=orientation)
        return UnitreeGo2BaseAdapter._from_pose(pose)

    @staticmethod
    def _from_pose(pose: RobotPose) -> "UnitreeGo2BaseAdapter":
        adapter = UnitreeGo2BaseAdapter()
        adapter._pose = pose
        return adapter
