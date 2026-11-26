"""Unit tests for the standalone Unitree Go2 SLAM, Nav2, Self-Localization & ArUco Docking stack."""

from __future__ import annotations

import json
import math
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class Go2SlamNavTests(unittest.TestCase):
    def test_go2_urdf_has_12_leg_joints_and_sensor_frames(self):
        urdf_path = REPO_ROOT / "ros2_rviz" / "go2_robot.urdf"
        root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
        self.assertEqual(root.attrib.get("name"), "unitree_go2")
        links = {el.attrib["name"] for el in root.findall("link")}
        joints = {el.attrib["name"] for el in root.findall("joint")}
        self.assertTrue({"base_link", "utlidar_lidar", "front_camera"}.issubset(links))
        for leg in ("FR", "FL", "RR", "RL"):
            for part in ("hip", "thigh", "calf"):
                self.assertIn(f"{leg}_{part}_joint", joints)

    def test_nav2_params_and_bt_xml_valid(self):
        nav2_yaml = REPO_ROOT / "ros2_rviz" / "nav2_go2_params.yaml"
        cfg = yaml.safe_load(nav2_yaml.read_text(encoding="utf-8"))
        bt_xml_path = Path(cfg["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"])
        self.assertEqual(bt_xml_path, REPO_ROOT / "ros2_rviz" / "go2_nav_bt.xml")
        self.assertTrue(bt_xml_path.exists())
        ET.fromstring(bt_xml_path.read_text(encoding="utf-8"))

        self.assertEqual(cfg["controller_server"]["ros__parameters"]["odom_topic"], "/go2/odom")
        self.assertEqual(cfg["velocity_smoother"]["ros__parameters"]["odom_topic"], "/go2/odom")
        self.assertTrue(cfg["local_costmap"]["local_costmap"]["ros__parameters"]["obstacle_layer"]["scan"]["inf_is_valid"])
        self.assertTrue(cfg["global_costmap"]["global_costmap"]["ros__parameters"]["obstacle_layer"]["scan"]["inf_is_valid"])
        self.assertLessEqual(cfg["global_costmap"]["global_costmap"]["ros__parameters"]["obstacle_layer"]["scan"]["obstacle_max_range"], 3.0)

    def test_foxglove_layout_valid(self):
        layout_path = REPO_ROOT / "ros2_rviz" / "go2_foxglove_layout.json"
        layout = json.loads(layout_path.read_text(encoding="utf-8"))
        self.assertIn("3D!go2_slam", layout["configById"])
        self.assertIn("Image!go2_aruco_cam", layout["configById"])
        self.assertEqual(layout["configById"]["3D!go2_slam"]["followTf"], "map")

    def test_aruco_detector_6x6_250_60mm(self):
        from backend.aruco_navigation import ArUcoDetector

        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        canvas = np.full((720, 1280, 3), 255, dtype=np.uint8)
        for mid, x0 in ((0, 260), (1, 780)):
            marker_img = cv2.aruco.generateImageMarker(dictionary, mid, 160)
            canvas[280:440, x0 : x0 + 160] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

        detector = ArUcoDetector(dictionary_id=cv2.aruco.DICT_6X6_250, marker_size=0.06)
        dets = detector.detect(canvas)
        self.assertEqual({d.id for d in dets}, {0, 1})

    def test_aruco_3axis_holonomic_docking_and_deadbands(self):
        from ros2_rviz.aruco_docking import ArUcoCenteringController, compute_marker_lateral_offset

        lat_left = compute_marker_lateral_offset(0.0, np.hypot(0.35, 0.85) - 0.30, np.arctan2(0.85, 0.35), np.pi / 2)
        self.assertAlmostEqual(lat_left, -0.35, places=3)
        lat_right = compute_marker_lateral_offset(0.0, np.hypot(0.40, 0.85) - 0.30, np.arctan2(0.85, -0.40), np.pi / 2)
        self.assertAlmostEqual(lat_right, 0.40, places=3)

        dock = ArUcoCenteringController(target_id=2, center_tol=0.07, lateral_tol_m=0.10, lock_frames_required=4)
        # Pure in-place yaw breaks Go2 deadband (|vyaw| >= 0.45)
        c_yaw = dock.step({"id": 2, "cx_norm": 0.62, "tz": 0.54, "lateral_m": -0.05}, front_obstacle_m=2.0, now=1.0)
        self.assertEqual(c_yaw.status, "CENTERING")
        self.assertLessEqual(c_yaw.vyaw, -0.45)
        # Pure in-place strafe breaks Go2 deadband (|vy| >= 0.22)
        c_lat = dock.step({"id": 2, "cx_norm": 0.50, "tz": 0.85, "lateral_m": -0.15}, front_obstacle_m=2.0, now=1.1, right_obstacle_m=1.5)
        self.assertLessEqual(c_lat.vy, -0.22)
        # Side obstacle blocks strafe safely
        c_blk = dock.step({"id": 2, "cx_norm": 0.50, "tz": 0.85, "lateral_m": -0.15}, front_obstacle_m=2.0, now=1.2, right_obstacle_m=0.25)
        self.assertEqual(c_blk.vy, 0.0)
        # Lock after 4 centered frames
        dock.reset()
        for k in range(4):
            ck = dock.step({"id": 2, "cx_norm": 0.51, "tz": 0.80, "lateral_m": 0.02}, front_obstacle_m=1.2, now=10.0 + k * 0.1)
        self.assertEqual(ck.status, "LOCKED")
        self.assertEqual((ck.vx, ck.vy, ck.vyaw), (0.0, 0.0, 0.0))

    def test_bridge_filters_heading_hold_and_global_localizer(self):
        from backend.unitree_base import HeadingHoldController
        from ros2_rviz.global_localizer import OccupancyGridGlobalLocalizer, should_relocalize_from_aruco_drift

        try:
            from ros2_rviz.go2_rviz_bridge import extract_wall_points_odom, filter_robot_self_points
        except ImportError:
            self.skipTest("ROS 2 Humble Python environment not sourced")

        # Zero-padded (0,0,0) removal + robot_z-relative wall extraction under vertical odom drift
        cloud = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.5, -0.62],  # floor when robot_z = -0.35
                [2.0, 0.5, -0.05],  # wall 0.30 m above robot_z = -0.35
                [2.0, 0.5, 1.50],   # ceiling
            ],
            dtype=np.float32,
        )
        walls = extract_wall_points_odom(cloud, robot_z=-0.35)
        self.assertEqual(walls.shape[0], 1)
        self.assertAlmostEqual(float(walls[0, 2]), -0.05, places=4)

        pts_self = np.array([[0.20, 0.12, -0.25], [1.20, 0.00, 0.10]], dtype=np.float32)
        self.assertEqual(filter_robot_self_points(pts_self).shape[0], 1)

        hh = HeadingHoldController(kp_yaw=1.5, max_correction=0.25)
        hh.apply(0.3, 0.0, 0.0, current_yaw=0.0)
        _, _, vyaw_corr = hh.apply(0.3, 0.0, 0.0, current_yaw=-0.05)
        self.assertAlmostEqual(vyaw_corr, 0.075, places=4)

        # Synthetic 180-deg symmetric square must reject ambiguity
        sym = np.full((120, 120), 254, dtype=np.uint8)
        sym[10, 10:110] = 0
        sym[109, 10:110] = 0
        sym[10:110, 10] = 0
        sym[10:110, 109] = 0
        sym_loc = OccupancyGridGlobalLocalizer(sym, resolution=0.05, origin_xy=(-3.0, -3.0))
        sy, sx = np.where(sym <= 50)
        s_pts = np.column_stack((
            sym_loc.origin_x + (sx + 0.5) * 0.05,
            sym_loc.origin_y + ((sym_loc.height - 1 - sy) + 0.5) * 0.05,
        )).astype(np.float32)
        self.assertFalse(sym_loc.localize_scan(s_pts).is_confident)

        self.assertFalse(should_relocalize_from_aruco_drift((1.0, 2.0, 0.5), (1.10, 2.08, 0.55)))
        self.assertTrue(should_relocalize_from_aruco_drift((1.0, 2.0, 0.5), (1.55, 2.0, 0.5)))

    def test_resolve_safe_station_goal_nudges_clear_of_wall(self):
        import tempfile
        from scripts.go2_goto_marker import resolve_safe_station_goal

        # Synthetic 100x100 grid (5 m x 5 m @ 0.05 m/pix) with an east wall at x = 2.0 m (col 40)
        grid = np.full((100, 100), 254, dtype=np.uint8)
        grid[:, 40:] = 0
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pgm = tmp_dir / "test_map.pgm"
            yml = tmp_dir / "test_map.yaml"
            cv2.imwrite(str(pgm), grid)
            yml.write_text(
                yaml.safe_dump({
                    "image": "test_map.pgm",
                    "resolution": 0.05,
                    "origin": [0.0, 0.0, 0.0],
                    "negate": 0,
                    "occupied_thresh": 0.65,
                    "free_thresh": 0.25,
                }),
                encoding="utf-8",
            )
            # Goal placed only 0.15 m west of the wall facing east (yaw=0) -> nudged west to >= 0.38 m clearance
            sx, sy, syaw, cl = resolve_safe_station_goal(1.85, 2.50, 0.0, yml)
            self.assertLess(sx, 1.85)
            self.assertAlmostEqual(sy, 2.50, places=3)
            self.assertAlmostEqual(syaw, 0.0, places=4)
            self.assertGreaterEqual(cl, 0.38)

    def test_telemetry_logger_motion_gate_and_lidar_summary(self):
        from scripts.go2_telemetry_logger import MotionGate, summarize_laserscan

        gate = MotionGate(min_dist_m=0.02, min_yaw_rad=0.03, min_linear_speed=0.03, min_angular_speed=0.05)
        # Stationary initial frame -> suppressed
        emit0, _ = gate.check((1.0, 2.0, 0.0), (0.0, 0.0, 0.0))
        self.assertFalse(emit0)
        # Still stationary -> suppressed
        emit1, _ = gate.check((1.005, 2.0, 0.005), (0.0, 0.0, 0.0))
        self.assertFalse(emit1)
        # Moved 5 cm -> emitted
        emit2, delta2 = gate.check((1.05, 2.0, 0.0), (0.0, 0.0, 0.0))
        self.assertTrue(emit2)
        self.assertAlmostEqual(delta2["delta_dist_m"], 0.05, places=3)
        # Rotated 0.10 rad in place -> emitted
        emit3, delta3 = gate.check((1.05, 2.0, 0.10), (0.0, 0.0, 0.0))
        self.assertTrue(emit3)
        self.assertAlmostEqual(delta3["delta_yaw_rad"], 0.10, places=3)
        # Stationary with always=True -> emitted
        emit4, _ = gate.check((1.05, 2.0, 0.10), (0.0, 0.0, 0.0), always=True)
        self.assertTrue(emit4)

        # 360-bin LaserScan from -pi to +pi (bin 180 = 0 deg front, bin 270 = +90 deg left, bin 90 = -90 deg right)
        ranges = [float("inf")] * 360
        ranges[180] = 1.25
        ranges[270] = 0.80
        ranges[90] = 2.10
        summary = summarize_laserscan(ranges, -math.pi, 2.0 * math.pi / 360.0, 0.25, 12.0)
        self.assertEqual(summary["num_valid"], 3)
        self.assertAlmostEqual(summary["min_range_m"], 0.80, places=3)
        self.assertAlmostEqual(summary["sectors_m"]["front"], 1.25, places=3)
        self.assertAlmostEqual(summary["sectors_m"]["left"], 0.80, places=3)
        self.assertAlmostEqual(summary["sectors_m"]["right"], 2.10, places=3)
        self.assertIsNone(summary["sectors_m"]["rear"])
        # Verify strict JSON serialization (no NaN/Infinity literals)
        encoded = json.dumps(summary, allow_nan=False)
        self.assertIn("1.25", encoded)


if __name__ == "__main__":
    unittest.main()
