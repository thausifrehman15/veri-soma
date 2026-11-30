#!/usr/bin/env python3
"""Navigate Unitree Go2 autonomously via Nav2 to captured ArUco stations with 3-axis docking.

Uses the saved map & ArUco station coordinates produced by Stage 1 SLAM
(`scripts/launch_go2_slam_mapping.sh` -> `maps/stations.yaml`) while Stage 2 Nav2
(`scripts/launch_go2_nav.sh`) is running.

Examples:
  # List captured ArUco stations
  python3 scripts/go2_goto_marker.py --list

  # Navigate autonomously to ArUco station ID 2
  python3 scripts/go2_goto_marker.py --station 2

  # Visit multiple stations in sequence
  python3 scripts/go2_goto_marker.py --route 0 1 2 3 0

  # Interactive station dispatcher (type station IDs live)
  python3 scripts/go2_goto_marker.py --interactive

  # Set AMCL initial pose at Station ID 0
  python3 scripts/go2_goto_marker.py --set-initial-station 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
import yaml
from builtin_interfaces.msg import Time as BuiltinTime
from geometry_msgs.msg import PoseStamped, Twist
try:
    from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
except ImportError:
    BasicNavigator = None  # type: ignore[assignment]
    TaskResult = None  # type: ignore[assignment]
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ros2_rviz.aruco_docking import ArUcoCenteringController
from ros2_rviz.go2_rviz_bridge import rpy_to_quaternion


def _ts_prefix(t0: Optional[float] = None) -> str:
    clock = time.strftime("%H:%M:%S")
    if t0 is None:
        return f"[{clock}]"
    return f"[{clock} | +{time.monotonic() - t0:.1f}s]"


def load_stations(path: Path) -> dict[int, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Stations file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {int(k): v for k, v in (data.get("stations") or {}).items()}


def resolve_safe_station_goal(
    gx: float,
    gy: float,
    gyaw: float,
    map_yaml_path: Optional[Path],
    min_clearance_m: float = 0.38,
    max_backoff_m: float = 0.70,
) -> tuple[float, float, float, float]:
    """Ensure a station goal pose stands in collision-free space (>= min_clearance_m from occupied walls).

    If the saved goal sits too close to a wall/marker surface (inside footprint/inflation),
    steps cleanly backward along the approach vector ``(-cos(yaw), -sin(yaw))`` while keeping the
    exact marker-facing ``gyaw``. Returns ``(safe_x, safe_y, gyaw, clearance_m)``.
    """
    if map_yaml_path is None or not map_yaml_path.exists():
        return float(gx), float(gy), float(gyaw), float("inf")

    meta = yaml.safe_load(map_yaml_path.read_text(encoding="utf-8")) or {}
    img_rel = Path(meta.get("image", ""))
    img_path = img_rel if img_rel.is_absolute() else (map_yaml_path.parent / img_rel)
    grid = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if grid is None:
        return float(gx), float(gy), float(gyaw), float("inf")

    h, w = grid.shape
    res = float(meta.get("resolution", 0.05))
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    ox, oy = float(origin[0]), float(origin[1])
    negate = int(meta.get("negate", 0))
    occ_thresh = float(meta.get("occupied_thresh", 0.65))
    if negate == 0:
        occ_mask = grid <= int(round((1.0 - occ_thresh) * 255.0))
        free_mask = grid >= 245
    else:
        occ_mask = grid >= int(round(occ_thresh * 255.0))
        free_mask = grid <= 10

    wall_bin = np.where(occ_mask, 0, 255).astype(np.uint8)
    dist_m = cv2.distanceTransform(wall_bin, cv2.DIST_L2, 3) * res

    def _query(x: float, y: float) -> tuple[bool, float]:
        c = int(round((x - ox) / res - 0.5))
        r = int(round((h - 1.0) - ((y - oy) / res - 0.5)))
        if not (0 <= r < h and 0 <= c < w):
            return False, 0.0
        return bool(free_mask[r, c]), float(dist_m[r, c])

    ok0, cl0 = _query(gx, gy)
    if ok0 and cl0 >= min_clearance_m:
        return float(gx), float(gy), float(gyaw), cl0

    # 1. Step back along the approach vector (facing stays pointed straight at the marker)
    ux, uy = -math.cos(gyaw), -math.sin(gyaw)
    best = (float(gx), float(gy), cl0)
    for step in range(1, int(round(max_backoff_m / 0.05)) + 1):
        d = step * 0.05
        cx, cy = gx + ux * d, gy + uy * d
        ok, cl = _query(cx, cy)
        if ok and cl >= min_clearance_m:
            return cx, cy, float(gyaw), cl
        if ok and cl > best[2]:
            best = (cx, cy, cl)

    # 2. Fallback: nearest free cell within 0.85 m radius that satisfies min_clearance_m
    c0 = int(round((gx - ox) / res - 0.5))
    r0 = int(round((h - 1.0) - ((gy - oy) / res - 0.5)))
    rad = int(round(0.85 / res))
    r_lo, r_hi = max(0, r0 - rad), min(h, r0 + rad + 1)
    c_lo, c_hi = max(0, c0 - rad), min(w, c0 + rad + 1)
    sub_ok = free_mask[r_lo:r_hi, c_lo:c_hi] & (dist_m[r_lo:r_hi, c_lo:c_hi] >= min_clearance_m)
    if np.any(sub_ok):
        rr, cc = np.where(sub_ok)
        rr += r_lo
        cc += c_lo
        d2 = (rr - r0) ** 2 + (cc - c0) ** 2
        idx = int(np.argmin(d2))
        sx = ox + (float(cc[idx]) + 0.5) * res
        sy = oy + ((h - 1.0 - float(rr[idx])) + 0.5) * res
        return sx, sy, float(gyaw), float(dist_m[rr[idx], cc[idx]])

    return best[0], best[1], float(gyaw), best[2]


def make_pose_stamped(navigator: BasicNavigator, x: float, y: float, yaw: float, frame_id: str = "map") -> PoseStamped:
    del navigator
    pose = PoseStamped()
    pose.header.frame_id = frame_id
    pose.header.stamp = BuiltinTime(sec=0, nanosec=0)
    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)
    pose.pose.position.z = 0.0
    qx, qy, qz, qw = rpy_to_quaternion(0.0, 0.0, float(yaw))
    pose.pose.orientation.x = qx
    pose.pose.orientation.y = qy
    pose.pose.orientation.z = qz
    pose.pose.orientation.w = qw
    return pose


def center_aruco_marker(
    station_id: int,
    t0: float,
    timeout_sec: float = 9.0,
) -> bool:
    """Visually servo Go2 (vx, vy strafe, vyaw) until it stands squarely in front of station_id with marker centered."""
    ctrl = ArUcoCenteringController(target_id=station_id, timeout_sec=timeout_sec)
    dock_node = Node(f"go2_aruco_docker_{int(time.time() * 1000) % 100000}")
    pub_cmd = dock_node.create_publisher(Twist, "/cmd_vel", 10)

    state = {
        "det": None,
        "det_mono": 0.0,
        "front_m": 9.9,
        "left_m": 9.9,
        "right_m": 9.9,
    }

    def _on_dets(msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            found = None
            for d in payload.get("detections") or []:
                if int(d.get("id", -1)) == int(station_id):
                    found = d
                    break
            state["det"] = found
            state["det_mono"] = time.monotonic()
        except Exception:
            pass

    def _on_scan(msg: LaserScan) -> None:
        if not msg.ranges:
            return
        n = len(msg.ranges)
        ang = msg.angle_min + np.arange(n, dtype=np.float32) * msg.angle_increment
        rng = np.asarray(msg.ranges, dtype=np.float32)
        ok = np.isfinite(rng) & (rng >= msg.range_min) & (rng <= msg.range_max)

        def _min_sector(lo_deg: float, hi_deg: float) -> float:
            m = ok & (ang >= math.radians(lo_deg)) & (ang <= math.radians(hi_deg))
            return float(np.min(rng[m])) if np.any(m) else 9.9

        state["front_m"] = _min_sector(-22.0, 22.0)
        state["left_m"] = _min_sector(50.0, 125.0)
        state["right_m"] = _min_sector(-125.0, -50.0)

    sensor_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
    )
    dock_node.create_subscription(String, "/go2/aruco_detections", _on_dets, 10)
    dock_node.create_subscription(LaserScan, "/scan", _on_scan, sensor_qos)

    def _stop() -> None:
        z = Twist()
        for _ in range(3):
            pub_cmd.publish(z)
            time.sleep(0.03)

    t_align = time.monotonic()
    print(f"{_ts_prefix(t0)} Aligning squarely in front of ArUco ID {station_id} (lateral + camera center)...")
    try:
        settle_end = time.monotonic() + 0.25
        while time.monotonic() < settle_end:
            rclpy.spin_once(dock_node, timeout_sec=0.05)

        last_status_print = 0.0
        while True:
            rclpy.spin_once(dock_node, timeout_sec=0.04)
            now = time.monotonic()
            det = state["det"] if (now - state["det_mono"]) <= 0.45 else None
            cmd = ctrl.step(
                det,
                front_obstacle_m=state["front_m"],
                now=now,
                left_obstacle_m=state["left_m"],
                right_obstacle_m=state["right_m"],
            )

            tw = Twist()
            tw.linear.x = float(cmd.vx)
            tw.linear.y = float(cmd.vy)
            tw.angular.z = float(cmd.vyaw)
            pub_cmd.publish(tw)

            if cmd.status == "LOCKED":
                _stop()
                dt_a = time.monotonic() - t_align
                cx_pct = 50.0 if cmd.cx_norm is None else cmd.cx_norm * 100.0
                tz_str = f"{cmd.tz_m:.2f}m" if cmd.tz_m is not None else "?"
                lat_str = f"{cmd.lateral_m:+.2f}m" if cmd.lateral_m is not None else "n/a"
                print(
                    f"{_ts_prefix(t0)} Centered squarely in front of ArUco ID {station_id} "
                    f"(cx={cx_pct:.1f}%, lateral={lat_str}, dist={tz_str}) in {dt_a:.1f}s!"
                )
                return True

            if cmd.status == "TIMEOUT":
                _stop()
                print(
                    f"{_ts_prefix(t0)} ArUco ID {station_id} centering timed out after {timeout_sec:.1f}s "
                    f"(holding current docking pose)."
                )
                return False

            if (now - last_status_print) >= 1.5:
                last_status_print = now
                if cmd.cx_norm is not None:
                    lat_str = f"{cmd.lateral_m:+.2f}m" if cmd.lateral_m is not None else "n/a"
                    print(
                        f"{_ts_prefix(t0)}   [{cmd.status}] ArUco ID {station_id}: "
                        f"cx={cmd.cx_norm * 100.0:.1f}%, lateral={lat_str}, dist={cmd.tz_m:.2f}m, "
                        f"cmd=(vx={cmd.vx:+.2f}, vy={cmd.vy:+.2f}, vyaw={cmd.vyaw:+.2f})"
                    )
                else:
                    print(f"{_ts_prefix(t0)}   [{cmd.status}] sweeping camera for ArUco ID {station_id}...")
            time.sleep(0.03)
    except KeyboardInterrupt:
        _stop()
        raise
    finally:
        _stop()
        dock_node.destroy_node()


def navigate_to_station(
    navigator: BasicNavigator,
    station_id: int,
    stations: dict[int, dict],
    map_yaml_path: Optional[Path] = None,
    align_marker: bool = True,
) -> bool:
    if station_id not in stations:
        print(
            f"{_ts_prefix()} Error: ArUco station ID {station_id} not in stations.yaml. "
            f"Available: {sorted(stations.keys())}",
            file=sys.stderr,
        )
        return False

    info = stations[station_id]
    goal = info["goal_pose"]
    frame = info.get("frame", "map")
    raw_x, raw_y, raw_yaw = float(goal["x"]), float(goal["y"]), float(goal["yaw"])
    gx, gy, gyaw, cl_m = resolve_safe_station_goal(raw_x, raw_y, raw_yaw, map_yaml_path)

    t0 = time.monotonic()
    shift = math.hypot(gx - raw_x, gy - raw_y)
    if shift > 0.02:
        print(
            f"{_ts_prefix(t0)} Station {station_id} goal nudged {shift:.2f} m clear of wall "
            f"(clearance={cl_m:.2f} m): ({raw_x:.2f}, {raw_y:.2f}) -> ({gx:.2f}, {gy:.2f}, yaw={gyaw:.2f})"
        )
    pose = make_pose_stamped(navigator, gx, gy, gyaw, frame_id=frame)
    print(f"{_ts_prefix(t0)} Navigating autonomously via Nav2 to Station ID {station_id} ({gx:.2f}, {gy:.2f}, yaw={gyaw:.2f})...")

    navigator.goToPose(pose)
    last_print = 0.0
    try:
        while not navigator.isTaskComplete():
            fb = navigator.getFeedback()
            now = time.monotonic()
            if fb and (now - last_print) >= 1.0:
                last_print = now
                nav_s = float(fb.navigation_time.sec) + float(fb.navigation_time.nanosec) * 1e-9
                rec = int(getattr(fb, "number_of_recoveries", 0))
                print(
                    f"{_ts_prefix(t0)} Station {station_id}: dist={fb.distance_remaining:.2f} m | "
                    f"nav_time={nav_s:.1f}s | recoveries={rec}"
                )
            time.sleep(0.1)
    except KeyboardInterrupt:
        print(f"\n{_ts_prefix(t0)} Canceling active Nav2 goal to Station {station_id}...")
        try:
            navigator.cancelTask()
        except Exception:
            pass
        raise

    result = navigator.getResult()
    if result == TaskResult.SUCCEEDED:
        print(f"{_ts_prefix(t0)} Nav2 arrived at Station ID {station_id}!")
        if align_marker:
            center_aruco_marker(station_id, t0=t0)
        return True
    print(f"{_ts_prefix(t0)} Navigation to Station ID {station_id} ended with result: {result}", file=sys.stderr)
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Unitree Go2 Nav2 navigation to captured ArUco stations")
    parser.add_argument("--stations-yaml", default="maps/stations.yaml", help="Path to captured stations YAML")
    parser.add_argument("--map-yaml", default="maps/room.yaml", help="Saved map YAML for wall-clearance goal safety")
    parser.add_argument("--station", type=int, help="ArUco station ID to navigate to")
    parser.add_argument("--route", type=int, nargs="+", help="Visit multiple station IDs in order (e.g. --route 0 1 2 3)")
    parser.add_argument("--pause-sec", type=float, default=1.5, help="Pause duration (s) between stations in --route mode")
    parser.add_argument("--interactive", action="store_true", help="Interactive station dispatcher loop (type station IDs live)")
    parser.add_argument("--no-align-marker", action="store_true", help="Skip closed-loop ArUco camera centering after Nav2 arrival")
    parser.add_argument("--set-initial-station", type=int, default=None, help="Set AMCL initial pose to this station ID from stations.yaml")
    parser.add_argument("--list", action="store_true", help="List captured ArUco stations and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stations = load_stations(REPO_ROOT / args.stations_yaml)
    map_yaml_path = None
    if args.map_yaml:
        raw_mp = Path(args.map_yaml)
        cand = raw_mp if raw_mp.is_absolute() else (REPO_ROOT / raw_mp)
        if cand.exists():
            map_yaml_path = cand

    if args.list:
        for sid, info in sorted(stations.items()):
            g = info["goal_pose"]
            sx, sy, syaw, cl = resolve_safe_station_goal(float(g["x"]), float(g["y"]), float(g["yaw"]), map_yaml_path)
            print(
                f"Station ID {sid}: marker={info['marker_xyz']} -> "
                f"goal=({sx:.2f}, {sy:.2f}, yaw={syaw:.2f}, wall_clear={cl:.2f}m)"
            )
        return 0

    if args.station is None and not args.route and not args.interactive and args.set_initial_station is None:
        print("Specify --station <ID>, --route <ID1> <ID2>..., --interactive, --set-initial-station <ID>, or --list.", file=sys.stderr)
        return 1

    rclpy.init()
    navigator = BasicNavigator()
    try:
        if args.set_initial_station is not None:
            if args.set_initial_station not in stations:
                print(
                    f"Error: Initial station ID {args.set_initial_station} not in stations.yaml. Available: {sorted(stations.keys())}",
                    file=sys.stderr,
                )
                return 1
            init_info = stations[args.set_initial_station]
            g = init_info["goal_pose"]
            init_pose = make_pose_stamped(navigator, g["x"], g["y"], g["yaw"], frame_id=init_info.get("frame", "map"))
            print(
                f"{_ts_prefix()} Setting AMCL initial pose to Station ID {args.set_initial_station} "
                f"({g['x']:.2f}, {g['y']:.2f}, yaw={g['yaw']:.2f})..."
            )
            navigator.setInitialPose(init_pose)
            time.sleep(1.0)
            if args.station is None and not args.route and not args.interactive:
                return 0

        print(f"{_ts_prefix()} Waiting for Nav2 to become active...")
        navigator.waitUntilNav2Active()

        align_marker = not args.no_align_marker

        if args.interactive:
            print(f"{_ts_prefix()} Available stations:")
            for sid, info in sorted(stations.items()):
                name = info.get("name", f"station_{sid}")
                g = info["goal_pose"]
                sx, sy, syaw, cl = resolve_safe_station_goal(float(g["x"]), float(g["y"]), float(g["yaw"]), map_yaml_path)
                print(f"  [{sid}] {name} -> ({sx:.2f}, {sy:.2f}, yaw={syaw:.2f}, wall_clear={cl:.2f}m)")
            while True:
                try:
                    raw = input("\nEnter station ID(s) separated by space (or 'q' to quit): ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not raw or raw.lower() in ("q", "quit", "exit"):
                    break
                try:
                    seq = [int(tok) for tok in raw.replace(",", " ").split()]
                except ValueError:
                    print("Please enter integer station IDs (e.g. '2' or '0 2 3').")
                    continue
                for idx, sid in enumerate(seq):
                    if not navigate_to_station(navigator, sid, stations, map_yaml_path=map_yaml_path, align_marker=align_marker):
                        break
                    if idx + 1 < len(seq) and args.pause_sec > 0:
                        time.sleep(args.pause_sec)
            return 0

        if args.route:
            for idx, sid in enumerate(args.route):
                if not navigate_to_station(navigator, sid, stations, map_yaml_path=map_yaml_path, align_marker=align_marker):
                    return 1
                if idx + 1 < len(args.route) and args.pause_sec > 0:
                    time.sleep(args.pause_sec)
            return 0

        if not navigate_to_station(navigator, args.station, stations, map_yaml_path=map_yaml_path, align_marker=align_marker):
            return 1
    except KeyboardInterrupt:
        print(f"\n{_ts_prefix()} Stopped by user.")
        return 0
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
