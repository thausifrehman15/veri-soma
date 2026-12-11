#!/usr/bin/env python3
"""Post-mapping Visual-Semantic & Manhattan-Axis SLAM Map Alignment Tool.

Aligns a saved ROS 2 occupancy grid (maps/<name>.{pgm,yaml}), maps/semantic_map.yaml,
and maps/stations.yaml using:
  1. Dominant straight office pathway axis (or Hough wall orientation) -> clean 0/90-deg Manhattan snap.
  2. Recorded VLM visual-semantic loop-closure anchors -> SE(2) rigid drift alignment report & correction.

Example:
  python3 scripts/align_slam_map.py --map-yaml maps/room.yaml --semantic-yaml maps/semantic_map.yaml
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlm.visual_align import apply_se2_point, compute_manhattan_snap_angle, solve_se2_alignment


def _estimate_hough_wall_angle(img_gray: np.ndarray) -> float:
    """Fallback dominant wall angle (rad) via probabilistic Hough lines on occupied pixels (<100)."""
    walls = (img_gray < 100).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(walls, 1, math.pi / 180.0, threshold=30, minLineLength=25, maxLineGap=8)
    if lines is None or len(lines) == 0:
        return 0.0
    angles, weights = [], []
    for x1, y1, x2, y2 in lines[:, 0, :]:
        # Image y points downward; map y points upward -> negate dy
        dx, dy = float(x2 - x1), float(-(y2 - y1))
        length = math.hypot(dx, dy)
        if length < 10.0:
            continue
        ang = math.atan2(dy, dx)
        # Fold modulo pi/2 to find dominant Manhattan axis offset
        angles.append(4.0 * ang)
        weights.append(length)
    if not weights:
        return 0.0
    w = np.asarray(weights, dtype=np.float64)
    a = np.asarray(angles, dtype=np.float64)
    mean_4a = math.atan2(float(np.sum(w * np.sin(a))), float(np.sum(w * np.cos(a))))
    return 0.25 * mean_4a


def _rotate_pose_about_pivot(
    x: float, y: float, yaw: float, pivot: Tuple[float, float], dtheta: float
) -> Tuple[float, float, float]:
    px, py = pivot
    c, s = math.cos(dtheta), math.sin(dtheta)
    dx, dy = x - px, y - py
    nx = px + c * dx - s * dy
    ny = py + s * dx + c * dy
    nyaw = math.atan2(math.sin(yaw + dtheta), math.cos(yaw + dtheta))
    return round(nx, 3), round(ny, 3), round(nyaw, 3)


def align_slam_map_artifacts(
    map_yaml_path: Optional[Path],
    semantic_yaml_path: Path,
    stations_yaml_path: Optional[Path] = None,
    out_suffix: str = "_aligned",
) -> Dict[str, Any]:
    """Rectify occupancy grid + semantic_map.yaml + stations.yaml to Manhattan corridor axes & visual loop anchors."""
    sem_data = yaml.safe_load(semantic_yaml_path.read_text(encoding="utf-8")) or {}
    pathways = list(sem_data.get("pathways") or [])
    anchors = list(sem_data.get("visual_loop_anchors") or [])

    # 1. Visual-semantic loop closure SE(2) drift estimate (if revisits were recorded)
    vis_se2 = (
        solve_se2_alignment(
            [tuple(a["observed_xy"]) for a in anchors],
            [tuple(a["anchor_xy"]) for a in anchors],
        )
        if anchors
        else {"dx": 0.0, "dy": 0.0, "dtheta_rad": 0.0, "rmse_before_m": 0.0, "rmse_after_m": 0.0, "num_pairs": 0}
    )

    # 2. Dominant straight corridor axis -> Manhattan 0/90-deg snap rotation
    corridor_yaw: Optional[float] = None
    if pathways:
        main_pw = max(pathways, key=lambda p: float(p.get("length_m", 0.0)) * (1.0 + 0.02 * float(p.get("observations", 1))))
        corridor_yaw = float(main_pw.get("yaw_rad", 0.0))
        pivot_xy = (
            0.5 * (float(main_pw["start_xy"][0]) + float(main_pw["end_xy"][0])),
            0.5 * (float(main_pw["start_xy"][1]) + float(main_pw["end_xy"][1])),
        )
    else:
        pivot_xy = (0.0, 0.0)

    out_map_yaml: Optional[Path] = None
    if map_yaml_path is not None and map_yaml_path.exists():
        mcfg = yaml.safe_load(map_yaml_path.read_text(encoding="utf-8")) or {}
        img_rel = mcfg.get("image", "")
        img_path = (map_yaml_path.parent / img_rel) if not Path(img_rel).is_absolute() else Path(img_rel)
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read occupancy map image: {img_path}")
        res = float(mcfg.get("resolution", 0.05))
        orig = mcfg.get("origin", [0.0, 0.0, 0.0])
        ox, oy = float(orig[0]), float(orig[1])
        h, w = img.shape[:2]

        if corridor_yaw is None:
            corridor_yaw = _estimate_hough_wall_angle(img)
            pivot_xy = (ox + 0.5 * w * res, oy + 0.5 * h * res)

        dtheta = compute_manhattan_snap_angle(corridor_yaw)
        # Convert world pivot to pixel coords (y_px = h - 1 - (y - oy)/res)
        piv_px = (pivot_xy[0] - ox) / res
        piv_py = (h - 1.0) - (pivot_xy[1] - oy) / res
        # OpenCV positive angle rotates CCW in screen coords (which matches world CCW rotation!)
        M = cv2.getRotationMatrix2D((piv_px, piv_py), math.degrees(dtheta), 1.0)
        rot_img = cv2.warpAffine(
            img,
            M,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=205,  # Unknown gray in ROS 2 occupancy grids
        )

        # Compute new map origin corresponding to bottom-left pixel (0, h-1) in rotated frame:
        # Since pixel (piv_px, piv_py) still maps to world pivot_xy, world origin (ox, oy) stays unchanged!
        out_pgm = img_path.with_name(img_path.stem + out_suffix + img_path.suffix)
        out_map_yaml = map_yaml_path.with_name(map_yaml_path.stem + out_suffix + map_yaml_path.suffix)
        cv2.imwrite(str(out_pgm), rot_img)
        new_mcfg = dict(mcfg)
        new_mcfg["image"] = out_pgm.name
        new_mcfg["origin"] = [round(ox, 4), round(oy, 4), 0.0]
        out_map_yaml.write_text(yaml.safe_dump(new_mcfg, sort_keys=False), encoding="utf-8")
    else:
        dtheta = compute_manhattan_snap_angle(corridor_yaw or 0.0)

    # 3. Rotate all semantic landmarks, temporary landmarks, pathways, room zones, and hazards consistently
    def _rot_xy(xy: List[float]) -> List[float]:
        nx, ny, _ = _rotate_pose_about_pivot(float(xy[0]), float(xy[1]), 0.0, pivot_xy, dtheta)
        return [nx, ny]

    for key in ("landmarks", "temporary_landmarks"):
        for lm in sem_data.get(key) or []:
            lm["position_xy"] = _rot_xy(lm["position_xy"])
            if "approach_pose" in lm:
                ap = lm["approach_pose"]
                nx, ny, nyaw = _rotate_pose_about_pivot(float(ap["x"]), float(ap["y"]), float(ap["yaw"]), pivot_xy, dtheta)
                lm["approach_pose"] = {"x": nx, "y": ny, "yaw": nyaw}
    for pw in sem_data.get("pathways") or []:
        pw["start_xy"] = _rot_xy(pw["start_xy"])
        pw["end_xy"] = _rot_xy(pw["end_xy"])
        pw["yaw_rad"] = round(math.atan2(math.sin(float(pw.get("yaw_rad", 0.0)) + dtheta), math.cos(float(pw.get("yaw_rad", 0.0)) + dtheta)), 3)
    for rz in sem_data.get("room_zones") or []:
        rz["center_xy"] = _rot_xy(rz["center_xy"])
    for hz in sem_data.get("hazard_zones") or []:
        hz["center_xy"] = _rot_xy(hz["center_xy"])

    sem_data["alignment_metadata"] = {
        "manhattan_snap_deg": round(math.degrees(dtheta), 2),
        "pivot_xy": [round(pivot_xy[0], 3), round(pivot_xy[1], 3)],
        "visual_loop_se2": vis_se2,
    }
    out_sem_yaml = semantic_yaml_path.with_name(semantic_yaml_path.stem + out_suffix + semantic_yaml_path.suffix)
    out_sem_yaml.write_text(yaml.safe_dump(sem_data, sort_keys=False), encoding="utf-8")

    out_stations_yaml: Optional[Path] = None
    if stations_yaml_path is not None and stations_yaml_path.exists():
        sdata = yaml.safe_load(stations_yaml_path.read_text(encoding="utf-8")) or {}
        for info in (sdata.get("stations") or {}).values():
            if "marker_pose" in info:
                mp = info["marker_pose"]
                nx, ny, nyaw = _rotate_pose_about_pivot(float(mp["x"]), float(mp["y"]), float(mp.get("yaw", 0.0)), pivot_xy, dtheta)
                mp["x"], mp["y"], mp["yaw"] = nx, ny, nyaw
            if "goal_pose" in info:
                gp = info["goal_pose"]
                nx, ny, nyaw = _rotate_pose_about_pivot(float(gp["x"]), float(gp["y"]), float(gp.get("yaw", 0.0)), pivot_xy, dtheta)
                gp["x"], gp["y"], gp["yaw"] = nx, ny, nyaw
        out_stations_yaml = stations_yaml_path.with_name(stations_yaml_path.stem + out_suffix + stations_yaml_path.suffix)
        out_stations_yaml.write_text(yaml.safe_dump(sdata, sort_keys=False), encoding="utf-8")

    return {
        "manhattan_snap_deg": round(math.degrees(dtheta), 2),
        "visual_loop_se2": vis_se2,
        "out_map_yaml": str(out_map_yaml) if out_map_yaml else None,
        "out_semantic_yaml": str(out_sem_yaml),
        "out_stations_yaml": str(out_stations_yaml) if out_stations_yaml else None,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Align saved SLAM occupancy grid + semantic map via corridor Manhattan snap & visual loop anchors")
    p.add_argument("--map-yaml", default="maps/room.yaml", help="Input saved SLAM map YAML (optional if only aligning semantic map)")
    p.add_argument("--semantic-yaml", default="maps/semantic_map.yaml", help="Input VERI-SOMA semantic_map.yaml")
    p.add_argument("--stations-yaml", default="maps/stations.yaml", help="Optional ArUco stations.yaml")
    p.add_argument("--suffix", default="_aligned", help="Filename suffix for aligned outputs")
    args = p.parse_args()

    map_p = Path(args.map_yaml)
    sem_p = Path(args.semantic_yaml)
    st_p = Path(args.stations_yaml) if args.stations_yaml else None
    res = align_slam_map_artifacts(
        map_yaml_path=map_p if map_p.exists() else None,
        semantic_yaml_path=sem_p,
        stations_yaml_path=st_p if (st_p and st_p.exists()) else None,
        out_suffix=args.suffix,
    )
    print(yaml.safe_dump(res, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
