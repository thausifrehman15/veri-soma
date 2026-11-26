"""Fast 2D Gaussian Likelihood-Field Global Scan Matcher for Unitree Go2 self-localization.

Given a saved ROS 2 occupancy grid (``maps/<name>.yaml`` + ``.pgm``) and a gravity-aligned
3D/2D LiDAR wall point cloud in ``base_link``, performs an exhaustive coarse-to-fine global
search over all valid free-space ``(x, y, yaw)`` poses in ~350 ms on CPU, checks uniqueness
against non-neighboring corridor hypotheses to reject 180-degree symmetry traps, and outputs
a ready-to-publish AMCL ``/initialpose`` seed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class GlobalMatchResult:
    x: float
    y: float
    yaw: float
    score: float
    runner_up_score: float
    margin: float
    num_rays: int
    is_confident: bool
    elapsed_ms: float


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def should_relocalize_from_aruco_drift(
    current_map_pose: tuple[float, float, float],
    aruco_pose: tuple[float, float, float],
    pos_thresh_m: float = 0.40,
    yaw_thresh_rad: float = math.radians(18.0),
) -> bool:
    """Return True if a confident ArUco observation disagrees with current AMCL map pose beyond thresholds."""
    pos_err = math.hypot(aruco_pose[0] - current_map_pose[0], aruco_pose[1] - current_map_pose[1])
    yaw_err = abs(wrap_angle(aruco_pose[2] - current_map_pose[2]))
    return pos_err > pos_thresh_m or yaw_err > yaw_thresh_rad


def extract_polar_rays(
    pts_base: np.ndarray,
    min_range: float = 0.30,
    max_range: float = 12.0,
    num_bins: int = 180,
) -> np.ndarray:
    """Reduce an (N, 2+) base_link wall cloud to at most ``num_bins`` closest polar hits (M, 2) float32."""
    if pts_base is None or pts_base.ndim != 2 or pts_base.shape[1] < 2 or pts_base.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)

    xs = pts_base[:, 0].astype(np.float32, copy=False)
    ys = pts_base[:, 1].astype(np.float32, copy=False)
    finite = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[finite]
    ys = ys[finite]
    if xs.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    ranges = np.hypot(xs, ys)
    keep = (ranges >= min_range) & (ranges <= max_range)
    if not np.any(keep):
        return np.empty((0, 2), dtype=np.float32)

    xs = xs[keep]
    ys = ys[keep]
    ranges = ranges[keep]

    angles = np.arctan2(ys, xs)
    bin_idx = np.floor((angles + np.pi) / (2.0 * np.pi) * num_bins).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, num_bins - 1)

    min_r = np.full(num_bins, np.inf, dtype=np.float32)
    np.minimum.at(min_r, bin_idx, ranges)

    valid_bins = np.flatnonzero(np.isfinite(min_r))
    if valid_bins.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    bin_angles = ((valid_bins.astype(np.float32) + 0.5) / float(num_bins)) * (2.0 * np.pi) - np.pi
    r_valid = min_r[valid_bins]
    return np.column_stack((r_valid * np.cos(bin_angles), r_valid * np.sin(bin_angles))).astype(np.float32)


class OccupancyGridGlobalLocalizer:
    """Coarse-to-fine 2D correlative scan matcher on a ROS 2 OccupancyGrid (.yaml + .pgm)."""

    def __init__(
        self,
        grid_img: np.ndarray,
        resolution: float,
        origin_xy: tuple[float, float],
        occupied_thresh: float = 0.65,
        free_thresh: float = 0.25,
        negate: int = 0,
        sigma_m: float = 0.12,
        robot_radius_m: float = 0.10,
        coarse_step_cells: int = 3,
        coarse_angles: int = 72,
    ) -> None:
        if grid_img is None or grid_img.ndim != 2:
            raise ValueError("grid_img must be a 2D uint8 grayscale occupancy image")

        self.resolution = float(resolution)
        self.inv_resolution = 1.0 / self.resolution
        self.origin_x = float(origin_xy[0])
        self.origin_y = float(origin_xy[1])
        self.height, self.width = int(grid_img.shape[0]), int(grid_img.shape[1])
        self.coarse_angles = int(coarse_angles)

        # In ROS 2 nav2_map_server trinary PGMs: 254=free, 205=unknown, 0=occupied (inverted when negate!=0).
        # Treat ~205 explicitly as UNKNOWN (not free!) so we never search outside mapped free space.
        if int(negate) == 0:
            occ_mask = grid_img <= int(round((1.0 - float(occupied_thresh)) * 255.0))
            free_mask = grid_img >= 245
        else:
            occ_mask = grid_img >= int(round(float(occupied_thresh) * 255.0))
            free_mask = grid_img <= 10

        # Build Gaussian wall likelihood lookup table via OpenCV Euclidean distance transform
        wall_bin = np.where(occ_mask, 0, 255).astype(np.uint8)
        dist_px = cv2.distanceTransform(wall_bin, cv2.DIST_L2, 3)
        sigma_px = max(1.0, float(sigma_m) * self.inv_resolution)
        self.lut = np.exp(-0.5 * (dist_px / sigma_px) ** 2).astype(np.float32)

        # Keep free cells clear of OCCUPIED walls only (do NOT erode around stray unknown 205 specks!)
        dilate_px = max(1, int(round(float(robot_radius_m) * self.inv_resolution)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        near_wall = cv2.dilate(occ_mask.astype(np.uint8), kernel) > 0
        valid = free_mask & (~near_wall)
        self.valid_free = valid if np.any(valid) else free_mask

        step = max(1, int(coarse_step_cells))
        cy_idx, cx_idx = np.where(self.valid_free[::step, ::step])
        if cy_idx.size == 0:
            cy_idx, cx_idx = np.where(self.valid_free)
            step = 1
        self.coarse_rows = (cy_idx * step).astype(np.int32)
        self.coarse_cols = (cx_idx * step).astype(np.int32)
        self.coarse_x = self.origin_x + (self.coarse_cols.astype(np.float32) + 0.5) * self.resolution
        self.coarse_y = self.origin_y + ((self.height - 1 - self.coarse_rows).astype(np.float32) + 0.5) * self.resolution
        self.thetas = np.linspace(-np.pi, np.pi, self.coarse_angles, endpoint=False, dtype=np.float32)

    @classmethod
    def from_yaml(
        cls,
        map_yaml_path: str | Path,
        **kwargs,
    ) -> "OccupancyGridGlobalLocalizer":
        yaml_path = Path(map_yaml_path).resolve()
        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        img_rel = Path(meta["image"])
        img_path = img_rel if img_rel.is_absolute() else (yaml_path.parent / img_rel)
        grid_img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if grid_img is None:
            raise FileNotFoundError(f"Could not read occupancy map image: {img_path}")
        origin = meta.get("origin", [0.0, 0.0, 0.0])
        return cls(
            grid_img=grid_img,
            resolution=float(meta["resolution"]),
            origin_xy=(float(origin[0]), float(origin[1])),
            occupied_thresh=float(meta.get("occupied_thresh", 0.65)),
            free_thresh=float(meta.get("free_thresh", 0.25)),
            negate=int(meta.get("negate", 0)),
            **kwargs,
        )

    def pixel_to_map(self, col: float, row: float) -> tuple[float, float]:
        mx = self.origin_x + (float(col) + 0.5) * self.resolution
        my = self.origin_y + ((self.height - 1.0 - float(row)) + 0.5) * self.resolution
        return mx, my

    def map_to_pixel(self, mx: float, my: float) -> tuple[int, int]:
        col = int(round((float(mx) - self.origin_x) * self.inv_resolution - 0.5))
        row = int(round((self.height - 1.0) - ((float(my) - self.origin_y) * self.inv_resolution - 0.5)))
        return col, row

    def _refine_around(
        self,
        rays: np.ndarray,
        center_col: int,
        center_row: int,
        center_yaw: float,
        xy_window_cells: int = 4,
        yaw_window_deg: float = 6.0,
        yaw_step_deg: float = 1.0,
    ) -> tuple[float, float, float, float]:
        cols = np.arange(
            max(0, center_col - xy_window_cells),
            min(self.width, center_col + xy_window_cells + 1),
            dtype=np.int32,
        )
        rows = np.arange(
            max(0, center_row - xy_window_cells),
            min(self.height, center_row + xy_window_cells + 1),
            dtype=np.int32,
        )
        grid_c, grid_r = np.meshgrid(cols, rows)
        flat_c = grid_c.ravel()
        flat_r = grid_r.ravel()
        keep = self.valid_free[flat_r, flat_c]
        if np.any(keep):
            flat_c = flat_c[keep]
            flat_r = flat_r[keep]

        n_steps = max(1, int(round(2.0 * yaw_window_deg / yaw_step_deg))) + 1
        fine_yaws = center_yaw + np.deg2rad(np.linspace(-yaw_window_deg, yaw_window_deg, n_steps, dtype=np.float32))

        best_score = -1.0
        best_c = center_col
        best_r = center_row
        best_yaw = center_yaw
        rx = rays[:, 0]
        ry = rays[:, 1]
        inv_res = self.inv_resolution
        w_max = self.width - 1
        h_max = self.height - 1

        for th in fine_yaws:
            c = float(np.cos(th))
            s = float(np.sin(th))
            ox = np.rint((c * rx - s * ry) * inv_res).astype(np.int32)
            oy = np.rint(-(s * rx + c * ry) * inv_res).astype(np.int32)
            px = np.clip(flat_c[:, None] + ox[None, :], 0, w_max)
            py = np.clip(flat_r[:, None] + oy[None, :], 0, h_max)
            scores = self.lut[py, px].mean(axis=1)
            idx = int(np.argmax(scores))
            sc = float(scores[idx])
            if sc > best_score:
                best_score = sc
                best_c = int(flat_c[idx])
                best_r = int(flat_r[idx])
                best_yaw = wrap_angle(float(th))

        mx, my = self.pixel_to_map(best_c, best_r)
        return mx, my, best_yaw, best_score

    def localize_scan(
        self,
        pts_base: np.ndarray,
        min_rays: int = 40,
        min_score: float = 0.72,
        min_margin: float = 0.08,
        neighbor_dist_m: float = 1.0,
        neighbor_angle_deg: float = 30.0,
    ) -> GlobalMatchResult:
        """Globally match a base_link wall cloud against the map and verify pose uniqueness."""
        t0 = time.perf_counter()
        rays = extract_polar_rays(pts_base)
        num_rays = int(rays.shape[0])
        if num_rays < min_rays or self.coarse_cols.size == 0:
            return GlobalMatchResult(
                x=0.0,
                y=0.0,
                yaw=0.0,
                score=0.0,
                runner_up_score=0.0,
                margin=0.0,
                num_rays=num_rays,
                is_confident=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        n_angles = self.thetas.size
        n_cells = self.coarse_cols.size
        score_mat = np.empty((n_angles, n_cells), dtype=np.float32)

        # Subsample rays in coarse pass (<= 90 rays) for ~2x speedup; full rays are used in fine pass
        coarse_rays = rays[::2] if num_rays > 90 else rays
        rx = coarse_rays[:, 0]
        ry = coarse_rays[:, 1]
        inv_res = self.inv_resolution
        w_max = self.width - 1
        h_max = self.height - 1

        for ti, th in enumerate(self.thetas):
            c = float(np.cos(th))
            s = float(np.sin(th))
            ox = np.rint((c * rx - s * ry) * inv_res).astype(np.int32)
            oy = np.rint(-(s * rx + c * ry) * inv_res).astype(np.int32)
            px = np.clip(self.coarse_cols[:, None] + ox[None, :], 0, w_max)
            py = np.clip(self.coarse_rows[:, None] + oy[None, :], 0, h_max)
            score_mat[ti, :] = self.lut[py, px].mean(axis=1)

        # Extract top-3 non-neighboring coarse peaks so fine refinement compares true distinct candidates
        neighbor_dist_sq = float(neighbor_dist_m) ** 2
        neighbor_ang_rad = math.radians(float(neighbor_angle_deg))
        masked = score_mat.copy()
        peaks: list[tuple[int, int, float]] = []

        for _ in range(3):
            flat_idx = int(np.argmax(masked))
            peak_score = float(masked.ravel()[flat_idx])
            if peak_score <= 0.0:
                break
            ti, ci = divmod(flat_idx, n_cells)
            peaks.append((ti, ci, peak_score))

            # Mask out all hypotheses within neighbor_dist_m AND neighbor_angle_deg of this peak
            dx = self.coarse_x - self.coarse_x[ci]
            dy = self.coarse_y - self.coarse_y[ci]
            near_xy = (dx * dx + dy * dy) <= neighbor_dist_sq
            ang_diff = np.abs(np.arctan2(np.sin(self.thetas - self.thetas[ti]), np.cos(self.thetas - self.thetas[ti])))
            near_ang = ang_diff <= neighbor_ang_rad
            masked[np.ix_(near_ang, near_xy)] = -1.0

        if not peaks:
            return GlobalMatchResult(
                x=0.0,
                y=0.0,
                yaw=0.0,
                score=0.0,
                runner_up_score=0.0,
                margin=0.0,
                num_rays=num_rays,
                is_confident=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Fine-refine all extracted distinct peaks (up to 3) so discretization never picks the wrong peak
        refined: list[tuple[float, float, float, float]] = []
        for ti, ci, _ in peaks:
            refined.append(
                self._refine_around(
                    rays,
                    int(self.coarse_cols[ci]),
                    int(self.coarse_rows[ci]),
                    float(self.thetas[ti]),
                )
            )
        refined.sort(key=lambda item: item[3], reverse=True)
        best_x, best_y, best_yaw, best_score = refined[0]
        runner_up = refined[1][3] if len(refined) > 1 else 0.0
        margin = max(0.0, best_score - runner_up)
        is_confident = (num_rays >= min_rays) and (best_score >= min_score) and (margin >= min_margin)

        return GlobalMatchResult(
            x=best_x,
            y=best_y,
            yaw=best_yaw,
            score=best_score,
            runner_up_score=runner_up,
            margin=margin,
            num_rays=num_rays,
            is_confident=is_confident,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
