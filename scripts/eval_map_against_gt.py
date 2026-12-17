#!/usr/bin/env python3
"""Offline SE(2)-aligned Ground-Truth Map Generation Evaluator for VERI-SOMA.

Strictly for post-run map-generation assessment (never used by the live robot stack).
Aligns one or more saved ROS 2 OccupancyGrid maps (.yaml/.pgm) to a ground-truth map
(e.g. maps/lab_corridor.yaml) via coarse-to-fine SE(2) rigid registration and reports:
  - GT Free-Space Coverage (%) and Free-Space IoU (%)
  - Wall Precision / Recall / F1 at 0.15 m and 0.25 m tolerance
  - Symmetric Wall Chamfer Distance (mean, median, p95 in cm)
  - Loop-Closure Topology (interior free-space cycle >= 4.0 m^2)
  - Optional visual diagnostic overlay PNGs and JSON summary
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage, optimize, signal
import yaml


@dataclass
class LoadedMap:
    name: str
    resolution: float
    origin_xy: Tuple[float, float]
    free_mask: np.ndarray  # bool (H, W)
    occ_mask: np.ndarray   # bool (H, W)


def load_ros_map(path: Path) -> LoadedMap:
    """Load a ROS 2 map_saver .yaml (or .pgm with sibling .yaml) into binary free/occ masks."""
    p = Path(path)
    if p.suffix.lower() == ".pgm":
        pgm_path = p
        yaml_path = p.with_suffix(".yaml")
    else:
        yaml_path = p
        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        img_rel = str(meta.get("image", p.with_suffix(".pgm").name))
        pgm_path = (yaml_path.parent / img_rel).resolve() if not Path(img_rel).is_absolute() else Path(img_rel)

    if yaml_path.exists():
        meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    else:
        meta = {}

    res = float(meta.get("resolution", 0.05))
    orig = meta.get("origin", [0.0, 0.0, 0.0])
    negate = int(meta.get("negate", 0))
    occ_th = float(meta.get("occupied_thresh", 0.65))
    free_th = float(meta.get("free_thresh", 0.25))

    arr = np.asarray(Image.open(pgm_path).convert("L"), dtype=np.float32)
    # Standard ROS 2 map_saver trinary PGM encoding: free=254 (>=250), unknown=205, occupied=0 (<=50).
    # (Using raw free_thresh=0.25 on (255-arr)/255 would falsely classify unknown=205 (0.196) as free!)
    if negate:
        occ_mask = arr >= 205.0
        free_mask = arr <= 5.0
    else:
        occ_mask = arr <= 50.0
        free_mask = arr >= 250.0

    return LoadedMap(
        name=yaml_path.stem,
        resolution=res,
        origin_xy=(float(orig[0]), float(orig[1])),
        free_mask=free_mask,
        occ_mask=occ_mask,
    )


def _resample_mask(mask: np.ndarray, scale: float, dilate_occ: bool = False) -> np.ndarray:
    if abs(scale - 1.0) < 1e-3:
        return mask.astype(bool)
    h, w = mask.shape
    nh = max(4, int(round(h * scale)))
    nw = max(4, int(round(w * scale)))
    resized = cv2.resize(mask.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA)
    return resized >= (64 if dilate_occ else 128)


def _warp_mask_se2(
    src_mask: np.ndarray,
    dst_shape: Tuple[int, int],
    theta_rad: float,
    tx_px: float,
    ty_px: float,
) -> np.ndarray:
    """Warp src_mask into dst_shape using rotation around src center + (tx_px, ty_px) shift into dst."""
    sh, sw = src_mask.shape
    dh, dw = dst_shape
    cx, cy = 0.5 * sw, 0.5 * sh
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    # x_dst = c*(x_src - cx) - s*(y_src - cy) + tx_px
    # y_dst = s*(x_src - cx) + c*(y_src - cy) + ty_px
    M = np.array(
        [
            [c, -s, tx_px - c * cx + s * cy],
            [s, c, ty_px - s * cx - c * cy],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        src_mask.astype(np.uint8) * 255,
        M,
        (dw, dh),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 127


def _rotate_template(img: np.ndarray, theta_rad: float) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Rotate 2D float template around its center with bounding-box expansion; return (rot, new_center)."""
    h, w = img.shape
    c, s = abs(math.cos(theta_rad)), abs(math.sin(theta_rad))
    nw = max(1, int(math.ceil(w * c + h * s)))
    nh = max(1, int(math.ceil(h * c + w * s)))
    cx, cy = 0.5 * w, 0.5 * h
    ncx, ncy = 0.5 * nw, 0.5 * nh
    ca, sa = math.cos(theta_rad), math.sin(theta_rad)
    M = np.array(
        [
            [ca, -sa, ncx - ca * cx + sa * cy],
            [sa, ca, ncy - sa * cx - ca * cy],
        ],
        dtype=np.float32,
    )
    rot = cv2.warpAffine(img.astype(np.float32), M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return rot, (ncx, ncy)


def align_map_to_gt(
    gt: LoadedMap,
    run: LoadedMap,
    *,
    coarse_step_deg: int = 5,
    top_k_hypotheses: int = 5,
) -> Dict[str, Any]:
    """Coarse-to-fine SE(2) rigid alignment of run map onto GT map pixel frame."""
    # Match resolution first
    if abs(run.resolution - gt.resolution) > 1e-4:
        sc = run.resolution / gt.resolution
        run_free = _resample_mask(run.free_mask, sc, dilate_occ=False)
        run_occ = _resample_mask(run.occ_mask, sc, dilate_occ=True)
    else:
        run_free = run.free_mask
        run_occ = run.occ_mask

    res = gt.resolution
    gh, gw = gt.occ_mask.shape

    # 1. Coarse FFT cross-correlation on 4x downsampled (~0.20 m/px) wall-attraction + free field
    ds = 0.25
    gt_occ_c = _resample_mask(gt.occ_mask, ds, dilate_occ=True)
    gt_free_c = _resample_mask(gt.free_mask, ds, dilate_occ=False)
    run_occ_c = _resample_mask(run_occ, ds, dilate_occ=True)
    run_free_c = _resample_mask(run_free, ds, dilate_occ=False)

    gt_dt_c = ndimage.distance_transform_edt(~gt_occ_c).astype(np.float32)
    gt_field = np.exp(-gt_dt_c / 2.2) + 0.25 * gt_free_c.astype(np.float32)
    run_tmpl = run_occ_c.astype(np.float32) + 0.20 * run_free_c.astype(np.float32)

    angle_candidates: List[Tuple[float, float, float, float]] = []
    for deg in range(0, 360, max(1, int(coarse_step_deg))):
        th = math.radians(float(deg))
        rot_t, (ncx, ncy) = _rotate_template(run_tmpl, th)
        corr = signal.fftconvolve(gt_field, rot_t[::-1, ::-1], mode="full")
        idx = int(np.argmax(corr))
        ry, rx = divmod(idx, corr.shape[1])
        score = float(corr[ry, rx])
        # In mode="full", correlation peak at (ry, rx) corresponds to template top-left at
        # (ry - (rh - 1), rx - (rw - 1)) in gt_field, so template center lands at:
        rh, rw = rot_t.shape
        tx_c = (rx - (rw - 1)) + ncx
        ty_c = (ry - (rh - 1)) + ncy
        angle_candidates.append((score, float(deg), tx_c / ds, ty_c / ds))

    angle_candidates.sort(key=lambda x: x[0], reverse=True)
    seeds: List[Tuple[float, float, float]] = []
    for _, deg, tx, ty in angle_candidates:
        if all(abs(((deg - sdeg + 180.0) % 360.0) - 180.0) >= 12.0 for sdeg, _, _ in seeds):
            seeds.append((deg, tx, ty))
            if len(seeds) >= max(1, int(top_k_hypotheses)):
                break

    # 2. Fine full-res SE(2) refinement minimizing clipped Chamfer distance to GT walls
    gt_wall_dt_m = (ndimage.distance_transform_edt(~gt.occ_mask) * res).astype(np.float32)
    ys_w, xs_w = np.nonzero(run_occ)
    if len(xs_w) == 0:
        return {
            "theta_rad": 0.0,
            "theta_deg": 0.0,
            "tx_px": 0.5 * gw,
            "ty_px": 0.5 * gh,
            "aligned_free": np.zeros_like(gt.free_mask, dtype=bool),
            "aligned_occ": np.zeros_like(gt.occ_mask, dtype=bool),
        }

    sh, sw = run_occ.shape
    cx, cy = 0.5 * sw, 0.5 * sh
    stride = max(1, len(xs_w) // 3500)
    px_rel = (xs_w[::stride].astype(np.float64) - cx)
    py_rel = (ys_w[::stride].astype(np.float64) - cy)

    ys_f, xs_f = np.nonzero(run_free)
    f_stride = max(1, len(xs_f) // 3500) if len(xs_f) > 0 else 1
    fx_rel = (xs_f[::f_stride].astype(np.float64) - cx) if len(xs_f) > 0 else np.empty(0)
    fy_rel = (ys_f[::f_stride].astype(np.float64) - cy) if len(xs_f) > 0 else np.empty(0)

    def _loss(params: np.ndarray) -> float:
        ddeg, tx, ty = float(params[0]), float(params[1]), float(params[2])
        th = math.radians(ddeg)
        c, s = math.cos(th), math.sin(th)
        gx = np.rint(c * px_rel - s * py_rel + tx).astype(np.int32)
        gy = np.rint(s * px_rel + c * py_rel + ty).astype(np.int32)
        inb = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
        wall_cost = np.full(gx.shape, 0.65, dtype=np.float64)
        if np.any(inb):
            wall_cost[inb] = np.minimum(gt_wall_dt_m[gy[inb], gx[inb]], 0.60)
        mean_w = float(np.mean(wall_cost))

        free_bonus = 0.0
        if fx_rel.size > 0:
            fgx = np.rint(c * fx_rel - s * fy_rel + tx).astype(np.int32)
            fgy = np.rint(s * fx_rel + c * fy_rel + ty).astype(np.int32)
            finb = (fgx >= 0) & (fgx < gw) & (fgy >= 0) & (fgy < gh)
            if np.any(finb):
                free_bonus = float(np.mean(gt.free_mask[fgy[finb], fgx[finb]]))
        return mean_w - 0.12 * free_bonus

    best_loss = float("inf")
    best_params = (seeds[0][0], seeds[0][1], seeds[0][2])
    for sdeg, stx, sty in seeds:
        res_opt = optimize.minimize(
            _loss,
            x0=np.array([sdeg, stx, sty], dtype=np.float64),
            method="Powell",
            options={"xtol": 0.15, "ftol": 1e-4, "maxiter": 120},
        )
        if float(res_opt.fun) < best_loss:
            best_loss = float(res_opt.fun)
            best_params = (float(res_opt.x[0]) % 360.0, float(res_opt.x[1]), float(res_opt.x[2]))

    th_rad = math.radians(best_params[0])
    aligned_free = _warp_mask_se2(run_free, (gh, gw), th_rad, best_params[1], best_params[2])
    aligned_occ = _warp_mask_se2(run_occ, (gh, gw), th_rad, best_params[1], best_params[2])
    return {
        "theta_rad": th_rad,
        "theta_deg": round(best_params[0], 2),
        "tx_px": round(best_params[1], 2),
        "ty_px": round(best_params[2], 2),
        "aligned_free": aligned_free,
        "aligned_occ": aligned_occ,
    }


def count_free_space_loops(free_mask: np.ndarray, resolution: float, min_hole_area_m2: float = 4.0) -> int:
    """Count enclosed interior loops (Betti-1 cycles >= min_hole_area_m2) in a free-space mask."""
    if not np.any(free_mask):
        return 0
    # Bridge tiny 1-2 pixel scan speckles (0.25 m closing) without closing real corridors
    k_rad = max(1, int(round(0.25 / max(1e-3, resolution))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_rad + 1, 2 * k_rad + 1))
    closed = cv2.morphologyEx(free_mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel) > 127

    inv = (~closed).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = inv.shape
    min_px = int(round(float(min_hole_area_m2) / (resolution * resolution)))
    loops = 0
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if area < min_px:
            continue
        # Interior hole does NOT touch the outer image boundary
        if x > 0 and y > 0 and (x + bw) < w and (y + bh) < h:
            loops += 1
    return loops


def evaluate_map_against_gt(
    gt: LoadedMap,
    run: LoadedMap,
    *,
    overlay_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Align run map to GT and compute coverage, IoU, wall F1, Chamfer error, and loop topology."""
    aligned = align_map_to_gt(gt, run)
    a_free = aligned["aligned_free"]
    a_occ = aligned["aligned_occ"]
    res = gt.resolution
    cell_m2 = res * res

    gt_free_n = max(1, int(np.count_nonzero(gt.free_mask)))
    run_free_n = int(np.count_nonzero(a_free))
    inter_free = int(np.count_nonzero(gt.free_mask & a_free))
    union_free = max(1, int(np.count_nonzero(gt.free_mask | a_free)))

    cov_pct = 100.0 * inter_free / gt_free_n
    iou_pct = 100.0 * inter_free / union_free

    # Wall distance transforms (in meters)
    dt_to_gt = ndimage.distance_transform_edt(~gt.occ_mask) * res
    dt_to_run = ndimage.distance_transform_edt(~a_occ) * res if np.any(a_occ) else np.full_like(dt_to_gt, 99.0)

    d_run_to_gt = dt_to_gt[a_occ] if np.any(a_occ) else np.array([99.0])
    d_gt_to_run = dt_to_run[gt.occ_mask] if np.any(gt.occ_mask) else np.array([99.0])

    def _prf(tol_m: float) -> Tuple[float, float, float]:
        prec = 100.0 * float(np.mean(d_run_to_gt <= tol_m))
        rec = 100.0 * float(np.mean(d_gt_to_run <= tol_m))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-6 else 0.0
        return round(prec, 1), round(rec, 1), round(f1, 1)

    p15, r15, f15 = _prf(0.15)
    p25, r25, f25 = _prf(0.25)

    all_d = np.concatenate([d_run_to_gt, d_gt_to_run])
    chamfer_mean_cm = round(float(np.mean(all_d)) * 100.0, 1)
    chamfer_med_cm = round(float(np.median(all_d)) * 100.0, 1)
    chamfer_p95_cm = round(float(np.percentile(all_d, 95.0)) * 100.0, 1)

    gt_loops = count_free_space_loops(gt.free_mask, res)
    run_loops = count_free_space_loops(a_free, res)

    if overlay_path is not None:
        save_overlay_png(gt, a_free, a_occ, dt_to_gt, dt_to_run, overlay_path, run.name)

    return {
        "map_name": run.name,
        "gt_name": gt.name,
        "gt_free_m2": round(gt_free_n * cell_m2, 1),
        "run_free_m2": round(run_free_n * cell_m2, 1),
        "gt_coverage_pct": round(cov_pct, 1),
        "free_iou_pct": round(iou_pct, 1),
        "wall_prec_15cm_pct": p15,
        "wall_rec_15cm_pct": r15,
        "wall_f1_15cm_pct": f15,
        "wall_prec_25cm_pct": p25,
        "wall_rec_25cm_pct": r25,
        "wall_f1_25cm_pct": f25,
        "chamfer_mean_cm": chamfer_mean_cm,
        "chamfer_median_cm": chamfer_med_cm,
        "chamfer_p95_cm": chamfer_p95_cm,
        "gt_loops": gt_loops,
        "run_loops": run_loops,
        "loop_closed": bool(run_loops >= max(1, gt_loops)),
        "align_theta_deg": aligned["theta_deg"],
        "align_tx_px": aligned["tx_px"],
        "align_ty_px": aligned["ty_px"],
    }


def save_overlay_png(
    gt: LoadedMap,
    aligned_free: np.ndarray,
    aligned_occ: np.ndarray,
    dt_to_gt: np.ndarray,
    dt_to_run: np.ndarray,
    out_path: Path,
    run_name: str,
) -> None:
    """Save diagnostic RGB overlay comparing aligned run map against ground truth."""
    h, w = gt.occ_mask.shape
    canvas = np.full((h, w, 3), 210, dtype=np.uint8)  # unknown = light gray

    # Free-space regions
    canvas[gt.free_mask & ~aligned_free] = (255, 245, 190)   # missed GT free = pale yellow
    canvas[aligned_free & ~gt.free_mask] = (225, 210, 245)   # extra run free = pale purple
    canvas[gt.free_mask & aligned_free] = (195, 245, 250)    # covered GT free = light cyan

    # Walls (tolerance = 0.20 m)
    missed_gt_wall = gt.occ_mask & (dt_to_run > 0.20)
    extra_run_wall = aligned_occ & (dt_to_gt > 0.20)
    matched_wall = (gt.occ_mask & (dt_to_run <= 0.20)) | (aligned_occ & (dt_to_gt <= 0.20))

    canvas[missed_gt_wall] = (220, 45, 45)    # red = missed GT wall
    canvas[extra_run_wall] = (245, 145, 25)   # orange = extra / drifted run wall
    canvas[matched_wall] = (25, 165, 65)      # green = matched wall

    # Add compact header banner with legend
    banner = np.full((34, w, 3), 30, dtype=np.uint8)
    full = np.vstack([banner, canvas])
    cv2.putText(
        full,
        f"{run_name} vs {gt.name} | Green:Match  Red:MissedGT  Orange:Drift  Cyan:CovFree  Yellow:MissedFree",
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(full).save(out_path)


def format_markdown_table(results: Sequence[Dict[str, Any]]) -> str:
    header = (
        "| Run Map | GT Free Cov (%) | Free IoU (%) | Wall P/R/F1 @15cm (%) | Wall P/R/F1 @25cm (%) | "
        "Chamfer med/mean (cm) | Loop Closed (run/gt) | Align (deg) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|:---:|---:|"
    rows = [header, sep]
    for r in results:
        rows.append(
            f"| `{r['map_name']}` | **{r['gt_coverage_pct']:.1f}%** ({r['run_free_m2']:.1f}/{r['gt_free_m2']:.1f} m²) "
            f"| {r['free_iou_pct']:.1f}% "
            f"| {r['wall_prec_15cm_pct']:.1f} / {r['wall_rec_15cm_pct']:.1f} / **{r['wall_f1_15cm_pct']:.1f}** "
            f"| {r['wall_prec_25cm_pct']:.1f} / {r['wall_rec_25cm_pct']:.1f} / **{r['wall_f1_25cm_pct']:.1f}** "
            f"| {r['chamfer_median_cm']:.1f} / {r['chamfer_mean_cm']:.1f} "
            f"| {'YES' if r['loop_closed'] else 'NO'} ({r['run_loops']}/{r['gt_loops']}) "
            f"| {r['align_theta_deg']:.1f}° |"
        )
    return "\n".join(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Offline SE(2)-aligned Ground-Truth Map Generation Evaluator")
    p.add_argument("--gt", required=True, help="Ground-truth map .yaml or .pgm (e.g. maps/lab_corridor.yaml)")
    p.add_argument("--maps", nargs="+", required=True, help="One or more autonomous run map .yaml/.pgm files")
    p.add_argument("--out-dir", default="", help="Optional directory to save diagnostic overlay PNGs")
    p.add_argument("--out-json", default="", help="Optional JSON file path for metrics summary")
    args = p.parse_args(argv)

    gt = load_ros_map(Path(args.gt))
    results: List[Dict[str, Any]] = []
    out_dir = Path(args.out_dir) if args.out_dir else None

    for mpath in args.maps:
        run_map = load_ros_map(Path(mpath))
        ov = (out_dir / f"{run_map.name}_vs_{gt.name}.png") if out_dir is not None else None
        res = evaluate_map_against_gt(gt, run_map, overlay_path=ov)
        results.append(res)

    print(format_markdown_table(results))
    if args.out_json:
        jp = Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
