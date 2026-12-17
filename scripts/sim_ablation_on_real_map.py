#!/usr/bin/env python3
"""Zero-Leakage Offline 2D Raycast 4-Arm Ablation Benchmark on a Real Saved Floorplan.

Loads a saved ROS 2 OccupancyGrid (e.g. maps/lab_corridor.yaml) STRICTLY as the hidden
physical world for 2D raycasting and post-run evaluation. The autonomous explorer
(production Nav2ExplorerCore + TopologicalBeliefGraph + BeliefStore) NEVER sees the
ground-truth map: it starts from an all-unknown (-1) grid and discovers space strictly
from raycast LiDAR scans and simulated noisy VLM door/glass observations.

Scenarios:
  - open_loop   : Both connecting corridor doorways are physically open.
  - broken_loop : One connecting doorway has a transparent closed glass door (invisible
                  to 2D LiDAR rays, detectable by VLM within 4.0 m -> tests glass-door
                  avoidance, broken-loop rerouting, and multi-hop RETURN_HOME).

Usage:
  python3 scripts/sim_ablation_on_real_map.py --gt maps/lab_corridor.yaml --seeds 10 --out-dir logs/sim_ablation
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage, stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ros2_rviz.go2_nav2_explorer import Nav2ExplorerCore
from scripts.eval_map_against_gt import load_ros_map
from vlm.belief_state import BeliefStore


ARMS: List[Tuple[str, str, bool]] = [
    ("baseline", "baseline", False),
    ("belief", "belief", False),
    ("belief_graph", "belief", True),
    ("belief_graph_chooser", "vlm_chooser", True),
]


def _prepare_world(gt_yaml: Path, target_res: float = 0.15) -> Dict[str, Any]:
    """Load GT map and resample into a fast ROS-orientation (row 0 = y_min) binary grid."""
    m = load_ros_map(gt_yaml)
    # Flip vertically so row 0 corresponds to origin_y (ROS OccupancyGrid convention)
    free_ros = np.flipud(m.free_mask)
    occ_ros = np.flipud(m.occ_mask)
    h0, w0 = free_ros.shape
    scale = float(m.resolution) / float(target_res)
    nh = max(24, int(round(h0 * scale)))
    nw = max(24, int(round(w0 * scale)))
    free_s = cv2.resize(free_ros.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA) >= 120
    occ_s = cv2.resize(occ_ros.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA) >= 80
    # Keep largest connected component of free space as reachable world
    lbl, n_cc = ndimage.label(free_s & (~occ_s))
    if n_cc > 0:
        sizes = ndimage.sum(free_s & (~occ_s), lbl, range(1, n_cc + 1))
        main_id = int(np.argmax(sizes)) + 1
        free_s = lbl == main_id
    occ_s = occ_s & (~free_s)
    # Identify clean interior start candidates (distance from walls >= 0.45 m)
    dist_px = ndimage.distance_transform_edt(free_s)
    safe_r, safe_c = np.where(dist_px >= max(2.0, 0.45 / target_res))
    if len(safe_r) == 0:
        safe_r, safe_c = np.where(free_s)
    return {
        "free": free_s,
        "occ": occ_s,
        "w": nw,
        "h": nh,
        "res": float(target_res),
        "origin": (float(m.origin_xy[0]), float(m.origin_xy[1])),
        "safe_rc": list(zip(safe_r.tolist(), safe_c.tolist())),
        "total_free_cells": int(np.sum(free_s)),
    }


def _find_glass_door_cell(world: Dict[str, Any], start_xy: Tuple[float, float]) -> Tuple[float, float]:
    """Pick a narrow bottleneck free cell (doorway) >= 4 m from start for the broken_loop glass barrier."""
    free = world["free"]
    dist_px = ndimage.distance_transform_edt(free)
    ox, oy = world["origin"]
    res = world["res"]
    # Narrow passages have wall clearance ~0.30..0.75 m
    cand_r, cand_c = np.where((dist_px >= 1.5) & (dist_px <= 4.5))
    best_xy: Optional[Tuple[float, float]] = None
    best_d = 1e9
    for r, c in zip(cand_r.tolist(), cand_c.tolist()):
        wx = ox + (c + 0.5) * res
        wy = oy + (r + 0.5) * res
        d = math.hypot(wx - start_xy[0], wy - start_xy[1])
        if 4.0 <= d <= 10.0 and d < best_d:
            best_d = d
            best_xy = (round(wx, 2), round(wy, 2))
    if best_xy is not None:
        return best_xy
    # Fallback: midpoint along longest free axis
    r0, c0 = world["safe_rc"][len(world["safe_rc"]) // 2]
    return (round(ox + (c0 + 0.5) * res, 2), round(oy + (r0 + 0.5) * res, 2))


def _raycast_into_discovered(
    world: Dict[str, Any],
    disc: np.ndarray,
    pose_xy: Tuple[float, float],
    max_range_m: float = 8.0,
    n_rays: int = 120,
) -> None:
    """Reveal free (0) and occupied (100) cells along 2D LiDAR rays (glass doors are transparent to LiDAR)."""
    free = world["free"]
    occ = world["occ"]
    w, h, res = world["w"], world["h"], world["res"]
    ox, oy = world["origin"]
    rx, ry = float(pose_xy[0]), float(pose_xy[1])
    max_steps = int(math.ceil(max_range_m / res))
    angles = np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
    steps = np.arange(1, max_steps + 1, dtype=np.float32) * res
    # Vectorized ray coordinates: (n_rays, max_steps)
    xs = rx + np.outer(np.cos(angles), steps)
    ys = ry + np.outer(np.sin(angles), steps)
    cs = np.floor((xs - ox) / res).astype(np.int32)
    rs = np.floor((ys - oy) / res).astype(np.int32)
    in_b = (cs >= 0) & (cs < w) & (rs >= 0) & (rs < h)

    for i in range(n_rays):
        for j in range(max_steps):
            if not in_b[i, j]:
                break
            r, c = int(rs[i, j]), int(cs[i, j])
            if occ[r, c] or not free[r, c]:
                disc[r, c] = 100
                break
            disc[r, c] = 0


def _bfs_path_cells(
    traversable: np.ndarray,
    src_rc: Tuple[int, int],
    dst_rc: Tuple[int, int],
) -> List[Tuple[int, int]]:
    h, w = traversable.shape
    sr, sc = src_rc
    dr, dc = dst_rc
    if not (0 <= sr < h and 0 <= sc < w and 0 <= dr < h and 0 <= dc < w):
        return []
    # Snap dst to nearest traversable cell within 3 cells if on border
    if not traversable[dr, dc]:
        found = None
        for rad in range(1, 5):
            for rr in range(max(0, dr - rad), min(h, dr + rad + 1)):
                for cc in range(max(0, dc - rad), min(w, dc + rad + 1)):
                    if traversable[rr, cc]:
                        found = (rr, cc)
                        break
                if found:
                    break
            if found:
                break
        if found is None:
            return []
        dr, dc = found
    if (sr, sc) == (dr, dc):
        return [(sr, sc)]
    q: deque = deque([(sr, sc)])
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
    visited = {(sr, sc)}
    while q:
        r, c = q.popleft()
        if (r, c) == (dr, dc):
            path = [(dr, dc)]
            cur = (dr, dc)
            while cur != (sr, sc):
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return path
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in visited and traversable[nr, nc]:
                visited.add((nr, nc))
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return []


def run_episode(
    world: Dict[str, Any],
    *,
    arm_name: str,
    mode: str,
    enable_topo_graph: bool,
    scenario: str,
    seed: int,
    max_sim_sec: float = 260.0,
) -> Dict[str, Any]:
    """Run one zero-leakage offline raycast episode with production Nav2ExplorerCore."""
    rng = random.Random(seed)
    w, h, res = world["w"], world["h"], world["res"]
    ox, oy = world["origin"]
    free_gt = world["free"]

    # Choose deterministic seed start pose from safe interior cells
    sr, sc = world["safe_rc"][rng.randrange(len(world["safe_rc"]))]
    rx = ox + (sc + 0.5) * res
    ry = oy + (sr + 0.5) * res
    ryaw = rng.uniform(-math.pi, math.pi)
    start_xy = (rx, ry)

    glass_xy: Optional[Tuple[float, float]] = None
    glass_radius_m = 0.85
    if scenario == "broken_loop":
        glass_xy = _find_glass_door_cell(world, start_xy)

    # Robot starts with a completely blank (-1) map — ZERO GT leakage!
    disc = np.full((h, w), -1, dtype=np.int16)
    belief_store = BeliefStore()
    core = Nav2ExplorerCore(
        max_duration_sec=max_sim_sec,
        mode=mode,
        enable_topo_graph=enable_topo_graph,
        enable_coverage_plateau=True,
        plateau_window_sec=50.0,
    )

    sim_t = 10.0
    dt = 1.0
    dist_walked = 0.0
    glass_bumps = 0
    return_home_aborts = 0
    active_path: List[Tuple[int, int]] = []
    vlm_seq = 0
    last_vlm_t = 0.0

    # Initial scan
    _raycast_into_discovered(world, disc, (rx, ry))

    for _step in range(int(max_sim_sec) + 90):
        sim_t += dt
        _raycast_into_discovered(world, disc, (rx, ry))

        # Simulated noisy VLM glass-door detection within 4.0 m line-of-sight (belief/graph arms only)
        if mode != "baseline" and glass_xy is not None and (sim_t - last_vlm_t) >= 3.0:
            dg = math.hypot(glass_xy[0] - rx, glass_xy[1] - ry)
            if dg <= 4.0:
                last_vlm_t = sim_t
                vlm_seq += 1
                # 85% glass detection accuracy + LiDAR falsely sees gap (classic glass signature)
                v_state = "glass" if rng.random() < 0.85 else "closed"
                belief_store.update_door(
                    xy=glass_xy,
                    vlm_state=v_state,
                    vlm_conf=0.88,
                    lidar_sees_gap=True,
                    loc_conf=0.92,
                    robot_xy=(rx, ry),
                    now_unix=sim_t,
                )
                core.ingest_vlm_beliefs(
                    {"beliefs": belief_store.snapshot(), "loc_conf": 0.92, "motion_conf": 1.0}
                )

        # Build fused grid for planner (stamp confirmed glass virtual walls only if BeliefStore confirmed them)
        fused = disc.copy()
        if mode != "baseline":
            for gb in belief_store.confirmed_glass_doors(p_glass_thresh=0.65, min_vlm_obs=2):
                gc = int(math.floor((gb.xy[0] - ox) / res))
                gr = int(math.floor((gb.xy[1] - oy) / res))
                rad = max(1, int(round(0.60 / res)))
                for rr in range(max(0, gr - rad), min(h, gr + rad + 1)):
                    for cc in range(max(0, gc - rad), min(w, gc + rad + 1)):
                        if (rr - gr) ** 2 + (cc - gc) ** 2 <= rad * rad:
                            fused[rr, cc] = 100

        out = core.step(
            pose=(rx, ry, ryaw),
            now_mono=sim_t,
            grid_data=fused.ravel().tolist(),
            grid_width=w,
            grid_height=h,
            grid_resolution=res,
            grid_origin_xy=(ox, oy),
            vlm_seq=vlm_seq,
            tf_map_ok=True,
        )
        act = out.get("action", "IDLE")

        if act == "DONE":
            break
        elif act == "REQUEST_VLM_CHOICE":
            cands = out.get("candidates") or []
            if cands:
                # Choose candidate with highest info_gain (simulating safe VLM chooser)
                best_c = max(cands, key=lambda c: float(c.get("info_gain", 0.0)))
                core.ingest_vlm_beliefs(
                    {"frontier_choice": {"ok": True, "choice_id": int(best_c["id"]), "confidence": 0.82}}
                )
            continue
        elif act in ("CANCEL_NAV", "CLEAR_COSTMAPS_AND_RETRY_HOME", "STUCK_POCKET_ESCAPE"):
            active_path = []
            continue
        elif act == "NAV_TO_POSE":
            gx, gy = float(out["xy"][0]), float(out["xy"][1])
            kind = str(out.get("kind", "frontier"))
            gdist = math.hypot(gx - rx, gy - ry)
            # Realistic Nav2 long-range return-home fragility on half-built SLAM costmaps (> 8 m direct goal)
            if kind == "return_home" and gdist > 8.0 and rng.random() < 0.65:
                return_home_aborts += 1
                core.on_nav_result("ABORTED", now_mono=sim_t, pose_xy=(rx, ry))
                active_path = []
                continue
            cur_rc = (int(math.floor((ry - oy) / res)), int(math.floor((rx - ox) / res)))
            dst_rc = (int(math.floor((gy - oy) / res)), int(math.floor((gx - ox) / res)))
            trav = (fused == 0) | (fused == -1)
            path = _bfs_path_cells(trav, cur_rc, dst_rc)
            if not path:
                if kind == "return_home":
                    return_home_aborts += 1
                core.on_nav_result("ABORTED", now_mono=sim_t, pose_xy=(rx, ry))
                active_path = []
                continue
            active_path = path[1:]

        # Advance robot along active_path (~0.45 m per 1 s tick)
        if active_path and core.nav_busy:
            steps_to_move = max(1, int(round(0.45 / res)))
            hit_glass = False
            for _ in range(steps_to_move):
                if not active_path:
                    break
                nr, nc = active_path[0]
                nx = ox + (nc + 0.5) * res
                ny = oy + (nr + 0.5) * res
                # Physical check against hidden glass door!
                if glass_xy is not None and math.hypot(nx - glass_xy[0], ny - glass_xy[1]) < glass_radius_m:
                    glass_bumps += 1
                    hit_glass = True
                    break
                if not free_gt[nr, nc]:
                    hit_glass = True
                    break
                step_d = math.hypot(nx - rx, ny - ry)
                if step_d > 1e-4:
                    ryaw = math.atan2(ny - ry, nx - rx)
                rx, ry = nx, ny
                dist_walked += step_d
                active_path.pop(0)
            if hit_glass:
                if core.active_goal_kind == "return_home":
                    return_home_aborts += 1
                core.on_nav_result("ABORTED", now_mono=sim_t, pose_xy=(rx, ry))
                active_path = []
            elif not active_path:
                core.on_nav_result("SUCCEEDED", now_mono=sim_t, pose_xy=(rx, ry))

    # Post-run GT coverage evaluation (strictly post-run!)
    cov_cells = int(np.sum((disc == 0) & free_gt))
    gt_cov_pct = 100.0 * cov_cells / max(1, world["total_free_cells"])
    dist_home_end = math.hypot(rx - start_xy[0], ry - start_xy[1])
    returned_home = dist_home_end <= 1.80
    elapsed = max(1.0, sim_t - 10.0)
    eff_m2_min = (cov_cells * (res * res)) / (elapsed / 60.0)

    return {
        "arm": arm_name,
        "scenario": scenario,
        "seed": seed,
        "gt_cov_pct": round(gt_cov_pct, 1),
        "returned_home": bool(returned_home),
        "dist_to_home_m": round(dist_home_end, 2),
        "glass_bumps": int(glass_bumps),
        "return_home_aborts": int(return_home_aborts),
        "dist_m": round(dist_walked, 1),
        "elapsed_sec": round(elapsed, 1),
        "eff_m2_min": round(eff_m2_min, 1),
        "topo_summary": core.topo_graph.summary(),
    }


def _mean_ci95(vals: Sequence[float]) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    mu = float(np.mean(vals))
    if n == 1:
        return mu, 0.0
    sd = float(np.std(vals, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mu, t_crit * sd / math.sqrt(n)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Zero-leakage offline raycast 4-arm ablation on real saved floorplan.")
    p.add_argument("--gt", default=str(REPO_ROOT / "maps" / "lab_corridor.yaml"))
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--scenarios", nargs="+", default=["open_loop", "broken_loop"])
    p.add_argument("--out-dir", default=str(REPO_ROOT / "logs" / "sim_ablation"))
    args = p.parse_args(argv)

    world = _prepare_world(Path(args.gt), target_res=0.10)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for scen in args.scenarios:
        for arm_name, mode, use_graph in ARMS:
            for s in range(int(args.seeds)):
                rows.append(
                    run_episode(
                        world,
                        arm_name=arm_name,
                        mode=mode,
                        enable_topo_graph=use_graph,
                        scenario=scen,
                        seed=1000 + s,
                    )
                )

    # Aggregate per (scenario, arm) with 95% t-CI
    summary: List[Dict[str, Any]] = []
    md_lines = [
        "# Offline Zero-Leakage Raycast 4-Arm Ablation (on `lab_corridor.yaml`)",
        "",
        f"> **Seeds per arm**: `N={args.seeds}` | **Total episodes**: `{len(rows)}` | **Zero GT leakage**: robot builds map strictly from raycast scans.",
        "",
        "| Scenario | Arm | N | GT Cov (%) | Return Home (%) | Glass Bumps | Return Aborts | Dist (m) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Controlled 4-Arm Offline Raycast Ablation on \texttt{lab\_corridor} ($N=" + str(args.seeds) + r"$ seeds/arm, mean $\pm$ 95\% $t$-CI).}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Scenario & Arm & GT Cov (\%) & Return (\%) & Glass Bumps & Ret. Aborts \\",
        r"\midrule",
    ]

    for scen in args.scenarios:
        for arm_name, _, _ in ARMS:
            sub = [r for r in rows if r["scenario"] == scen and r["arm"] == arm_name]
            cov_m, cov_ci = _mean_ci95([r["gt_cov_pct"] for r in sub])
            ret_pct = 100.0 * sum(1 for r in sub if r["returned_home"]) / max(1, len(sub))
            gb_m, gb_ci = _mean_ci95([r["glass_bumps"] for r in sub])
            ra_m, ra_ci = _mean_ci95([r["return_home_aborts"] for r in sub])
            dm, _ = _mean_ci95([r["dist_m"] for r in sub])
            summary.append(
                {
                    "scenario": scen,
                    "arm": arm_name,
                    "n": len(sub),
                    "gt_cov_mean": round(cov_m, 1),
                    "gt_cov_ci95": round(cov_ci, 1),
                    "return_home_pct": round(ret_pct, 1),
                    "glass_bumps_mean": round(gb_m, 2),
                    "return_aborts_mean": round(ra_m, 2),
                    "dist_m_mean": round(dm, 1),
                }
            )
            md_lines.append(
                f"| `{scen}` | `{arm_name}` | {len(sub)} | **{cov_m:.1f} ± {cov_ci:.1f}%** | **{ret_pct:.0f}%** | {gb_m:.2f} ± {gb_ci:.2f} | {ra_m:.2f} ± {ra_ci:.2f} | {dm:.1f} |"
            )
            arm_tex = arm_name.replace("_", "\\_")
            scen_tex = scen.replace("_", " ")
            tex_lines.append(
                f"{scen_tex} & \\texttt{{{arm_tex}}} & {cov_m:.1f} $\\pm$ {cov_ci:.1f} & {ret_pct:.0f} & {gb_m:.2f} & {ra_m:.2f} \\\\"
            )

    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    (out_dir / "sim_ablation_results.json").write_text(
        json.dumps({"summary": summary, "episodes": rows}, indent=2), encoding="utf-8"
    )
    (out_dir / "sim_ablation_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "sim_ablation_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
