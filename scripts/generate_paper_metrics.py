#!/usr/bin/env python3
"""All-in-One Paper Metrics, LaTeX Tables, & Publication Figures Generator for VERI-SOMA.

Collects all offline GT map-generation metrics (against maps/lab_corridor.yaml), archived run
telemetry (logs/saved_runs/*), per-mode small-n 95% confidence intervals, ready-to-paste LaTeX
tables, and high-DPI PNG + vector PDF figures into ONE output folder (default: logs/paper_metrics/).

Usage (single-line):
  python3 scripts/generate_paper_metrics.py --gt maps/lab_corridor.yaml --runs test_baseline2 test_belief eval_baseline eval_belief eval_chooser --out-dir logs/paper_metrics
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Ensure matplotlib never fails on read-only ~/.config
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_veri_soma")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_map_against_gt import evaluate_map_against_gt, load_ros_map


def infer_mode_from_name(run_name: str) -> str:
    low = run_name.lower()
    if "graph" in low and "chooser" in low:
        return "belief_graph_chooser"
    if "graph" in low:
        return "belief_graph"
    if "chooser" in low:
        return "vlm_chooser"
    if "belief" in low:
        return "belief"
    if "baseline" in low:
        return "baseline"
    return "other"


def find_latest_saved_run_dir(saved_runs_root: Path, run_name: str) -> Optional[Path]:
    """Find the most recent logs/saved_runs/<timestamp>_<run_name> directory."""
    if not saved_runs_root.exists():
        return None
    matches = sorted(
        [p for p in saved_runs_root.iterdir() if p.is_dir() and p.name.endswith(f"_{run_name}")],
        key=lambda p: p.name,
        reverse=True,
    )
    return matches[0] if matches else None


def parse_explorer_states_log(log_path: Path) -> Dict[str, Any]:
    """Extract coverage-vs-time curve, return_reason, dist_to_home, and completed_cleanly."""
    cov_curve: List[Tuple[float, float]] = []
    done_info: Dict[str, Any] = {
        "completed_cleanly": None,
        "dist_to_home_m": None,
        "done_reason": "",
    }
    if not log_path.exists():
        return {"cov_curve": cov_curve, **done_info}

    re_nav = re.compile(r"\[NAV2\]\s+\+(\d+):(\d+).*?cov=([0-9.]+)m2")
    re_done = re.compile(r"\[DONE\]\s+Autonomous mapping finished:\s*([^|]+)")
    re_clean = re.compile(r"completed_cleanly=(True|False)")
    re_dist = re.compile(r"dist_to_home=([0-9.]+)m")

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re_nav.search(line)
        if m:
            t_sec = int(m.group(1)) * 60.0 + int(m.group(2))
            cov_m2 = float(m.group(3))
            cov_curve.append((t_sec, cov_m2))
        if "[DONE]" in line:
            md = re_done.search(line)
            if md:
                done_info["done_reason"] = md.group(1).strip()
            mc = re_clean.search(line)
            if mc:
                done_info["completed_cleanly"] = (mc.group(1) == "True")
            mh = re_dist.search(line)
            if mh:
                done_info["dist_to_home_m"] = float(mh.group(1))

    return {"cov_curve": cov_curve, **done_info}


def parse_trajectory_curve(lidar_jsonl: Path) -> List[Tuple[float, float]]:
    """Extract (elapsed_sec, cumulative_distance_m) curve from lidar_imu_metrics.jsonl."""
    if not lidar_jsonl.exists():
        return []
    pts: List[Tuple[float, float]] = []
    t0: Optional[float] = None
    prev_xy: Optional[Tuple[float, float]] = None
    cum_d = 0.0
    for line in lidar_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            ts = float(rec.get("ts_unix", rec.get("timestamp", 0.0)) or 0.0)
            pose = rec.get("pose") or rec.get("pose_map") or {}
            x = pose.get("x")
            y = pose.get("y")
            if x is None or y is None or ts <= 0.0:
                continue
            xf, yf = float(x), float(y)
            if t0 is None:
                t0 = ts
                prev_xy = (xf, yf)
                pts.append((0.0, 0.0))
                continue
            step = math.hypot(xf - prev_xy[0], yf - prev_xy[1])
            if step < 2.5:  # ignore TF jump glitches
                cum_d += step
            prev_xy = (xf, yf)
            pts.append((round(ts - t0, 1), round(cum_d, 2)))
        except Exception:
            continue
    return pts


def compute_mean_ci95(values: Sequence[float]) -> Dict[str, Any]:
    """Compute mean, SD, and 95% t-confidence interval (or None CI if n < 2)."""
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_half": None}
    mean = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": round(mean, 2), "sd": 0.0, "ci95_half": None}
    sd = float(np.std(arr, ddof=1))
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    ci_half = t_crit * sd / math.sqrt(n)
    return {"n": n, "mean": round(mean, 2), "sd": round(sd, 2), "ci95_half": round(ci_half, 2)}


def _fmt_ci(stat: Dict[str, Any], suffix: str = "") -> str:
    if stat["mean"] is None:
        return "n/a"
    if stat["ci95_half"] is None:
        return f"{stat['mean']:.1f}{suffix}"
    return f"{stat['mean']:.1f} ± {stat['ci95_half']:.1f}{suffix}"


def _fmt_ci_tex(stat: Dict[str, Any]) -> str:
    if stat["mean"] is None:
        return "--"
    if stat["ci95_half"] is None:
        return f"{stat['mean']:.1f}"
    return f"{stat['mean']:.1f} $\\pm$ {stat['ci95_half']:.1f}"


def generate_figures(
    records: Sequence[Dict[str, Any]],
    overlay_paths: Dict[str, Path],
    out_dir: Path,
) -> List[str]:
    """Generate publication-quality PNG + PDF figures inside out_dir."""
    saved_figs: List[str] = []
    if not records:
        return saved_figs

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 180,
        }
    )

    # ---- Figure 1: Side-by-side GT Overlays Grid ----
    valid_ovs = [(r["run_name"], overlay_paths[r["run_name"]], r) for r in records if r["run_name"] in overlay_paths and overlay_paths[r["run_name"]].exists()]
    if valid_ovs:
        n_ov = len(valid_ovs)
        cols = min(3, n_ov)
        rows = int(math.ceil(n_ov / float(cols)))
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.1 * rows), squeeze=False)
        for idx, (rname, ov_p, r) in enumerate(valid_ovs):
            ax = axes[idx // cols][idx % cols]
            img = np.asarray(Image.open(ov_p))
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(
                f"{rname} ({r['mode']})\nCov={r['gt_coverage_pct']:.1f}% | F1@25cm={r['wall_f1_25cm_pct']:.1f}% | "
                f"Chamfer={r['chamfer_median_cm']:.1f}cm | Loop={'YES' if r['loop_closed'] else 'NO'}",
                fontsize=9.5,
            )
        for idx in range(n_ov, rows * cols):
            axes[idx // cols][idx % cols].axis("off")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fp = out_dir / f"fig1_gt_overlays_grid.{ext}"
            fig.savefig(fp, bbox_inches="tight")
            saved_figs.append(fp.name)
        plt.close(fig)

    # ---- Figure 2: Exploration Progress (Distance & Coverage vs. Time) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    has_cov = False
    has_traj = False
    for r in records:
        lbl = f"{r['run_name']} ({r['mode']})"
        tcurve = r.get("_traj_curve") or []
        if tcurve:
            has_traj = True
            ax1.plot([p[0] for p in tcurve], [p[1] for p in tcurve], linewidth=2.0, label=lbl)
        ccurve = r.get("_cov_curve") or []
        if ccurve:
            has_cov = True
            ax2.plot([p[0] for p in ccurve], [p[1] for p in ccurve], linewidth=2.0, label=lbl)
    ax1.set_title("Cumulative Distance Traveled vs. Time")
    ax1.set_xlabel("Elapsed Time (s)")
    ax1.set_ylabel("Distance Traveled (m)")
    ax1.grid(True, alpha=0.3)
    if has_traj:
        ax1.legend(loc="best")

    ax2.set_title("Mapped Free Area vs. Time (Live Explorer Telemetry)")
    ax2.set_xlabel("Elapsed Time (s)")
    ax2.set_ylabel("Known Free Area (m²)")
    ax2.grid(True, alpha=0.3)
    if has_cov:
        ax2.legend(loc="best")
    else:
        ax2.text(0.5, 0.5, "No explorer_states.log cov= telemetry\nin selected runs", ha="center", va="center", transform=ax2.transAxes)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fp = out_dir / f"fig2_exploration_vs_time.{ext}"
        fig.savefig(fp, bbox_inches="tight")
        saved_figs.append(fp.name)
    plt.close(fig)

    # ---- Figure 3: Map Quality & Efficiency Comparison Bars ----
    names = [r["run_name"] for r in records]
    x = np.arange(len(names))
    mode_colors = {
        "baseline": "#2563eb",
        "belief": "#16a34a",
        "belief_graph": "#7c3aed",
        "belief_graph_chooser": "#dc2626",
        "vlm_chooser": "#d97706",
        "other": "#64748b",
    }
    colors = [mode_colors.get(r["mode"], "#64748b") for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    panels = [
        (axes[0, 0], [r["gt_coverage_pct"] for r in records], "GT Free-Space Coverage (%)", "%", (0, 105)),
        (axes[0, 1], [r["wall_f1_25cm_pct"] for r in records], "Wall Geometric F1 @ 25 cm (%)", "%", (0, 105)),
        (axes[1, 0], [r["chamfer_median_cm"] for r in records], "Median Wall Chamfer Drift (cm, lower is better)", "cm", None),
        (axes[1, 1], [r["cov_rate_m2_per_min"] or 0.0 for r in records], "Mapping Efficiency (GT m² / min)", "m²/min", None),
    ]
    for ax, vals, title, ylabel, ylim in panels:
        bars = ax.bar(x, vals, color=colors, edgecolor="#1e293b", linewidth=0.7)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.grid(True, axis="y", alpha=0.3)
        if ylim:
            ax.set_ylim(*ylim)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height(), f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fp = out_dir / f"fig3_ablation_metrics.{ext}"
        fig.savefig(fp, bbox_inches="tight")
        saved_figs.append(fp.name)
    plt.close(fig)

    # ---- Figure 4: Onboard VLM Latency & Hardware Safety Telemetry ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    vlm_mean = [r["vlm_latency_mean_ms"] or 0.0 for r in records]
    vlm_p95 = [r["vlm_latency_p95_ms"] or 0.0 for r in records]
    w = 0.36
    ax1.bar(x - w / 2, vlm_mean, width=w, label="Mean Latency (ms)", color="#0284c7")
    ax1.bar(x + w / 2, vlm_p95, width=w, label="P95 Latency (ms)", color="#7c3aed")
    ax1.set_title("Onboard Jetson Orin NX Qwen3-VL-2B Latency")
    ax1.set_ylabel("Inference Latency (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="best")

    tilt_max = [r["imu_max_tilt_deg"] or 0.0 for r in records]
    min_clr = [r["lidar_min_range_m"] or 0.0 for r in records]
    ax2_t = ax2.twinx()
    b1 = ax2.bar(x - w / 2, tilt_max, width=w, label="Max IMU Tilt (deg)", color="#ea580c")
    ax2.axhline(15.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Hard Tilt Limit (15°)")
    b2 = ax2_t.bar(x + w / 2, min_clr, width=w, label="Min LiDAR Range (m)", color="#0d9488")
    ax2.set_title("Physical Safety Margins (Tilt & LiDAR Clearance)")
    ax2.set_ylabel("Max IMU Tilt (deg)")
    ax2_t.set_ylabel("Min LiDAR Clearance (m)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.grid(True, axis="y", alpha=0.3)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fp = out_dir / f"fig4_vlm_latency_safety.{ext}"
        fig.savefig(fp, bbox_inches="tight")
        saved_figs.append(fp.name)
    plt.close(fig)

    return saved_figs


def build_mode_aggregates(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_mode[r["mode"]].append(r)

    agg: Dict[str, Dict[str, Any]] = {}
    for mode, grp in by_mode.items():
        agg[mode] = {
            "n_runs": len(grp),
            "runs": [r["run_name"] for r in grp],
            "gt_coverage_pct": compute_mean_ci95([r["gt_coverage_pct"] for r in grp]),
            "free_iou_pct": compute_mean_ci95([r["free_iou_pct"] for r in grp]),
            "wall_f1_15cm_pct": compute_mean_ci95([r["wall_f1_15cm_pct"] for r in grp]),
            "wall_f1_25cm_pct": compute_mean_ci95([r["wall_f1_25cm_pct"] for r in grp]),
            "chamfer_median_cm": compute_mean_ci95([r["chamfer_median_cm"] for r in grp]),
            "chamfer_mean_cm": compute_mean_ci95([r["chamfer_mean_cm"] for r in grp]),
            "duration_sec": compute_mean_ci95([r["duration_sec"] for r in grp if r["duration_sec"] is not None]),
            "distance_m": compute_mean_ci95([r["distance_m"] for r in grp if r["distance_m"] is not None]),
            "cov_rate_m2_per_min": compute_mean_ci95([r["cov_rate_m2_per_min"] for r in grp if r["cov_rate_m2_per_min"] is not None]),
            "vlm_latency_mean_ms": compute_mean_ci95([r["vlm_latency_mean_ms"] for r in grp if r["vlm_latency_mean_ms"] is not None]),
            "loops_closed": sum(1 for r in grp if r["loop_closed"]),
        }
    return agg


def write_markdown_and_latex(
    records: Sequence[Dict[str, Any]],
    mode_agg: Dict[str, Dict[str, Any]],
    saved_figs: Sequence[str],
    out_dir: Path,
) -> None:
    # ---- Markdown Summary ----
    md: List[str] = [
        "# VERI-SOMA Paper Metrics & Ablation Summary",
        "",
        "## 1. Per-Run Quantitative Results (Aligned to Ground-Truth Map)",
        "",
        "| Run | Mode | GT Cov (%) | Free IoU (%) | Wall F1 @15/25cm (%) | Chamfer med/mean (cm) | Loop | Time (s) | Dist (m) | Efficiency (m²/min) | VLM Mean/P95 (ms) | Max Tilt (°) |",
        "|---|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        t_txt = f"{r['duration_sec']:.1f}" if r["duration_sec"] is not None else "--"
        d_txt = f"{r['distance_m']:.1f}" if r["distance_m"] is not None else "--"
        e_txt = f"{r['cov_rate_m2_per_min']:.1f}" if r["cov_rate_m2_per_min"] is not None else "--"
        v_txt = (
            f"{r['vlm_latency_mean_ms']:.0f}/{r['vlm_latency_p95_ms']:.0f}"
            if r["vlm_latency_mean_ms"] is not None and r["vlm_latency_p95_ms"] is not None
            else "--"
        )
        tl_txt = f"{r['imu_max_tilt_deg']:.1f}" if r["imu_max_tilt_deg"] is not None else "--"
        md.append(
            f"| `{r['run_name']}` | `{r['mode']}` | **{r['gt_coverage_pct']:.1f}%** | {r['free_iou_pct']:.1f}% "
            f"| {r['wall_f1_15cm_pct']:.1f} / **{r['wall_f1_25cm_pct']:.1f}** "
            f"| {r['chamfer_median_cm']:.1f} / {r['chamfer_mean_cm']:.1f} "
            f"| {'YES' if r['loop_closed'] else 'NO'} | {t_txt} | {d_txt} | {e_txt} | {v_txt} | {tl_txt} |"
        )

    md += [
        "",
        "## 2. Grouped Per-Mode Ablation (Mean ± 95% t-CI)",
        "",
        "| Mode | N | GT Cov (%) | Wall F1 @25cm (%) | Chamfer med (cm) | Loop Closed | Time (s) | Efficiency (m²/min) |",
        "|---|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for mode in ("baseline", "belief", "belief_graph", "belief_graph_chooser", "vlm_chooser", "other"):
        if mode not in mode_agg:
            continue
        a = mode_agg[mode]
        md.append(
            f"| `{mode}` | {a['n_runs']} | {_fmt_ci(a['gt_coverage_pct'], '%')} "
            f"| {_fmt_ci(a['wall_f1_25cm_pct'], '%')} | {_fmt_ci(a['chamfer_median_cm'])} "
            f"| {a['loops_closed']}/{a['n_runs']} | {_fmt_ci(a['duration_sec'])} | {_fmt_ci(a['cov_rate_m2_per_min'])} |"
        )

    md += ["", "## 3. Generated Figures", ""]
    for fn in saved_figs:
        md.append(f"- `{fn}`")

    (out_dir / "metrics_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- LaTeX Tables ----
    tex: List[str] = [
        "% Auto-generated by scripts/generate_paper_metrics.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Real-World Autonomous Mapping Performance Aligned Against Ground Truth (\\texttt{lab\\_corridor}).}",
        "\\label{tab:real_world_ablation}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Run (Mode) & GT Cov. (\\%) & Free IoU (\\%) & Wall F1@25cm (\\%) & Chamfer med/mean (cm) & Loop & Time (s) & Dist. (m) \\\\",
        "\\midrule",
    ]
    for r in records:
        r_esc = r["run_name"].replace("_", "\\_")
        m_esc = r["mode"].replace("_", "\\_")
        t_txt = f"{r['duration_sec']:.1f}" if r["duration_sec"] is not None else "--"
        d_txt = f"{r['distance_m']:.1f}" if r["distance_m"] is not None else "--"
        tex.append(
            f"\\texttt{{{r_esc}}} ({m_esc}) & {r['gt_coverage_pct']:.1f} & {r['free_iou_pct']:.1f} & "
            f"{r['wall_f1_25cm_pct']:.1f} & {r['chamfer_median_cm']:.1f} / {r['chamfer_mean_cm']:.1f} & "
            f"{'Yes' if r['loop_closed'] else 'No'} & {t_txt} & {d_txt} \\\\"
        )
    tex += [
        "\\midrule",
        "\\multicolumn{8}{l}{\\textbf{Grouped Per-Mode Summary (Mean $\\pm$ 95\\% $t$-CI)}} \\\\",
    ]
    for mode in ("baseline", "belief", "belief_graph", "belief_graph_chooser", "vlm_chooser", "other"):
        if mode not in mode_agg:
            continue
        a = mode_agg[mode]
        m_esc = mode.replace("_", "\\_")
        tex.append(
            f"\\textbf{{{m_esc}}} ($n={a['n_runs']}$) & {_fmt_ci_tex(a['gt_coverage_pct'])} & "
            f"{_fmt_ci_tex(a['free_iou_pct'])} & {_fmt_ci_tex(a['wall_f1_25cm_pct'])} & "
            f"{_fmt_ci_tex(a['chamfer_median_cm'])} / {_fmt_ci_tex(a['chamfer_mean_cm'])} & "
            f"{a['loops_closed']}/{a['n_runs']} & {_fmt_ci_tex(a['duration_sec'])} & {_fmt_ci_tex(a['distance_m'])} \\\\"
        )
    tex += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
        "",
    ]
    (out_dir / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Generate all VERI-SOMA paper metrics, LaTeX tables, and figures in one folder.")
    p.add_argument("--gt", default=str(REPO_ROOT / "maps" / "lab_corridor.yaml"), help="Ground-truth map .yaml")
    p.add_argument("--maps-dir", default=str(REPO_ROOT / "maps"), help="Directory containing saved run .yaml/.pgm maps")
    p.add_argument("--saved-runs-dir", default=str(REPO_ROOT / "logs" / "saved_runs"), help="Directory containing archived run logs")
    p.add_argument("--runs", nargs="*", default=None, help="Run names (map stems) to evaluate; defaults to all eval_* and test_* maps with archives")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "logs" / "paper_metrics"), help="Single output directory for all metrics, tables, and figures")
    args = p.parse_args(argv)

    gt_path = Path(args.gt)
    maps_dir = Path(args.maps_dir)
    saved_runs_dir = Path(args.saved_runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.runs:
        run_names = list(args.runs)
    else:
        # Auto-discover maps with matching saved_runs archives (excluding GT & *_fused)
        run_names = []
        for yp in sorted(maps_dir.glob("*.yaml")):
            stem = yp.stem
            if stem == gt_path.stem or stem.endswith("_fused") or stem in ("semantic_map", "stations", "explore_targets"):
                continue
            if not yp.with_suffix(".pgm").exists():
                continue
            if find_latest_saved_run_dir(saved_runs_dir, stem) is not None:
                run_names.append(stem)

    if not run_names:
        print("No matching run maps found to evaluate.", file=sys.stderr)
        return 1

    gt = load_ros_map(gt_path)
    records: List[Dict[str, Any]] = []
    overlay_paths: Dict[str, Path] = {}

    for rname in run_names:
        map_yaml = maps_dir / f"{rname}.yaml"
        if not map_yaml.exists():
            print(f"[WARN] Missing map {map_yaml}, skipping.", file=sys.stderr)
            continue
        run_map = load_ros_map(map_yaml)
        ov_path = out_dir / f"overlay_{rname}_vs_{gt.name}.png"
        gt_res = evaluate_map_against_gt(gt, run_map, overlay_path=ov_path)
        overlay_paths[rname] = ov_path

        # Join with latest archived logs/saved_runs/*_<rname>
        run_dir = find_latest_saved_run_dir(saved_runs_dir, rname)
        ms: Dict[str, Any] = {}
        exp_info: Dict[str, Any] = {"cov_curve": [], "completed_cleanly": None, "dist_to_home_m": None, "done_reason": ""}
        traj_curve: List[Tuple[float, float]] = []
        if run_dir is not None:
            ms_path = run_dir / "metrics_summary.json"
            if ms_path.exists():
                ms = json.loads(ms_path.read_text(encoding="utf-8"))
            exp_info = parse_explorer_states_log(run_dir / "explorer_states.log")
            traj_curve = parse_trajectory_curve(run_dir / "lidar_imu_metrics.jsonl")

        dur = ms.get("duration_sec")
        traj = ms.get("trajectory") or {}
        vlm = ms.get("vlm") or {}
        li = ms.get("lidar_imu") or {}
        sem = ms.get("semantic_map") or {}
        dist_m = traj.get("total_distance_m")
        covered_gt_m2 = gt_res["gt_free_m2"] * (gt_res["gt_coverage_pct"] / 100.0)
        cov_rate = round(covered_gt_m2 / (float(dur) / 60.0), 2) if (dur and float(dur) > 1.0) else None

        rec: Dict[str, Any] = {
            "run_name": rname,
            "mode": infer_mode_from_name(rname),
            "archive_dir": str(run_dir) if run_dir else "",
            **gt_res,
            "duration_sec": round(float(dur), 1) if dur is not None else None,
            "distance_m": round(float(dist_m), 2) if dist_m is not None else None,
            "avg_speed_mps": traj.get("avg_speed_mps"),
            "cov_rate_m2_per_min": cov_rate,
            "vlm_queries": vlm.get("total_queries"),
            "vlm_latency_mean_ms": vlm.get("latency_ms_mean"),
            "vlm_latency_median_ms": vlm.get("latency_ms_median"),
            "vlm_latency_p95_ms": vlm.get("latency_ms_p95"),
            "vlm_lidar_rejected": vlm.get("lidar_rejected_total"),
            "imu_max_tilt_deg": li.get("imu_max_tilt_deg"),
            "imu_slip_samples": li.get("imu_slip_samples"),
            "lidar_min_range_m": li.get("lidar_min_range_m"),
            "static_landmarks": sem.get("static_landmarks"),
            "open_doors": sem.get("open_doors"),
            "closed_doors": sem.get("closed_doors"),
            "hazard_zones": sem.get("hazard_zones"),
            "completed_cleanly": exp_info["completed_cleanly"],
            "dist_to_home_m": exp_info["dist_to_home_m"],
            "done_reason": exp_info["done_reason"],
            "_cov_curve": exp_info["cov_curve"],
            "_traj_curve": traj_curve,
        }
        records.append(rec)

    mode_agg = build_mode_aggregates(records)
    saved_figs = generate_figures(records, overlay_paths, out_dir)
    write_markdown_and_latex(records, mode_agg, saved_figs, out_dir)

    # Strip internal plotting arrays before saving clean JSON
    clean_records = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    (out_dir / "all_metrics.json").write_text(
        json.dumps({"gt_map": str(gt_path), "runs": clean_records, "by_mode": mode_agg, "figures": saved_figs}, indent=2),
        encoding="utf-8",
    )

    print((out_dir / "metrics_summary.md").read_text(encoding="utf-8"))
    print(f"All metrics, LaTeX tables, and figures written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
