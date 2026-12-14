#!/usr/bin/env python3
"""Commit staged run logs (LiDAR, IMU, VLM, Explorer) into a timestamped archive ONLY on map save.

Staging directory (default /tmp/go2_active_run_logs) holds ephemeral JSONL streams during live mapping.
If a run is aborted without saving the map, nothing is persisted under logs/saved_runs/.
When ./scripts/save_go2_map.sh <map_name> runs, this script bundles the staged JSONL logs, snapshots
semantic_map.yaml / stations.yaml, and computes paper-ready metrics_summary.{json,md}.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

DEFAULT_STAGING_DIR = Path(os.environ.get("GO2_RUN_LOG_STAGING_DIR", "/tmp/go2_active_run_logs"))
STAGED_FILES = ("vlm_events.jsonl", "lidar_imu_metrics.jsonl", "explorer_events.jsonl", "explorer_states.log")


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append one compact timestamped JSON line to a staging file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if "timestamp_unix" not in record:
        record["timestamp_unix"] = round(time_now_unix(), 3)
    if "timestamp_iso" not in record:
        record["timestamp_iso"] = datetime.fromtimestamp(float(record["timestamp_unix"]), tz=timezone.utc).isoformat(timespec="milliseconds")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")


def time_now_unix() -> float:
    return datetime.now(tz=timezone.utc).timestamp()


def clear_staging_logs(staging_dir: Path = DEFAULT_STAGING_DIR) -> None:
    """Remove ephemeral JSONL logs from a previous unsaved run."""
    for name in STAGED_FILES:
        fp = staging_dir / name
        if fp.exists():
            try:
                fp.unlink()
            except OSError:
                pass


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def compute_run_metrics(
    vlm_rows: Sequence[Dict[str, Any]],
    lidar_imu_rows: Sequence[Dict[str, Any]],
    explorer_rows: Sequence[Dict[str, Any]],
    semantic_data: Optional[Dict[str, Any]] = None,
    map_name: str = "room",
) -> Dict[str, Any]:
    """Aggregate structured LiDAR, IMU, VLM, semantic map, and explorer KPIs from staged JSONL rows."""
    all_ts = [
        float(r["timestamp_unix"])
        for rows in (vlm_rows, lidar_imu_rows, explorer_rows)
        for r in rows
        if r.get("timestamp_unix") is not None
    ]
    start_ts = min(all_ts) if all_ts else None
    end_ts = max(all_ts) if all_ts else None
    duration_s = round(max(0.0, end_ts - start_ts), 2) if (start_ts is not None and end_ts is not None) else 0.0

    # 1. VLM metrics
    latencies = [float(r["latency_ms"]) for r in vlm_rows if r.get("latency_ms") is not None]
    action_counts = Counter(str(r.get("cognitive_action", "UNKNOWN")) for r in vlm_rows)
    room_counts = Counter(str(r.get("room_type", "unknown")) for r in vlm_rows)
    confirmed_counts: Counter[str] = Counter()
    total_rejected = 0
    floor_areas = []
    for r in vlm_rows:
        total_rejected += int(r.get("lidar_rejected", 0) or 0)
        if r.get("floor_path_area_frac") is not None and float(r["floor_path_area_frac"]) > 0:
            floor_areas.append(float(r["floor_path_area_frac"]))
        for obj in r.get("confirmed_objects") or []:
            lbl = str(obj.get("label", "unknown"))
            st = str(obj.get("state", "") or "")
            key = f"{lbl}[{st}]" if (lbl == "door" and st) else lbl
            confirmed_counts[key] += 1

    # 2. LiDAR + IMU + Trajectory metrics
    front_vals = []
    min_ranges = []
    tilts = []
    slip_events = 0
    total_dist_m = 0.0
    max_reach_m = 0.0
    start_xy = None
    prev_xy = None
    prev_ts = None
    for r in lidar_imu_rows:
        pose = r.get("pose") or {}
        ts = float(r["timestamp_unix"]) if r.get("timestamp_unix") is not None else None
        if "x" in pose and "y" in pose:
            xy = (float(pose["x"]), float(pose["y"]))
            if start_xy is None:
                start_xy = xy
            if prev_xy is not None:
                step = math.hypot(xy[0] - prev_xy[0], xy[1] - prev_xy[1])
                dt = max(1.0, (ts - prev_ts)) if (ts is not None and prev_ts is not None) else 1.0
                if step <= max(2.5, 2.5 * dt):  # Ignore sudden TF frame jump spikes
                    total_dist_m += step
            prev_xy = xy
            prev_ts = ts
            max_reach_m = max(max_reach_m, math.hypot(xy[0] - start_xy[0], xy[1] - start_xy[1]))
        imu = r.get("imu") or {}
        if imu.get("tilt_deg") is not None:
            tilts.append(float(imu["tilt_deg"]))
        if imu.get("slip_detected"):
            slip_events += 1
        lid = r.get("lidar") or {}
        if lid.get("min_range_m") is not None:
            min_ranges.append(float(lid["min_range_m"]))
        sec = lid.get("sectors_m") or {}
        if sec.get("front") is not None:
            front_vals.append(float(sec["front"]))

    # 3. Explorer metrics (including single-source deferred-door summary from door_lifecycle events)
    explorer_states = Counter(
        str(r.get("reason", "UNKNOWN"))
        for r in explorer_rows
        if r.get("event_type") not in ("door_lifecycle", "phase_transition")
    )
    door_records: Dict[Any, Dict[str, Any]] = {}
    phase_transitions: List[Dict[str, Any]] = []
    for r in explorer_rows:
        et = r.get("event_type")
        if et == "phase_transition":
            phase_transitions.append(
                {
                    "from_phase": r.get("from_phase"),
                    "to_phase": r.get("to_phase"),
                    "transition_reason": r.get("transition_reason"),
                    "queued_doors": r.get("queued_doors"),
                    "elapsed_sec": r.get("elapsed_sec"),
                }
            )
        elif et == "door_lifecycle":
            qid = r.get("queue_id")
            key = int(qid) if qid is not None else tuple(r.get("door_xy") or (0.0, 0.0))
            rec = door_records.setdefault(
                key,
                {
                    "reachable_at_queue": bool(r.get("reachable_at_queue", False)),
                    "final_stage": "queued",
                    "fail_reason": "",
                },
            )
            if r.get("stage") == "queued":
                rec["reachable_at_queue"] = bool(r.get("reachable_at_queue", rec["reachable_at_queue"]))
                rec["final_stage"] = "queued"
                rec["fail_reason"] = ""
            elif r.get("stage") in ("popped", "retry_queued", "safety_cooldown"):
                rec["final_stage"] = str(r.get("stage"))
            elif r.get("stage") == "entered":
                rec["final_stage"] = "entered"
                rec["fail_reason"] = ""
            elif r.get("stage") == "failed":
                rec["final_stage"] = "failed"
                rec["fail_reason"] = str(r.get("fail_reason") or "unknown")

    queued_total = len(door_records)
    reachable_total = sum(1 for rec in door_records.values() if rec["reachable_at_queue"])
    unreachable_total = queued_total - reachable_total
    entered_total = sum(1 for rec in door_records.values() if rec["final_stage"] == "entered")
    entered_reachable = sum(
        1 for rec in door_records.values() if rec["reachable_at_queue"] and rec["final_stage"] == "entered"
    )
    failed_total = sum(1 for rec in door_records.values() if rec["final_stage"] == "failed")
    remaining_total = queued_total - entered_total - failed_total
    failed_reasons = Counter(
        rec["fail_reason"] for rec in door_records.values() if rec["final_stage"] == "failed" and rec["fail_reason"]
    )
    unreachable_fraction = round(unreachable_total / queued_total, 4) if queued_total > 0 else 0.0
    reachable_entry_rate = round(entered_reachable / reachable_total, 4) if reachable_total > 0 else None
    deferred_doors_summary = {
        "queued_total": queued_total,
        "reachable_at_queue": reachable_total,
        "unreachable_at_queue": unreachable_total,
        "unreachable_fraction": unreachable_fraction,
        "unreachable_flagged": bool(queued_total > 0 and unreachable_fraction > 0.30),
        "entered": entered_total,
        "entered_reachable": entered_reachable,
        "reachable_entry_rate": reachable_entry_rate,
        "failed": failed_total,
        "failed_reasons": dict(failed_reasons),
        "remaining_queued": remaining_total,
    }

    # 4. Persistent semantic map summary
    sem = semantic_data or {}
    static_lms = sem.get("landmarks") or []
    temp_lms = sem.get("temporary_landmarks") or []
    hazards = sem.get("hazard_zones") or []
    pathways = sem.get("pathways") or []
    open_doors = sum(1 for lm in static_lms if str(lm.get("label", "")).lower() == "door" and str(lm.get("state", "")).lower() == "open")
    closed_doors = sum(1 for lm in static_lms if str(lm.get("label", "")).lower() == "door" and str(lm.get("state", "")).lower() != "open")

    return {
        "map_name": map_name,
        "saved_at_iso": datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
        "run_start_iso": datetime.fromtimestamp(start_ts, tz=timezone.utc).isoformat(timespec="seconds") if start_ts else None,
        "run_end_iso": datetime.fromtimestamp(end_ts, tz=timezone.utc).isoformat(timespec="seconds") if end_ts else None,
        "duration_sec": duration_s,
        "trajectory": {
            "samples": len(lidar_imu_rows),
            "total_distance_m": round(total_dist_m, 2),
            "max_reach_m": round(max_reach_m, 2),
            "avg_speed_mps": round(total_dist_m / duration_s, 3) if duration_s > 0 else 0.0,
        },
        "vlm": {
            "total_queries": len(vlm_rows),
            "latency_ms_mean": round(float(np.mean(latencies)), 1) if latencies else None,
            "latency_ms_median": round(float(np.median(latencies)), 1) if latencies else None,
            "latency_ms_p95": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
            "lidar_rejected_total": total_rejected,
            "floor_path_area_mean_pct": round(float(np.mean(floor_areas)) * 100.0, 1) if floor_areas else None,
            "confirmed_detections": dict(confirmed_counts),
            "cognitive_actions": dict(action_counts),
            "room_types": dict(room_counts),
        },
        "lidar_imu": {
            "front_clearance_min_m": round(min(front_vals), 3) if front_vals else None,
            "front_clearance_mean_m": round(float(np.mean(front_vals)), 3) if front_vals else None,
            "lidar_min_range_m": round(min(min_ranges), 3) if min_ranges else None,
            "imu_max_tilt_deg": round(max(tilts), 2) if tilts else None,
            "imu_slip_samples": slip_events,
        },
        "semantic_map": {
            "static_landmarks": len(static_lms),
            "temporary_landmarks": len(temp_lms),
            "open_doors": open_doors,
            "closed_doors": closed_doors,
            "hazard_zones": len(hazards),
            "pathways": len(pathways),
            "total_pathway_length_m": round(sum(float(p.get("length_m", 0.0) or 0.0) for p in pathways), 2),
        },
        "explorer": {
            "event_samples": len(explorer_rows),
            "state_counts": dict(explorer_states),
            "phase_transitions": phase_transitions,
            "deferred_doors": deferred_doors_summary,
        },
    }


def _format_summary_markdown(summary: Dict[str, Any]) -> str:
    t = summary["trajectory"]
    v = summary["vlm"]
    li = summary["lidar_imu"]
    sm = summary["semantic_map"]
    ex = summary["explorer"]
    lines = [
        f"# VERI-SOMA Saved Run Metrics — `{summary['map_name']}`",
        "",
        f"- **Saved At (UTC)**: `{summary['saved_at_iso']}`",
        f"- **Run Window (UTC)**: `{summary['run_start_iso']}` → `{summary['run_end_iso']}` (**{summary['duration_sec']:.1f} s**)",
        f"- **Trajectory**: distance `{t['total_distance_m']:.2f} m`, max reach `{t['max_reach_m']:.2f} m`, avg speed `{t['avg_speed_mps']:.3f} m/s` ({t['samples']} samples)",
        "",
        "## VLM Metrics",
        f"- **Queries**: `{v['total_queries']}` | **Latency (mean / p50 / p95)**: `{v['latency_ms_mean']} / {v['latency_ms_median']} / {v['latency_ms_p95']} ms`",
        f"- **LiDAR-Rejected Hallucinations**: `{v['lidar_rejected_total']}` | **Mean Floor Path Area**: `{v['floor_path_area_mean_pct']}%`",
        f"- **Confirmed Detections**: `{json.dumps(v['confirmed_detections'])}`",
        f"- **Cognitive Actions**: `{json.dumps(v['cognitive_actions'])}`",
        "",
        "## LiDAR & IMU Metrics",
        f"- **Front Clearance (min / mean)**: `{li['front_clearance_min_m']} m / {li['front_clearance_mean_m']} m` | **Global Min Range**: `{li['lidar_min_range_m']} m`",
        f"- **Max IMU Tilt**: `{li['imu_max_tilt_deg']} deg` | **Slip Samples**: `{li['imu_slip_samples']}`",
        "",
        "## Semantic Map Summary",
        f"- **Static Landmarks**: `{sm['static_landmarks']}` (Open Doors: `{sm['open_doors']}`, Closed Doors: `{sm['closed_doors']}`)",
        f"- **Temporary Landmarks**: `{sm['temporary_landmarks']}` | **Hazard Zones**: `{sm['hazard_zones']}`",
        f"- **Pathways**: `{sm['pathways']}` (Total Length: `{sm['total_pathway_length_m']} m`)",
        "",
        "## Autonomous Explorer Summary",
        f"- **Logged Samples**: `{ex['event_samples']}` | **State Counts**: `{json.dumps(ex['state_counts'])}`",
        f"- **Deferred Doors (GAP_EXPLOIT)**: `{json.dumps(ex.get('deferred_doors', {}))}`",
        "",
    ]
    return "\n".join(lines)


def finalize_saved_run_logs(
    map_name: str,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    out_root: Path = Path("logs/saved_runs"),
    semantic_yaml: Optional[Path] = None,
    stations_yaml: Optional[Path] = None,
    clear_staging: bool = True,
) -> Optional[Path]:
    """Archive staged JSONL run logs and metrics summary when a map is explicitly saved."""
    existing_staged = [staging_dir / name for name in STAGED_FILES if (staging_dir / name).exists()]
    if not existing_staged:
        return None

    stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (map_name or "room"))
    run_dir = out_root / f"{stamp}_{safe_name}"
    run_dir.mkdir(parents=True, exist_ok=True)

    for src in existing_staged:
        shutil.copy2(src, run_dir / src.name)

    sem_data: Optional[Dict[str, Any]] = None
    if semantic_yaml and semantic_yaml.exists():
        shutil.copy2(semantic_yaml, run_dir / semantic_yaml.name)
        try:
            sem_data = yaml.safe_load(semantic_yaml.read_text(encoding="utf-8"))
        except Exception:
            sem_data = None

    if stations_yaml and stations_yaml.exists():
        shutil.copy2(stations_yaml, run_dir / stations_yaml.name)

    vlm_rows = _read_jsonl(run_dir / "vlm_events.jsonl")
    lidar_imu_rows = _read_jsonl(run_dir / "lidar_imu_metrics.jsonl")
    explorer_rows = _read_jsonl(run_dir / "explorer_events.jsonl")

    summary = compute_run_metrics(vlm_rows, lidar_imu_rows, explorer_rows, semantic_data=sem_data, map_name=map_name)
    (run_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics_summary.md").write_text(_format_summary_markdown(summary), encoding="utf-8")

    if clear_staging:
        clear_staging_logs(staging_dir)

    return run_dir


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Archive staged LiDAR/IMU/VLM/Explorer run logs upon map save.")
    p.add_argument("--map-name", default="room", help="Saved map name used in timestamped run archive folder.")
    p.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR), help="Ephemeral staging directory.")
    p.add_argument("--out-root", default="logs/saved_runs", help="Permanent archive root for saved runs.")
    p.add_argument("--semantic-yaml", default="maps/semantic_map.yaml")
    p.add_argument("--stations-yaml", default="maps/stations.yaml")
    p.add_argument("--keep-staging", action="store_true", help="Do not clear staging files after archiving.")
    args = p.parse_args(argv)

    run_dir = finalize_saved_run_logs(
        map_name=args.map_name,
        staging_dir=Path(args.staging_dir),
        out_root=Path(args.out_root),
        semantic_yaml=Path(args.semantic_yaml) if args.semantic_yaml else None,
        stations_yaml=Path(args.stations_yaml) if args.stations_yaml else None,
        clear_staging=not args.keep_staging,
    )
    if run_dir is None:
        print(f"[run_logs] No staged run logs found in {args.staging_dir} (skipped).")
        return 0

    summary = json.loads((run_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    print(f"[run_logs] Archived timestamped LiDAR/IMU/VLM/Explorer logs & metrics to: {run_dir}")
    print(
        f"[run_logs] Summary: duration={summary['duration_sec']:.1f}s | dist={summary['trajectory']['total_distance_m']:.2f}m | "
        f"vlm_queries={summary['vlm']['total_queries']} (mean={summary['vlm']['latency_ms_mean']}ms, rejected={summary['vlm']['lidar_rejected_total']}) | "
        f"doors=(open={summary['semantic_map']['open_doors']}, closed={summary['semantic_map']['closed_doors']}) | "
        f"hazards={summary['semantic_map']['hazard_zones']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
