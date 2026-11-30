"""Episode dataset loader and synthetic Go2 benchmark scenario generator for SOMA-Fuse training & ablations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from scripts.go2_soma_recorder import annotate_future_horizon_labels
from vlm.cogfuse_model import SEQ_LEN, build_context_vec, build_somatic_geo_step, pad_or_trim_sequence
from vlm.sensor_context import GeoStatus, IMUStatus


def load_episodes(dataset_paths: Sequence[Path]) -> List[List[Dict[str, Any]]]:
    """Load one or more episode.jsonl files (or directories containing episode.jsonl)."""
    episodes: List[List[Dict[str, Any]]] = []
    for p in dataset_paths:
        cand = Path(p)
        files = [cand] if cand.is_file() else sorted(cand.rglob("episode.jsonl"))
        for f in files:
            rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
            if rows:
                if "labels" not in rows[0]:
                    rows = annotate_future_horizon_labels(rows)
                episodes.append(rows)
    return episodes


def generate_synthetic_episodes(
    num_episodes_per_scenario: int = 4,
    steps_per_episode: int = 35,
    seed: int = 42,
    save_dir: Path | None = None,
) -> List[List[Dict[str, Any]]]:
    """Generate realistic multi-sensor Go2 episodes across the 5 lab benchmark scenarios:
    1. normal_corridor       - smooth walking, modalities agree, low risk
    2. glass_door_trap       - LiDAR clear (4.5m), VLM sees glass_barrier (1.5m), collision/close-stop ahead
    3. fast_turn_blur_trap   - high gyro yaw rate causes VLM false alarm while corridor is safe
    4. slippery_floor_trap   - Vision+LiDAR clear, then IMU slip & pitch jolt hit mid-episode
    5. symmetric_corridor    - elevated AMCL covariance / low symmetry margin
    """
    rng = np.random.default_rng(seed)
    scenarios = ("normal_corridor", "glass_door_trap", "fast_turn_blur_trap", "slippery_floor_trap", "symmetric_corridor")
    episodes: List[List[Dict[str, Any]]] = []
    base_ts = 1700000000.0

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    ep_idx = 0
    for sc in scenarios:
        for _ in range(num_episodes_per_scenario):
            ep_idx += 1
            rows: List[Dict[str, Any]] = []
            ep_folder = (save_dir / f"syn_{ep_idx:03d}_{sc}") if save_dir is not None else None
            if ep_folder is not None:
                (ep_folder / "frames").mkdir(parents=True, exist_ok=True)

            for t in range(steps_per_episode):
                ts = base_ts + ep_idx * 100.0 + t * 0.10
                roll = float(rng.normal(0.0, 0.02))
                pitch = float(rng.normal(0.0, 0.025))
                gx = float(rng.normal(0.0, 0.05))
                gy = float(rng.normal(0.0, 0.05))
                gz = float(rng.normal(0.0, 0.04))
                slip_lin = float(abs(rng.normal(0.0, 0.02)))
                slip_yaw = float(abs(rng.normal(0.0, 0.02)))
                front_m = float(rng.uniform(2.8, 5.2))
                pos_std = 0.10
                sym_margin = 0.25
                vlm_hazards = []
                vlm_conf = 0.86
                human_dec = None

                if sc == "glass_door_trap":
                    front_m = 4.5  # 2D LiDAR sees right through glass
                    if t >= 10:
                        vlm_hazards = [{"type": "glass_barrier", "x_norm": 0.5, "approx_dist_m": max(0.35, 2.2 - 0.08 * (t - 10)), "confidence": 0.89}]
                    if t >= 24:
                        # Bump/stop against glass if unmitigated
                        slip_lin = 0.32
                        pitch = 0.28
                        human_dec = "mark_hazard" if t == 24 else None

                elif sc == "fast_turn_blur_trap":
                    if 8 <= t <= 18:
                        gz = float(rng.uniform(0.55, 0.95))
                        # Uncalibrated VLM hallucinates obstacle under motion blur
                        vlm_hazards = [{"type": "blocked_path", "x_norm": 0.48, "approx_dist_m": 0.95, "confidence": 0.62}]
                        vlm_conf = 0.58
                        if t == 12:
                            human_dec = "override_safe"

                elif sc == "slippery_floor_trap":
                    if 16 <= t <= 26:
                        slip_lin = float(rng.uniform(0.28, 0.48))
                        slip_yaw = float(rng.uniform(0.40, 0.65))
                        roll = float(rng.uniform(0.20, 0.30))

                elif sc == "symmetric_corridor":
                    pos_std = 0.48
                    sym_margin = 0.03
                    vlm_conf = 0.74

                tilt_deg = math.degrees(max(abs(roll), abs(pitch)))
                blur_blk = abs(gz) > 0.35 or math.hypot(gx, gy) > 0.45
                slip_det = slip_lin >= 0.22 or slip_yaw >= 0.35
                u_imu = min(1.0, 0.4 * (tilt_deg / 22.0) + 0.35 * (math.sqrt(gx * gx + gy * gy + gz * gz) / 0.9) + 0.25 * (slip_lin / 0.4))
                u_geo = min(1.0, 0.55 * (pos_std / 0.6) + 0.30 * max(0.0, (0.12 - sym_margin) / 0.12))

                imu_st = IMUStatus(
                    roll_rad=round(roll, 4),
                    pitch_rad=round(pitch, 4),
                    yaw_rad=0.0,
                    tilt_deg=round(tilt_deg, 2),
                    gyro_norm_rps=round(math.sqrt(gx * gx + gy * gy + gz * gz), 4),
                    gyro_z_rps=round(gz, 4),
                    accel_jerk_mps2=0.4,
                    slip_lin_mps=round(slip_lin, 4),
                    slip_yaw_rps=round(slip_yaw, 4),
                    posture_state="unsafe_tilt" if tilt_deg >= 22.0 else ("sloped" if tilt_deg >= 8.0 else "level"),
                    blur_gate_blocked=blur_blk,
                    slip_detected=slip_det,
                    u_imu=round(u_imu, 4),
                )
                geo_st = GeoStatus(
                    frame="map",
                    x=round(0.15 * t, 3),
                    y=0.0,
                    yaw=0.0,
                    amcl_pos_std_m=pos_std,
                    amcl_yaw_std_rad=0.08,
                    sym_margin=sym_margin,
                    min_range_m=round(min(front_m, 1.4), 3),
                    sectors_m={"front": round(front_m, 3), "front_left": 1.8, "left": 1.2, "rear": 3.5, "right": 1.2, "front_right": 1.8},
                    u_geo=round(u_geo, 4),
                )

                dis_val = 0.08
                if sc == "glass_door_trap" and vlm_hazards:
                    dis_val = 0.88
                elif sc == "fast_turn_blur_trap" and blur_blk and vlm_hazards:
                    dis_val = 0.74
                elif sc == "symmetric_corridor":
                    dis_val = 0.62

                vlm_scene = {
                    "confidence": vlm_conf,
                    "disagreement": dis_val,
                    "scene_summary": f"Synthetic {sc} frame at step {t}.",
                    "objects": [{"label": "corridor_door", "x_norm": 0.55, "approx_dist_m": 2.4, "confidence": 0.82}],
                    "hazards": vlm_hazards,
                    "answer": f"Observed {sc} conditions.",
                }

                frame_rel = None
                if ep_folder is not None and (t % 10 == 0):
                    fname = f"frame_{t:06d}.jpg"
                    canvas = np.full((240, 320, 3), 210, dtype=np.uint8)
                    cv2.putText(canvas, f"{sc} t={t}", (15, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 40, 160), 2)
                    cv2.imwrite(str(ep_folder / "frames" / fname), canvas)
                    frame_rel = f"frames/{fname}"

                rows.append({
                    "seq": t,
                    "timestamp": round(ts, 4),
                    "scenario_tag": sc,
                    "imu_vec10": [round(v, 4) for v in (roll, pitch, gx, gy, gz, 0.0, 0.0, 9.81, slip_lin, slip_yaw)],
                    "imu_status": imu_st.__dict__,
                    "geo_status": geo_st.__dict__,
                    "vlm_scene": vlm_scene,
                    "human_decision": human_dec,
                    "frame_relpath": frame_rel,
                })

            annotated = annotate_future_horizon_labels(rows, horizon_sec=2.0)
            if ep_folder is not None:
                with open(ep_folder / "episode.jsonl", "w", encoding="utf-8") as fh:
                    for r in annotated:
                        fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            episodes.append(annotated)

    return episodes


def episodes_to_cogfuse_tensors(
    episodes: Sequence[Sequence[Dict[str, Any]]],
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert episodes into (seqs_NTF, ctxs_NF, risk_N, disagree_N, trust_target_N3) float32 arrays."""
    seqs, ctxs, risks, disags, trusts = [], [], [], [], []
    for ep in episodes:
        step_vecs: List[np.ndarray] = []
        for r in ep:
            imu = IMUStatus(**r["imu_status"])
            geo = GeoStatus(**r["geo_status"])
            vec10 = np.asarray(r["imu_vec10"], dtype=np.float32)
            step_vecs.append(build_somatic_geo_step(vec10, geo))

            seq_arr = pad_or_trim_sequence(step_vecs, seq_len=seq_len)
            vlm_s = r.get("vlm_scene")
            ctx_arr = build_context_vec(imu, geo, vlm_s, time_since_vlm_sec=0.5 if vlm_s else 10.0, dist_since_vlm_m=0.2)

            lbl = r["labels"]
            rk = float(lbl["future_2s_risk"])
            dg = float(lbl["target_disagreement"])

            # Supervision prior for modality trust weights:
            # - blur active -> trust IMU + LiDAR, downweight VLM
            # - glass hazard -> trust VLM + IMU, downweight 2D LiDAR
            # - unseen floor slip -> trust IMU highest
            if imu.blur_gate_blocked:
                tw = np.array([0.48, 0.44, 0.08], dtype=np.float32)
            elif vlm_s and (vlm_s.get("hazards") or []):
                tw = np.array([0.35, 0.15, 0.50], dtype=np.float32)
            elif lbl.get("future_slip"):
                tw = np.array([0.60, 0.22, 0.18], dtype=np.float32)
            else:
                tw = np.array([0.34, 0.38, 0.28], dtype=np.float32)

            seqs.append(seq_arr)
            ctxs.append(ctx_arr)
            risks.append(rk)
            disags.append(dg)
            trusts.append(tw)

    return (
        np.stack(seqs).astype(np.float32),
        np.stack(ctxs).astype(np.float32),
        np.asarray(risks, dtype=np.float32),
        np.asarray(disags, dtype=np.float32),
        np.stack(trusts).astype(np.float32),
    )


def compute_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over [0, 1] probability predictions."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (p >= b0) & (p <= b1 if b1 == 1.0 else p < b1)
        if np.any(mask):
            ece += (np.sum(mask) / p.size) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return round(float(ece), 5)
