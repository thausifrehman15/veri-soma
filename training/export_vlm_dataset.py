#!/usr/bin/env python3
"""Export recorded Go2 multimodal episodes into Qwen2.5-VL instruction-tuning JSONL for QLoRA fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset_utils import generate_synthetic_episodes
from vlm.sensor_context import GeoStatus, IMUStatus, SOMA_SYSTEM_PROMPT, build_multimodal_prompt_context


def export_vlm_sft_jsonl(episode_dirs: List[Path], out_dir: Path) -> Dict[str, int]:
    """Convert recorded keyframes + IMU/LiDAR telemetry + calibrated labels into multimodal SFT JSONL."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples: List[Dict[str, Any]] = []

    for ep_dir in episode_dirs:
        ep_file = ep_dir / "episode.jsonl" if ep_dir.is_dir() else ep_dir
        base_dir = ep_file.parent
        if not ep_file.exists():
            continue
        rows = [json.loads(line) for line in ep_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in rows:
            rel_img = r.get("frame_relpath")
            if not rel_img:
                continue
            img_path = (base_dir / rel_img).resolve()
            if not img_path.exists():
                continue

            imu = IMUStatus(**r["imu_status"])
            geo = GeoStatus(**r["geo_status"])
            vlm_s = dict(r.get("vlm_scene") or {})
            lbl = r.get("labels") or {}

            # Calibrate target confidence & explanation using ground-truth IMU blur, slip, and human feedback!
            cal_conf = float(vlm_s.get("confidence", 0.80))
            hazards = list(vlm_s.get("hazards") or [])
            action = "none"

            if imu.blur_gate_blocked:
                cal_conf = min(cal_conf, 0.35)
                # Strip false-alarm blur hallucinations when ground-truth future_2s_risk == 0
                if float(lbl.get("future_2s_risk", 0.0)) < 0.5:
                    hazards = []
                explanation = (
                    f"Camera motion blur risk high (gyro={imu.gyro_norm_rps:.2f} rad/s); "
                    f"deferring to 2D LiDAR front clearance ({geo.sectors_m.get('front')}m)."
                )
            elif lbl.get("future_slip") and not hazards:
                hazards = [{"type": "slippery_floor", "x_norm": 0.5, "approx_dist_m": 0.8, "confidence": 0.85}]
                action = "ask_human"
                explanation = (
                    f"Floor appears clear visually, but IMU felt slip/tilt risk (tilt={imu.tilt_deg:.1f} deg); "
                    f"marking slippery_floor hazard and requesting human confirmation."
                )
            elif hazards:
                action = "ask_human"
                h0 = hazards[0]
                explanation = (
                    f"Visual hazard '{h0.get('type')}' at ~{h0.get('approx_dist_m')}m disagrees with 2D LiDAR "
                    f"front={geo.sectors_m.get('front')}m while IMU is stable; escalating to operator."
                )
            else:
                explanation = str(vlm_s.get("answer") or "Corridor clear across visual, LiDAR, and IMU channels.")

            target_json = {
                "scene_summary": str(vlm_s.get("scene_summary") or "Indoor corridor view from Go2 front camera."),
                "confidence": round(cal_conf, 2),
                "objects": vlm_s.get("objects") or [],
                "hazards": hazards,
                "action": action,
                "target_label": None,
                "relative_goal_m": {"dx": 0.0, "dy": 0.0, "dyaw_deg": 0.0},
                "answer": explanation,
            }

            user_prompt = build_multimodal_prompt_context(
                imu=imu,
                geo=geo,
                user_instruction="Assess scene landmarks, LiDAR-invisible hazards, and cross-modal reliability.",
            )
            samples.append({
                "image": str(img_path),
                "messages": [
                    {"role": "system", "content": SOMA_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(target_json, ensure_ascii=False)},
                ],
            })

    n_val = max(1, len(samples) // 5) if len(samples) > 4 else 0
    train_s = samples[:-n_val] if n_val > 0 else samples
    val_s = samples[-n_val:] if n_val > 0 else samples[:1]

    train_path = out_dir / "vlm_sft_train.jsonl"
    val_path = out_dir / "vlm_sft_val.jsonl"
    train_path.write_text("\n".join(json.dumps(x) for x in train_s) + ("\n" if train_s else ""), encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(x) for x in val_s) + ("\n" if val_s else ""), encoding="utf-8")
    return {"total_keyframes": len(samples), "train": len(train_s), "val": len(val_s)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Go2 SOMA-Fuse episodes into Qwen2.5-VL QLoRA JSONL dataset")
    p.add_argument("--episodes-root", default=str(REPO_ROOT / "datasets"), help="Root folder containing recorded episode dirs")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "datasets" / "vlm_sft"), help="Output directory for train/val JSONL")
    p.add_argument("--synthetic-demo", action="store_true", help="Generate synthetic keyframe episodes if none recorded yet")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.episodes_root)
    if args.synthetic_demo or not root.exists() or not list(root.rglob("episode.jsonl")):
        syn_dir = root / "synthetic_vlm_demo"
        print(f"Generating synthetic keyframe episodes in {syn_dir}...")
        generate_synthetic_episodes(num_episodes_per_scenario=2, steps_per_episode=25, save_dir=syn_dir)

    ep_files = sorted(root.rglob("episode.jsonl"))
    stats = export_vlm_sft_jsonl(ep_files, Path(args.out_dir))
    print(f"Exported QLoRA multimodal SFT dataset -> {args.out_dir}: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
