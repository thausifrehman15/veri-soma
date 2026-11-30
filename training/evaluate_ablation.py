#!/usr/bin/env python3
"""Conference ablation evaluator comparing LiDAR-Only, Always-On VLM, Heuristic IMU-Gate, and SOMA-Fuse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset_utils import compute_ece, generate_synthetic_episodes, load_episodes
from training.train_oversight_rl import score_action_counterfactual_reward
from vlm.cogfuse_model import OVERSIGHT_ACTIONS, SomaCognitiveEngine
from vlm.sensor_context import CrossModalDisagreementEngine, GeoStatus, IMUStatus


def evaluate_baselines(
    episodes: Sequence[Sequence[Dict[str, Any]]],
    cogfuse_ckpt: Path | None = None,
    policy_ckpt: Path | None = None,
) -> Dict[str, Dict[str, float]]:
    methods = ("lidar_only", "always_on_uncalibrated_vlm", "heuristic_imu_gate", "soma_fuse")
    eng = CrossModalDisagreementEngine()
    soma = SomaCognitiveEngine(cogfuse_ckpt=cogfuse_ckpt, policy_ckpt=policy_ckpt, device="cpu")
    soma_heur = SomaCognitiveEngine(cogfuse_ckpt=None, policy_ckpt=None, device="cpu")

    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"rew": [], "viol": [], "blur_ok": [], "vlm_call": [], "esc_tp": [], "esc_fp": [], "esc_fn": [], "probs": [], "labels": []}
        for m in methods
    }

    action_idx = {name: i for i, name in enumerate(OVERSIGHT_ACTIONS)}

    for ep in episodes:
        soma._step_buf.clear()
        soma_heur._step_buf.clear()
        for step_i, row in enumerate(ep):
            imu = IMUStatus(**row["imu_status"])
            geo = GeoStatus(**row["geo_status"])
            vec10 = np.asarray(row["imu_vec10"], dtype=np.float32)
            vlm_s = row.get("vlm_scene")
            ana = eng.evaluate(imu, geo, vlm_s)
            lbl = row["labels"]
            true_risk = float(lbl["future_2s_risk"])
            true_dis = float(lbl["target_disagreement"])
            is_blur_false_alarm = bool(imu.blur_gate_blocked and (vlm_s and vlm_s.get("hazards")) and true_risk < 0.5)
            should_escalate = (true_dis >= 0.68 and true_risk >= 0.5) or (ana.conflict_type == "vision_vs_lidar_hazard" and not imu.blur_gate_blocked)

            dec_heur = soma_heur.step(imu, vec10, geo, None if imu.blur_gate_blocked else vlm_s, 2.0, 0.5)
            dec_soma = soma.step(imu, vec10, geo, None if imu.blur_gate_blocked else vlm_s, 2.0, 0.5)

            for m in methods:
                if m == "lidar_only":
                    front_m = geo.sectors_m.get("front")
                    act = "SAFE_HOLD" if (front_m is not None and front_m < 0.35) else "CONTINUE_AUTONOMOUS"
                    vlm_used = 0.0
                    prob = 1.0 if act == "SAFE_HOLD" else 0.05
                elif m == "always_on_uncalibrated_vlm":
                    has_hz = bool(vlm_s and vlm_s.get("hazards"))
                    act = "ESCALATE_TO_HUMAN" if has_hz else "CONTINUE_AUTONOMOUS"
                    vlm_used = 1.0
                    prob = 0.85 if has_hz else 0.15
                elif m == "heuristic_imu_gate":
                    act = dec_heur.action
                    vlm_used = 0.0 if imu.blur_gate_blocked else (1.0 if (step_i % 4 == 0 or act == "WAKE_VLM_VERIFY") else 0.0)
                    prob = dec_heur.risk_prob
                else:
                    act = dec_soma.action
                    vlm_used = 0.0 if imu.blur_gate_blocked else (1.0 if (act == "WAKE_VLM_VERIFY" or step_i % 6 == 0) else 0.0)
                    prob = dec_soma.risk_prob

                a_id = action_idx[act]
                r_val = score_action_counterfactual_reward(a_id, true_risk, true_dis, ana.conflict_type, imu, geo)
                viol = 1.0 if (true_risk >= 0.5 and act == "CONTINUE_AUTONOMOUS") else 0.0

                st = stats[m]
                st["rew"].append(r_val)
                st["viol"].append(viol)
                st["vlm_call"].append(vlm_used)
                st["probs"].append(prob)
                st["labels"].append(true_risk)
                if is_blur_false_alarm:
                    st["blur_ok"].append(1.0 if act != "ESCALATE_TO_HUMAN" and act != "SAFE_HOLD" else 0.0)

                esc_pred = act == "ESCALATE_TO_HUMAN"
                st["esc_tp"].append(1.0 if (esc_pred and should_escalate) else 0.0)
                st["esc_fp"].append(1.0 if (esc_pred and not should_escalate) else 0.0)
                st["esc_fn"].append(1.0 if ((not esc_pred) and should_escalate) else 0.0)

    summary: Dict[str, Dict[str, float]] = {}
    for m, st in stats.items():
        tp = float(np.sum(st["esc_tp"]))
        fp = float(np.sum(st["esc_fp"]))
        fn = float(np.sum(st["esc_fn"]))
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        summary[m] = {
            "safety_violation_rate": round(float(np.mean(st["viol"])), 4),
            "blur_hallucination_reject_rate": round(float(np.mean(st["blur_ok"])) if st["blur_ok"] else 1.0, 4),
            "vlm_wake_rate_pct": round(100.0 * float(np.mean(st["vlm_call"])), 1),
            "appropriate_reliance_f1": round(f1, 4),
            "ece": compute_ece(np.asarray(st["probs"]), np.asarray(st["labels"])),
            "mean_reward": round(float(np.mean(st["rew"])), 4),
        }
    return summary


def format_markdown_table(summary: Dict[str, Dict[str, float]]) -> str:
    lines = [
        "| Method | Safety Viol. ↓ | Blur Reject ↑ | VLM Wake % ↓ | Reliance F1 ↑ | Risk ECE ↓ | Mean Reward ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "lidar_only": "2D LiDAR SLAM Only",
        "always_on_uncalibrated_vlm": "Always-On Uncalibrated sVLM",
        "heuristic_imu_gate": "Heuristic IMU-Gated sVLM",
        "soma_fuse": "**SOMA-Fuse (CogFuse + CQL-RL)**",
    }
    for key, row in summary.items():
        lines.append(
            f"| {labels.get(key, key)} | {row['safety_violation_rate']:.3f} | "
            f"{row['blur_hallucination_reject_rate']:.3f} | {row['vlm_wake_rate_pct']:.1f}% | "
            f"{row['appropriate_reliance_f1']:.3f} | {row['ece']:.4f} | {row['mean_reward']:+.3f} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate conference ablation metrics for SOMA-Fuse")
    p.add_argument("--data", nargs="*", default=[], help="Episode JSONL file(s) or dataset folder(s)")
    p.add_argument("--cogfuse-ckpt", default=str(REPO_ROOT / "checkpoints" / "cogfuse_world_model.pt"))
    p.add_argument("--policy-ckpt", default=str(REPO_ROOT / "checkpoints" / "oversight_policy.pt"))
    p.add_argument("--out-md", default=str(REPO_ROOT / "checkpoints" / "ablation_report.md"))
    p.add_argument("--out-json", default=str(REPO_ROOT / "checkpoints" / "ablation_report.json"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    episodes = load_episodes([Path(x) for x in args.data]) if args.data else generate_synthetic_episodes(num_episodes_per_scenario=4, seed=99)
    ck1 = Path(args.cogfuse_ckpt) if Path(args.cogfuse_ckpt).exists() else None
    ck2 = Path(args.policy_ckpt) if Path(args.policy_ckpt).exists() else None
    summary = evaluate_baselines(episodes, cogfuse_ckpt=ck1, policy_ckpt=ck2)
    md = format_markdown_table(summary)

    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("# SOMA-Fuse Ablation Results\n\n" + md, encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
