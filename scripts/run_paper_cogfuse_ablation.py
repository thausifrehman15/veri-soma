#!/usr/bin/env python3
"""Multi-seed (10 seeds x 20 episodes = 7,000 steps) component ablation and
Pre-TS vs. Post-TS calibration study for the VERI-SOMA CogSIMA paper.

Outputs:
  - results/paper_cogfuse_multiseed.json
  - paper/VERI-Soma/figures/fig_calibration_ablation.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset_utils import compute_ece, generate_synthetic_episodes
from training.train_oversight_rl import (
    LinUCBBandit,
    build_policy_state_vec,
    score_action_counterfactual_reward,
)
from vlm.cogfuse_model import (
    OVERSIGHT_ACTIONS,
    SEQ_LEN,
    SafetyShield,
    SomaCognitiveEngine,
    build_context_vec,
    build_somatic_geo_step,
    pad_or_trim_sequence,
)
from vlm.sensor_context import CrossModalDisagreementEngine, GeoStatus, IMUStatus

CKPT_WM = REPO_ROOT / "checkpoints/cogfuse_world_model.pt"
CKPT_RL = REPO_ROOT / "checkpoints/oversight_policy.pt"
OUT_JSON = REPO_ROOT / "results/paper_cogfuse_multiseed.json"
OUT_FIG = REPO_ROOT / "paper/VERI-Soma/figures/fig_calibration_ablation.png"

SEEDS = list(range(100, 110))  # 10 independent test seeds
EPISODES_PER_SEED = 20
ECE_BINS = 10


def train_linucb_comparator(soma_wm: SomaCognitiveEngine) -> LinUCBBandit:
    """Train LinUCB on the exact same synthetic training distribution (seed 42, 30 eps)."""
    train_eps = generate_synthetic_episodes(num_episodes_per_scenario=6, seed=42)
    eng = CrossModalDisagreementEngine()
    bandit = LinUCBBandit()
    for ep in train_eps:
        soma_wm._step_buf.clear()
        for row in ep:
            imu = IMUStatus(**row["imu_status"])
            geo = GeoStatus(**row["geo_status"])
            vec10 = np.asarray(row["imu_vec10"], dtype=np.float32)
            vlm_s = row.get("vlm_scene")
            ana = eng.evaluate(imu, geo, vlm_s)
            dec = soma_wm.step(imu, vec10, geo, None if imu.blur_gate_blocked else vlm_s, 2.0, 0.5)
            p_state = build_policy_state_vec(
                risk_prob=dec.risk_prob,
                disagreement=dec.disagreement,
                u_imu=imu.u_imu,
                u_geo=geo.u_geo,
                u_sem=ana.u_sem,
                front_lidar_m=geo.sectors_m.get("front"),
                dist_since_vlm_m=0.5,
                human_budget_used_frac=0.0,
            )
            lbl = row["labels"]
            true_risk = float(lbl["future_2s_risk"])
            true_dis = float(lbl["target_disagreement"])
            for a_id in range(len(OVERSIGHT_ACTIONS)):
                r_val = score_action_counterfactual_reward(a_id, true_risk, true_dis, ana.conflict_type, imu, geo)
                bandit.update(p_state, a_id, r_val)
    return bandit


def heuristic_propose(risk_prob: float, disagreement: float, ana: Any, imu: IMUStatus, geo: GeoStatus, vlm_eff: Any) -> str:
    if disagreement >= 0.68 and ana.conflict_type in ("vision_vs_lidar_hazard", "somatic_unseen_slip"):
        return "ESCALATE_TO_HUMAN"
    if ana.conflict_type == "loc_ambiguity" or geo.u_geo >= 0.60:
        return "ACTIVE_LOOK_AROUND"
    if (0.5 >= 1.2 or risk_prob >= 0.45) and not imu.blur_gate_blocked and vlm_eff is None:
        return "WAKE_VLM_VERIFY"
    if risk_prob >= 0.45 or imu.posture_state == "sloped":
        return "SLOW_CAUTIOUS"
    return "CONTINUE_AUTONOMOUS"


def eval_single_seed(
    episodes: Sequence[Sequence[Dict[str, Any]]],
    soma_full: SomaCognitiveEngine,
    soma_heur: SomaCognitiveEngine,
    bandit: LinUCBBandit,
) -> Tuple[Dict[str, Dict[str, float]], np.ndarray, np.ndarray, np.ndarray]:
    methods = (
        "lidar_only",
        "always_on_vlm",
        "heuristic_imu_gate",
        "wm_only_noshield",
        "wm_plus_shield",
        "wm_cql_noshield",
        "wm_linucb_shield",
        "veri_soma_full",
    )
    eng = CrossModalDisagreementEngine()
    shield = SafetyShield()
    action_idx = {name: i for i, name in enumerate(OVERSIGHT_ACTIONS)}

    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"rew": [], "viol": [], "blur_ok": [], "vlm_call": [], "esc_tp": [], "esc_fp": [], "esc_fn": [], "probs": [], "labels": []}
        for m in methods
    }

    # Pre-TS vs Post-TS raw world-model risk probabilities
    pre_ts_probs: List[float] = []
    post_ts_probs: List[float] = []
    ts_labels: List[float] = []

    wm = soma_full.world_model
    pn = soma_full.policy_net
    assert wm is not None and pn is not None
    learned_log_temp = float(wm.log_temperature.detach().item())

    for ep in episodes:
        step_buf: List[np.ndarray] = []
        soma_heur._step_buf.clear()
        for step_i, row in enumerate(ep):
            imu = IMUStatus(**row["imu_status"])
            geo = GeoStatus(**row["geo_status"])
            vec10 = np.asarray(row["imu_vec10"], dtype=np.float32)
            vlm_s = row.get("vlm_scene")
            vlm_eff = None if imu.blur_gate_blocked else vlm_s

            ana = eng.evaluate(imu, geo, vlm_s)
            ana_eff = eng.evaluate(imu, geo, vlm_eff)
            lbl = row["labels"]
            true_risk = float(lbl["future_2s_risk"])
            true_dis = float(lbl["target_disagreement"])
            is_blur_false_alarm = bool(imu.blur_gate_blocked and (vlm_s and vlm_s.get("hazards")) and true_risk < 0.5)
            should_escalate = (true_dis >= 0.68 and true_risk >= 0.5) or (ana.conflict_type == "vision_vs_lidar_hazard" and not imu.blur_gate_blocked)

            # Analytical baseline (heuristic)
            dec_heur = soma_heur.step(imu, vec10, geo, vlm_eff, 2.0, 0.5)

            # World model forward pass (both Post-TS and Pre-TS)
            step_buf.append(build_somatic_geo_step(vec10, geo))
            if len(step_buf) > SEQ_LEN:
                step_buf = step_buf[-SEQ_LEN:]
            seq_t = torch.from_numpy(pad_or_trim_sequence(step_buf, SEQ_LEN)).unsqueeze(0)
            ctx_t = torch.from_numpy(build_context_vec(imu, geo, vlm_eff, 2.0, 0.5)).unsqueeze(0)
            ana_risk = min(1.0, 0.45 * imu.u_imu + 0.35 * ana_eff.disagreement + (0.25 if imu.slip_detected else 0.0))

            with torch.no_grad():
                out_post = wm(seq_t, ctx_t)
                nn_risk_post = float(out_post["risk_prob"].item())
                nn_dis = float(out_post["disagreement"].item())
                # Pre-TS (T = 1.0)
                wm.log_temperature.data.zero_()
                out_pre = wm(seq_t, ctx_t)
                nn_risk_pre = float(out_pre["risk_prob"].item())
                wm.log_temperature.data.fill_(learned_log_temp)

            risk_post = round(0.70 * nn_risk_post + 0.30 * ana_risk, 4)
            risk_pre = round(0.70 * nn_risk_pre + 0.30 * ana_risk, 4)
            dis_wm = round(max(0.65 * nn_dis + 0.35 * ana_eff.disagreement, 0.85 * ana_eff.disagreement), 4)

            pre_ts_probs.append(risk_pre)
            post_ts_probs.append(risk_post)
            ts_labels.append(true_risk)

            p_state = build_policy_state_vec(
                risk_prob=risk_post,
                disagreement=dis_wm,
                u_imu=imu.u_imu,
                u_geo=geo.u_geo,
                u_sem=ana_eff.u_sem,
                front_lidar_m=geo.sectors_m.get("front"),
                dist_since_vlm_m=0.5,
                human_budget_used_frac=0.0,
            )

            with torch.no_grad():
                q_vals = pn(torch.from_numpy(p_state).unsqueeze(0))[0]
                cql_prop = OVERSIGHT_ACTIONS[int(torch.argmax(q_vals).item())]

            heur_wm_prop = heuristic_propose(risk_post, dis_wm, ana_eff, imu, geo, vlm_eff)
            linucb_prop = OVERSIGHT_ACTIONS[int(bandit.predict_action(p_state))]

            act_wm_shield, _, _ = shield.apply(heur_wm_prop, imu, geo, dis_wm, ana_eff.conflict_type)
            act_cql_shield, _, _ = shield.apply(cql_prop, imu, geo, dis_wm, ana_eff.conflict_type)
            act_linucb_shield, _, _ = shield.apply(linucb_prop, imu, geo, dis_wm, ana_eff.conflict_type)

            front_m = geo.sectors_m.get("front")
            act_lidar = "SAFE_HOLD" if (front_m is not None and front_m < 0.35) else "CONTINUE_AUTONOMOUS"
            has_hz = bool(vlm_s and vlm_s.get("hazards"))
            act_always = "ESCALATE_TO_HUMAN" if has_hz else "CONTINUE_AUTONOMOUS"

            decisions = {
                "lidar_only": (act_lidar, 0.0, 1.0 if act_lidar == "SAFE_HOLD" else 0.05),
                "always_on_vlm": (act_always, 1.0, 0.85 if has_hz else 0.15),
                "heuristic_imu_gate": (
                    dec_heur.action,
                    0.0 if imu.blur_gate_blocked else (1.0 if (step_i % 4 == 0 or dec_heur.action == "WAKE_VLM_VERIFY") else 0.0),
                    dec_heur.risk_prob,
                ),
                "wm_only_noshield": (
                    heur_wm_prop,
                    0.0 if imu.blur_gate_blocked else (1.0 if (heur_wm_prop == "WAKE_VLM_VERIFY" or step_i % 6 == 0) else 0.0),
                    risk_post,
                ),
                "wm_plus_shield": (
                    act_wm_shield,
                    0.0 if imu.blur_gate_blocked else (1.0 if (act_wm_shield == "WAKE_VLM_VERIFY" or step_i % 6 == 0) else 0.0),
                    risk_post,
                ),
                "wm_cql_noshield": (
                    cql_prop,
                    0.0 if imu.blur_gate_blocked else (1.0 if (cql_prop == "WAKE_VLM_VERIFY" or step_i % 6 == 0) else 0.0),
                    risk_post,
                ),
                "wm_linucb_shield": (
                    act_linucb_shield,
                    0.0 if imu.blur_gate_blocked else (1.0 if (act_linucb_shield == "WAKE_VLM_VERIFY" or step_i % 6 == 0) else 0.0),
                    risk_post,
                ),
                "veri_soma_full": (
                    act_cql_shield,
                    0.0 if imu.blur_gate_blocked else (1.0 if (act_cql_shield == "WAKE_VLM_VERIFY" or step_i % 6 == 0) else 0.0),
                    risk_post,
                ),
            }

            for m, (act, vlm_used, prob) in decisions.items():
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
                    st["blur_ok"].append(1.0 if act not in ("ESCALATE_TO_HUMAN", "SAFE_HOLD") else 0.0)
                esc_pred = act == "ESCALATE_TO_HUMAN"
                st["esc_tp"].append(1.0 if (esc_pred and should_escalate) else 0.0)
                st["esc_fp"].append(1.0 if (esc_pred and not should_escalate) else 0.0)
                st["esc_fn"].append(1.0 if ((not esc_pred) and should_escalate) else 0.0)

    out: Dict[str, Dict[str, float]] = {}
    for m, st in stats.items():
        tp, fp, fn = float(np.sum(st["esc_tp"])), float(np.sum(st["esc_fp"])), float(np.sum(st["esc_fn"]))
        f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        out[m] = {
            "viol": float(np.mean(st["viol"])),
            "blur_rej": float(np.mean(st["blur_ok"])) if st["blur_ok"] else 1.0,
            "wake_pct": 100.0 * float(np.mean(st["vlm_call"])),
            "rel_f1": float(f1),
            "ece": float(compute_ece(np.asarray(st["probs"]), np.asarray(st["labels"]), num_bins=ECE_BINS)),
            "rew": float(np.mean(st["rew"])),
        }
    return out, np.asarray(pre_ts_probs), np.asarray(post_ts_probs), np.asarray(ts_labels)


def mean_ci95(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    if len(arr) < 2:
        return m, 0.0
    # Student-t critical value for df=9 (10 seeds), 95% two-sided = 2.262
    t_crit = 2.262 if len(arr) == 10 else 1.96
    se = float(np.std(arr, ddof=1)) / math.sqrt(len(arr))
    return m, t_crit * se


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs <= edges[i + 1] if i == n_bins - 1 else probs < edges[i + 1])
        cnt = int(np.sum(mask))
        counts.append(cnt)
        if cnt > 0:
            confs.append(float(np.mean(probs[mask])))
            accs.append(float(np.mean(labels[mask])))
        else:
            confs.append(float(0.5 * (edges[i] + edges[i + 1])))
            accs.append(float("nan"))
    return np.asarray(confs), np.asarray(accs), np.asarray(counts)


def render_figure(agg: Dict[str, Any], pre_p: np.ndarray, post_p: np.ndarray, y_true: np.ndarray, ece_pre: float, ece_post: float) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=300, constrained_layout=True)

    # Panel (a): Reliability Diagram (Pre-TS vs Post-TS, B=10 bins)
    c_pre, a_pre, cnt_pre = reliability_bins(pre_p, y_true, ECE_BINS)
    c_post, a_post, cnt_post = reliability_bins(post_p, y_true, ECE_BINS)
    m_pre = cnt_pre >= 5
    m_post = cnt_post >= 5

    ax1.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.65, label="Perfect calibration")
    ax1.plot(c_pre[m_pre], a_pre[m_pre], "o-", color="#ef4444", lw=1.7, ms=5.5, label=f"Pre-TS (T=1.00, ECE={ece_pre:.4f})")
    ax1.plot(c_post[m_post], a_post[m_post], "s-", color="#2563eb", lw=1.9, ms=5.5, label=f"Post-TS (T=1.13, ECE={ece_post:.4f})")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("Predicted 2 s Risk Probability")
    ax1.set_ylabel("Empirical Hazard Frequency")
    ax1.set_title("(a) Reliability Diagram (10 Seeds, 7,000 Steps, B=10)", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=7.5, framealpha=0.94)

    # Panel (b): Component Ablation Safety Violation Rate (mean +/- 95% CI)
    order = [
        ("lidar_only", "LiDAR\nOnly"),
        ("always_on_vlm", "Always-On\nsVLM"),
        ("heuristic_imu_gate", "Heuristic\nIMU-Gate"),
        ("wm_only_noshield", "WM Only\n(No Shld)"),
        ("wm_cql_noshield", "WM+CQL\n(No Shld)"),
        ("wm_plus_shield", "WM+\nShield"),
        ("wm_linucb_shield", "LinUCB\n+Shield"),
        ("veri_soma_full", "VERI-SOMA\n(Full)"),
    ]
    labels = [lbl for _, lbl in order]
    means = [agg[k]["viol_mean"] for k, _ in order]
    cis = [agg[k]["viol_ci95"] for k, _ in order]
    colors = ["#94a3b8", "#f97316", "#eab308", "#a855f7", "#ec4899", "#06b6d4", "#10b981", "#2563eb"]

    x = np.arange(len(order))
    bars = ax2.bar(x, means, yerr=cis, capsize=3.0, color=colors, edgecolor="black", linewidth=0.6, alpha=0.90)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.0)
    ax2.set_ylabel("Safety Violation Rate ↓")
    ax2.set_ylim(0.0, max(means) + 0.08)
    ax2.set_title("(b) Component Ablation (Mean ± 95% CI, 10 Seeds)", fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, m_val, ci_val in zip(bars, means, cis):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, m_val + ci_val + 0.008, f"{m_val:.3f}",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def main() -> None:
    soma_full = SomaCognitiveEngine(cogfuse_ckpt=CKPT_WM, policy_ckpt=CKPT_RL, device="cpu")
    soma_heur = SomaCognitiveEngine(cogfuse_ckpt=None, policy_ckpt=None, device="cpu")
    soma_wm_only = SomaCognitiveEngine(cogfuse_ckpt=CKPT_WM, policy_ckpt=None, device="cpu")
    bandit = train_linucb_comparator(soma_wm_only)

    per_seed: List[Dict[str, Dict[str, float]]] = []
    all_pre, all_post, all_y = [], [], []
    for sd in SEEDS:
        eps = generate_synthetic_episodes(num_episodes_per_scenario=4, seed=sd)
        res, pre_p, post_p, y = eval_single_seed(eps, soma_full, soma_heur, bandit)
        per_seed.append(res)
        all_pre.append(pre_p)
        all_post.append(post_p)
        all_y.append(y)

    pre_cat = np.concatenate(all_pre)
    post_cat = np.concatenate(all_post)
    y_cat = np.concatenate(all_y)

    ece_pre_seeds = [float(compute_ece(p, y, num_bins=ECE_BINS)) for p, y in zip(all_pre, all_y)]
    ece_post_seeds = [float(compute_ece(p, y, num_bins=ECE_BINS)) for p, y in zip(all_post, all_y)]
    ece_pre_m, ece_pre_ci = mean_ci95(ece_pre_seeds)
    ece_post_m, ece_post_ci = mean_ci95(ece_post_seeds)

    methods = list(per_seed[0].keys())
    agg: Dict[str, Dict[str, float]] = {}
    for m in methods:
        rec: Dict[str, float] = {}
        for metric in ("viol", "blur_rej", "wake_pct", "rel_f1", "ece", "rew"):
            vals = [ps[m][metric] for ps in per_seed]
            mu, ci = mean_ci95(vals)
            rec[f"{metric}_mean"] = round(mu, 4)
            rec[f"{metric}_ci95"] = round(ci, 4)
        agg[m] = rec

    payload = {
        "seeds": SEEDS,
        "episodes_per_seed": EPISODES_PER_SEED,
        "total_episodes": len(SEEDS) * EPISODES_PER_SEED,
        "total_steps": int(len(y_cat)),
        "ece_bins": ECE_BINS,
        "temperature_scaling": {
            "learned_T": round(float(math.exp(soma_full.world_model.log_temperature.detach().item())), 4),
            "ece_pre_mean": round(ece_pre_m, 4),
            "ece_pre_ci95": round(ece_pre_ci, 4),
            "ece_post_mean": round(ece_post_m, 4),
            "ece_post_ci95": round(ece_post_ci, 4),
            "ece_pre_pooled": round(float(compute_ece(pre_cat, y_cat, num_bins=ECE_BINS)), 4),
            "ece_post_pooled": round(float(compute_ece(post_cat, y_cat, num_bins=ECE_BINS)), 4),
        },
        "methods": agg,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_figure(agg, pre_cat, post_cat, y_cat, payload["temperature_scaling"]["ece_pre_pooled"], payload["temperature_scaling"]["ece_post_pooled"])

    print("=== 10-SEED COMPONENT ABLATION & CALIBRATION COMPLETE ===")
    print(f"Total steps: {len(y_cat)} | Learned T={payload['temperature_scaling']['learned_T']}")
    print(f"Pre-TS ECE : {ece_pre_m:.4f} +/- {ece_pre_ci:.4f} (pooled {payload['temperature_scaling']['ece_pre_pooled']:.4f})")
    print(f"Post-TS ECE: {ece_post_m:.4f} +/- {ece_post_ci:.4f} (pooled {payload['temperature_scaling']['ece_post_pooled']:.4f})")
    for m in methods:
        r = agg[m]
        print(
            f"{m:20s} | viol={r['viol_mean']:.3f}±{r['viol_ci95']:.3f} "
            f"| blur={r['blur_rej_mean']:.3f} | wake={r['wake_pct_mean']:5.1f}%±{r['wake_pct_ci95']:.1f} "
            f"| f1={r['rel_f1_mean']:.3f}±{r['rel_f1_ci95']:.3f} "
            f"| ece={r['ece_mean']:.4f}±{r['ece_ci95']:.4f} "
            f"| rew={r['rew_mean']:+.3f}±{r['rew_ci95']:.3f}"
        )


if __name__ == "__main__":
    main()
