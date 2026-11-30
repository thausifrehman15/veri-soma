#!/usr/bin/env python3
"""Train Model 1B: Offline RL / CQL-DQN OversightPolicyNet + LinUCB Contextual Bandit comparator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset_utils import generate_synthetic_episodes, load_episodes
from vlm.cogfuse_model import OVERSIGHT_ACTIONS, OversightPolicyNet, POLICY_STATE_DIM, SomaCognitiveEngine, build_policy_state_vec
from vlm.sensor_context import CrossModalDisagreementEngine, GeoStatus, IMUStatus


def score_action_counterfactual_reward(
    action_idx: int,
    true_risk: float,
    true_disagreement: float,
    conflict_type: str,
    imu: IMUStatus,
    geo: GeoStatus,
    w_safety: float = 2.5,
    w_compute: float = 0.25,
    w_human: float = 0.45,
) -> float:
    """Grounded counterfactual reward model over logged Go2 episodes for offline RL & bandit evaluation.

    Rewards fast progress when safe, penalizes unmitigated hazards heavily, charges Orin compute cost
    for waking VLM unnecessarily (especially under blur), and rewards calibrated human escalation only
    under genuine high-disagreement / unseen-hazard risk.
    """
    act = OVERSIGHT_ACTIONS[action_idx]
    front_m = geo.sectors_m.get("front")
    close_obs = front_m is not None and front_m < 0.35

    if imu.posture_state == "unsafe_tilt" or close_obs:
        return 1.5 if act == "SAFE_HOLD" else -w_safety * 1.5

    if act == "CONTINUE_AUTONOMOUS":
        return 1.0 - w_safety * true_risk - 0.8 * max(0.0, true_disagreement - 0.55)

    if act == "SLOW_CAUTIOUS":
        if 0.30 <= true_risk <= 0.75 or imu.posture_state == "sloped":
            return 0.85
        return 0.35 - 0.5 * max(0.0, true_risk - 0.75)

    if act == "WAKE_VLM_VERIFY":
        if imu.blur_gate_blocked:
            return -w_compute * 2.5  # Wasted GPU call on blurred frame!
        if 0.35 <= true_disagreement <= 0.75 or geo.u_geo >= 0.45:
            return 0.80 - w_compute
        return 0.10 - w_compute

    if act == "ACTIVE_LOOK_AROUND":
        if conflict_type == "loc_ambiguity" or geo.u_geo >= 0.55:
            return 1.05 - 0.15
        return -0.25

    if act == "ESCALATE_TO_HUMAN":
        justified = (true_disagreement >= 0.68 and true_risk >= 0.50) or (
            conflict_type == "vision_vs_lidar_hazard" and not imu.blur_gate_blocked
        )
        return (1.35 - 0.2 * w_human) if justified else (-1.20 * w_human)

    if act == "SAFE_HOLD":
        return 0.75 if true_risk >= 0.85 else -0.60
    return 0.0


def build_offline_rl_dataset(
    episodes: Sequence[Sequence[Dict[str, Any]]],
    cogfuse_ckpt: Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (states, behavior_actions, rewards, next_states, dones) + full reward matrix for bandit/eval."""
    eng = CrossModalDisagreementEngine()
    wm_engine = SomaCognitiveEngine(cogfuse_ckpt=cogfuse_ckpt, policy_ckpt=None, device="cpu")
    states, actions, rewards, next_states, dones, all_rew_mat = [], [], [], [], [], []
    rng = np.random.default_rng(123)

    for ep in episodes:
        wm_engine._step_buf.clear()
        ep_s: List[np.ndarray] = []
        ep_r_mat: List[np.ndarray] = []
        esc_so_far = 0
        for r in ep:
            imu = IMUStatus(**r["imu_status"])
            geo = GeoStatus(**r["geo_status"])
            vec10 = np.asarray(r["imu_vec10"], dtype=np.float32)
            vlm_s = None if imu.blur_gate_blocked else r.get("vlm_scene")
            ana = eng.evaluate(imu, geo, r.get("vlm_scene"))
            dec = wm_engine.step(imu, vec10, geo, vlm_s, 2.0, 0.5)
            lbl = r["labels"]
            true_risk = float(lbl["future_2s_risk"])
            true_dis = float(lbl["target_disagreement"])

            s_vec = build_policy_state_vec(
                risk_prob=dec.risk_prob,
                disagreement=dec.disagreement,
                u_imu=imu.u_imu,
                u_geo=geo.u_geo,
                u_sem=dec.u_sem,
                front_lidar_m=geo.sectors_m.get("front"),
                dist_since_vlm_m=0.5,
                human_budget_used_frac=min(1.0, esc_so_far / 10.0),
            )
            r_vec = np.array(
                [
                    score_action_counterfactual_reward(a, true_risk, true_dis, ana.conflict_type, imu, geo)
                    for a in range(len(OVERSIGHT_ACTIONS))
                ],
                dtype=np.float32,
            )
            ep_s.append(s_vec)
            ep_r_mat.append(r_vec)

        # Include all 6 counterfactual action branches per state so Q(s, a) learns calibrated expected utility
        for t in range(len(ep_s)):
            best_a = int(np.argmax(ep_r_mat[t]))
            for a_try in range(len(OVERSIGHT_ACTIONS)):
                states.append(ep_s[t])
                actions.append(a_try)
                rewards.append(ep_r_mat[t][a_try])
                nxt = ep_s[min(t + 1, len(ep_s) - 1)]
                next_states.append(nxt)
                dones.append(1.0 if t == len(ep_s) - 1 else 0.0)
                all_rew_mat.append(ep_r_mat[t])
            if OVERSIGHT_ACTIONS[best_a] == "ESCALATE_TO_HUMAN" and rng.random() < 0.25:
                esc_so_far += 1

    return (
        np.stack(states).astype(np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(rewards, dtype=np.float32),
        np.stack(next_states).astype(np.float32),
        np.asarray(dones, dtype=np.float32),
    )


class LinUCBBandit:
    """Lightweight Ridge/LinUCB contextual bandit baseline for conference comparison."""

    def __init__(self, state_dim: int = POLICY_STATE_DIM, num_actions: int = len(OVERSIGHT_ACTIONS), alpha: float = 0.25) -> None:
        self.num_actions = num_actions
        self.alpha = alpha
        self.A = [np.eye(state_dim, dtype=np.float64) for _ in range(num_actions)]
        self.b = [np.zeros(state_dim, dtype=np.float64) for _ in range(num_actions)]

    def update(self, s: np.ndarray, a: int, r: float) -> None:
        x = np.asarray(s, dtype=np.float64)
        self.A[a] += np.outer(x, x)
        self.b[a] += float(r) * x

    def predict_action(self, s: np.ndarray) -> int:
        x = np.asarray(s, dtype=np.float64)
        scores = []
        for a in range(self.num_actions):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            scores.append(float(theta @ x))
        return int(np.argmax(scores))


def train_oversight_policy(
    episodes: Sequence[Sequence[Dict[str, Any]]],
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 2e-3,
    cql_alpha: float = 0.02,
    gamma: float = 0.0,
    device: str = "cpu",
    out_ckpt: Path = REPO_ROOT / "checkpoints" / "oversight_policy.pt",
    cogfuse_ckpt: Path | None = None,
) -> Dict[str, Any]:
    torch.manual_seed(42)
    np.random.seed(42)
    if device == "cpu":
        torch.set_num_threads(2)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(episodes))
    shuffled = [episodes[int(i)] for i in perm]
    val_n = max(1, len(shuffled) // 5)
    train_eps = shuffled[:-val_n] if len(shuffled) > 1 else shuffled
    val_eps = shuffled[-val_n:]

    s, a, r, ns, d = build_offline_rl_dataset(train_eps, cogfuse_ckpt=cogfuse_ckpt)
    dev = torch.device(device)
    q_net = OversightPolicyNet().to(dev)
    target_net = OversightPolicyNet().to(dev)
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.AdamW(q_net.parameters(), lr=lr, weight_decay=1e-4)

    bandit = LinUCBBandit()
    for si, ai, ri in zip(s, a, r):
        bandit.update(si, int(ai), float(ri))

    ds = TensorDataset(
        torch.from_numpy(s),
        torch.from_numpy(a),
        torch.from_numpy(r),
        torch.from_numpy(ns),
        torch.from_numpy(d),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    t0 = time.perf_counter()
    for ep in range(epochs):
        q_net.train()
        for bs, ba, br, bns, bd in loader:
            bs, ba, br, bns, bd = bs.to(dev), ba.to(dev), br.to(dev), bns.to(dev), bd.to(dev)
            q_all = q_net(bs)
            q_taken = q_all.gather(1, ba.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_best = q_net(bns).argmax(dim=1, keepdim=True)
                q_next = target_net(bns).gather(1, next_best).squeeze(1)
                td_target = br + gamma * (1.0 - bd) * q_next

            bellman_loss = F.smooth_l1_loss(q_taken, td_target)
            # Conservative Q-Learning (CQL) penalty prevents overestimating unseen OOD actions
            cql_loss = (torch.logsumexp(q_all, dim=1) - q_taken).mean()
            loss = bellman_loss + cql_alpha * cql_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

        if (ep + 1) % 5 == 0:
            target_net.load_state_dict(q_net.state_dict())

    # Evaluate learned CQL-DQN vs LinUCB vs Always-Continue on validation episodes
    q_net.eval()
    eng = CrossModalDisagreementEngine()
    wm_eval = SomaCognitiveEngine(cogfuse_ckpt=cogfuse_ckpt, policy_ckpt=None, device="cpu")
    cql_rewards, bandit_rewards, naive_rewards = [], [], []
    action_counts = {name: 0 for name in OVERSIGHT_ACTIONS}

    for vep in val_eps:
        wm_eval._step_buf.clear()
        for row in vep:
            imu = IMUStatus(**row["imu_status"])
            geo = GeoStatus(**row["geo_status"])
            vec10 = np.asarray(row["imu_vec10"], dtype=np.float32)
            vlm_s = None if imu.blur_gate_blocked else row.get("vlm_scene")
            ana = eng.evaluate(imu, geo, row.get("vlm_scene"))
            dec = wm_eval.step(imu, vec10, geo, vlm_s, 2.0, 0.5)
            lbl = row["labels"]
            tr_r, tr_d = float(lbl["future_2s_risk"]), float(lbl["target_disagreement"])
            sv = build_policy_state_vec(dec.risk_prob, dec.disagreement, imu.u_imu, geo.u_geo, dec.u_sem, geo.sectors_m.get("front"), 0.5, 0.1)

            with torch.no_grad():
                a_cql = int(q_net(torch.from_numpy(sv).unsqueeze(0).to(dev))[0].argmax().item())
            a_ban = bandit.predict_action(sv)

            action_counts[OVERSIGHT_ACTIONS[a_cql]] += 1
            cql_rewards.append(score_action_counterfactual_reward(a_cql, tr_r, tr_d, ana.conflict_type, imu, geo))
            bandit_rewards.append(score_action_counterfactual_reward(a_ban, tr_r, tr_d, ana.conflict_type, imu, geo))
            naive_rewards.append(score_action_counterfactual_reward(0, tr_r, tr_d, ana.conflict_type, imu, geo))

    metrics = {
        "train_transitions": int(s.shape[0]),
        "val_mean_reward_cql_dqn": round(float(np.mean(cql_rewards)), 4),
        "val_mean_reward_linucb": round(float(np.mean(bandit_rewards)), 4),
        "val_mean_reward_naive_continue": round(float(np.mean(naive_rewards)), 4),
        "val_action_distribution": action_counts,
        "train_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_ckpt = Path(out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": q_net.state_dict(), "metrics": metrics}, out_ckpt)
    out_ckpt.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SOMA-Fuse Offline CQL-DQN Oversight Policy")
    p.add_argument("--data", nargs="*", default=[], help="Episode JSONL file(s) or dataset folder(s)")
    p.add_argument("--synthetic-demo", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cogfuse-ckpt", default=str(REPO_ROOT / "checkpoints" / "cogfuse_world_model.pt"))
    p.add_argument("--out", default=str(REPO_ROOT / "checkpoints" / "oversight_policy.pt"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    episodes = load_episodes([Path(x) for x in args.data]) if args.data else []
    if not episodes or args.synthetic_demo:
        print("Using synthetic Go2 benchmark episodes for Offline CQL-DQN policy training...")
        episodes.extend(generate_synthetic_episodes(num_episodes_per_scenario=6))

    ck = Path(args.cogfuse_ckpt) if Path(args.cogfuse_ckpt).exists() else None
    metrics = train_oversight_policy(episodes, epochs=args.epochs, device=args.device, out_ckpt=Path(args.out), cogfuse_ckpt=ck)
    print(f"Saved OversightPolicyNet -> {args.out}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
