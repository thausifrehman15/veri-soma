#!/usr/bin/env python3
"""Train Model 1A: Self-Supervised CogFuseWorldModel (Risk + Disagreement + Modality Trust + ECE Calibration)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset_utils import compute_ece, episodes_to_cogfuse_tensors, generate_synthetic_episodes, load_episodes
from vlm.cogfuse_model import CogFuseWorldModel


def train_cogfuse_model(
    episodes,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 2e-3,
    device: str = "cpu",
    out_ckpt: Path = REPO_ROOT / "checkpoints" / "cogfuse_world_model.pt",
) -> Dict[str, float]:
    torch.manual_seed(42)
    np.random.seed(42)
    if device == "cpu":
        torch.set_num_threads(2)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(episodes))
    shuffled = [episodes[int(i)] for i in perm]
    n_ep = len(shuffled)
    val_count = max(1, n_ep // 5)
    train_eps = shuffled[:-val_count] if n_ep > 1 else shuffled
    val_eps = shuffled[-val_count:]

    tr_s, tr_c, tr_r, tr_d, tr_t = episodes_to_cogfuse_tensors(train_eps)
    va_s, va_c, va_r, va_d, va_t = episodes_to_cogfuse_tensors(val_eps)

    dev = torch.device(device)
    model = CogFuseWorldModel().to(dev)
    # Optimize network weights first (keep log_temperature fixed during main training)
    backbone_params = [p for n, p in model.named_parameters() if n != "log_temperature"]
    opt = torch.optim.AdamW(backbone_params, lr=lr, weight_decay=1e-4)

    ds = TensorDataset(
        torch.from_numpy(tr_s),
        torch.from_numpy(tr_c),
        torch.from_numpy(tr_r),
        torch.from_numpy(tr_d),
        torch.from_numpy(tr_t),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    bce = nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for b_seq, b_ctx, b_risk, b_dis, b_trust in loader:
            b_seq, b_ctx = b_seq.to(dev), b_ctx.to(dev)
            b_risk, b_dis, b_trust = b_risk.to(dev), b_dis.to(dev), b_trust.to(dev)
            opt.zero_grad()
            out = model(b_seq, b_ctx)
            loss_risk = bce(out["risk_logit"], b_risk)
            loss_dis = bce(out["disagree_logit"], b_dis)
            loss_trust = F.mse_loss(out["modality_trust"], b_trust)
            loss = loss_risk + 0.8 * loss_dis + 0.5 * loss_trust
            loss.backward()
            opt.step()

    model.eval()
    va_seq_t = torch.from_numpy(va_s).to(dev)
    va_ctx_t = torch.from_numpy(va_c).to(dev)
    va_risk_t = torch.from_numpy(va_r).to(dev)

    with torch.no_grad():
        pre_probs = model(va_seq_t, va_ctx_t)["risk_prob"].cpu().numpy()
    ece_before = compute_ece(pre_probs, va_r)

    # Post-hoc temperature scaling on validation split to calibrate risk probabilities
    temp_opt = torch.optim.Adam([model.log_temperature], lr=0.05)
    for _ in range(40):
        temp_opt.zero_grad()
        cal_loss = bce(model(va_seq_t, va_ctx_t)["risk_logit"], va_risk_t)
        cal_loss.backward()
        temp_opt.step()

    with torch.no_grad():
        val_out = model(va_seq_t, va_ctx_t)
        post_probs = val_out["risk_prob"].cpu().numpy()
        val_dis = val_out["disagreement"].cpu().numpy()

    ece_after = compute_ece(post_probs, va_r)
    preds = (post_probs >= 0.5).astype(np.float32)
    acc = float(np.mean(preds == va_r))
    brier = float(np.mean((post_probs - va_r) ** 2))
    dis_mae = float(np.mean(np.abs(val_dis - va_d)))
    n_params = sum(p.numel() for p in model.parameters())

    out_ckpt = Path(out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "train_samples": int(tr_s.shape[0]),
        "val_samples": int(va_s.shape[0]),
        "num_parameters": int(n_params),
        "val_risk_accuracy": round(acc, 4),
        "val_brier_score": round(brier, 4),
        "val_disagreement_mae": round(dis_mae, 4),
        "ece_before_temp_scaling": ece_before,
        "ece_after_temp_scaling": ece_after,
        "learned_temperature": round(float(torch.exp(model.log_temperature).item()), 4),
        "train_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    torch.save({"model_state_dict": model.state_dict(), "metrics": metrics}, out_ckpt)
    out_ckpt.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SOMA-Fuse CogFuseWorldModel (PyTorch)")
    p.add_argument("--data", nargs="*", default=[], help="Episode JSONL file(s) or dataset folder(s)")
    p.add_argument("--synthetic-demo", action="store_true", help="Train on generated synthetic Go2 benchmark episodes")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=str(REPO_ROOT / "checkpoints" / "cogfuse_world_model.pt"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    episodes = load_episodes([Path(x) for x in args.data]) if args.data else []
    if not episodes or args.synthetic_demo:
        print("Using synthetic multi-scenario Go2 benchmark episodes (pass --data datasets/ for real robot logs)...")
        episodes.extend(generate_synthetic_episodes(num_episodes_per_scenario=6))

    metrics = train_cogfuse_model(
        episodes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        out_ckpt=Path(args.out),
    )
    print(f"Saved CogFuseWorldModel -> {args.out}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
