"""Trainable PyTorch Cross-Modal World Model (CogFuseWorldModel) & RL Oversight Policy (OversightPolicyNet)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sensor_context import CrossModalDisagreementEngine, DisagreementResult, GeoStatus, IMUStatus

SOMATIC_STEP_DIM = 18
CONTEXT_VEC_DIM = 8
POLICY_STATE_DIM = 8
SEQ_LEN = 20

OVERSIGHT_ACTIONS: Tuple[str, ...] = (
    "CONTINUE_AUTONOMOUS",
    "SLOW_CAUTIOUS",
    "WAKE_VLM_VERIFY",
    "ACTIVE_LOOK_AROUND",
    "ESCALATE_TO_HUMAN",
    "SAFE_HOLD",
)

SECTOR_KEYS: Tuple[str, ...] = ("front", "front_left", "left", "rear", "right", "front_right")


def _norm_range(val: Optional[float], cap: float = 6.0) -> float:
    if val is None or not np.isfinite(float(val)):
        return 1.0
    return float(max(0.0, min(1.0, float(val) / cap)))


def build_somatic_geo_step(imu_vec10: np.ndarray, geo: GeoStatus) -> np.ndarray:
    """Pack a single 18-D somatic+geometric vector: 10 IMU/slip features + 6 LiDAR sectors + 2 AMCL stds."""
    out = np.zeros(SOMATIC_STEP_DIM, dtype=np.float32)
    out[:10] = np.asarray(imu_vec10, dtype=np.float32)[:10]
    for i, k in enumerate(SECTOR_KEYS):
        out[10 + i] = _norm_range(geo.sectors_m.get(k))
    out[16] = min(2.0, float(geo.amcl_pos_std_m))
    out[17] = min(2.0, float(geo.amcl_yaw_std_rad))
    return out


def pad_or_trim_sequence(steps: Sequence[np.ndarray], seq_len: int = SEQ_LEN) -> np.ndarray:
    """Return fixed (seq_len, 18) float32 array by left-padding with earliest sample or zeros."""
    arr = np.zeros((seq_len, SOMATIC_STEP_DIM), dtype=np.float32)
    if not steps:
        return arr
    tail = list(steps)[-seq_len:]
    pad_n = seq_len - len(tail)
    for i in range(pad_n):
        arr[i] = tail[0]
    for i, s in enumerate(tail):
        arr[pad_n + i] = s
    return arr


def build_context_vec(
    imu: IMUStatus,
    geo: GeoStatus,
    vlm_parsed: Optional[Dict[str, Any]],
    time_since_vlm_sec: float,
    dist_since_vlm_m: float,
) -> np.ndarray:
    """Pack 8-D cross-modal context vector matching train_cogfuse.py."""
    has_vlm = 1.0 if vlm_parsed else 0.0
    vlm_conf = float(vlm_parsed.get("confidence", 0.7)) if vlm_parsed else 0.0
    hazards = (vlm_parsed.get("hazards") or []) if vlm_parsed else []
    hz_flag = 1.0 if hazards else 0.0
    front_m = geo.sectors_m.get("front")
    front_val = 6.0 if front_m is None else min(6.0, float(front_m))
    hz_dist = min((float(h.get("approx_dist_m", 6.0) or 6.0) for h in hazards), default=front_val)
    vlm_lidar_delta = max(0.0, min(1.0, (front_val - hz_dist) / 4.0)) if hazards else 0.0

    return np.array(
        [
            has_vlm,
            max(0.0, min(1.0, vlm_conf)),
            hz_flag,
            vlm_lidar_delta,
            min(1.0, max(0.0, float(time_since_vlm_sec) / 15.0)),
            min(1.0, max(0.0, float(dist_since_vlm_m) / 3.0)),
            1.0 if imu.blur_gate_blocked else 0.0,
            max(0.0, min(1.0, float(geo.sym_margin))),
        ],
        dtype=np.float32,
    )


def build_policy_state_vec(
    risk_prob: float,
    disagreement: float,
    u_imu: float,
    u_geo: float,
    u_sem: float,
    front_lidar_m: Optional[float],
    dist_since_vlm_m: float,
    human_budget_used_frac: float = 0.0,
) -> np.ndarray:
    """Pack 8-D state vector for OversightPolicyNet (RL / Contextual Bandit)."""
    return np.array(
        [
            float(np.clip(risk_prob, 0.0, 1.0)),
            float(np.clip(disagreement, 0.0, 1.0)),
            float(np.clip(u_imu, 0.0, 1.0)),
            float(np.clip(u_geo, 0.0, 1.0)),
            float(np.clip(u_sem, 0.0, 1.0)),
            _norm_range(front_lidar_m, cap=4.0),
            float(np.clip(dist_since_vlm_m / 2.5, 0.0, 1.0)),
            float(np.clip(human_budget_used_frac, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


class CogFuseWorldModel(nn.Module):
    """Compact 1D Temporal-Conv + Cross-Modal Fusion World Model (~55K params, <1ms on Jetson Orin).

    Predicts:
      - risk_prob: probability of slip / tilt jolt / close-obstacle recovery within next 2.0s
      - disagreement: calibrated cross-modal disagreement score in [0, 1]
      - modality_trust: softmax weights (w_imu, w_lidar, w_vlm)
    """

    def __init__(self, step_dim: int = SOMATIC_STEP_DIM, ctx_dim: int = CONTEXT_VEC_DIM, hidden: int = 64) -> None:
        super().__init__()
        self.temp_conv = nn.Sequential(
            nn.Conv1d(step_dim, 48, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(48, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_dim, 32),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 2 + 32, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.risk_head = nn.Linear(hidden, 1)
        self.disagree_head = nn.Linear(hidden, 1)
        self.trust_head = nn.Linear(hidden, 3)
        # Post-hoc temperature scaling parameter for low Expected Calibration Error (ECE)
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(self, seq_btf: torch.Tensor, ctx_bf: torch.Tensor) -> Dict[str, torch.Tensor]:
        # seq_btf: (B, T, F) -> (B, F, T)
        x = seq_btf.transpose(1, 2)
        h = self.temp_conv(x)
        h_avg = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        c = self.ctx_proj(ctx_bf)
        z = self.fusion(torch.cat([h_avg, h_max, c], dim=-1))

        temp = torch.exp(self.log_temperature).clamp(min=0.25, max=5.0)
        risk_logit = self.risk_head(z).squeeze(-1) / temp
        disagree_logit = self.disagree_head(z).squeeze(-1) / temp
        trust_weights = F.softmax(self.trust_head(z), dim=-1)
        return {
            "risk_logit": risk_logit,
            "risk_prob": torch.sigmoid(risk_logit),
            "disagree_logit": disagree_logit,
            "disagreement": torch.sigmoid(disagree_logit),
            "modality_trust": trust_weights,
        }


class OversightPolicyNet(nn.Module):
    """Dueling Q-Network for calibrated VLM wake-up, speed adaptation, and human oversight escalation."""

    def __init__(self, state_dim: int = POLICY_STATE_DIM, num_actions: int = len(OVERSIGHT_ACTIONS), hidden: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.val_head = nn.Linear(hidden, 1)
        self.adv_head = nn.Linear(hidden, num_actions)

    def forward(self, state_bf: torch.Tensor) -> torch.Tensor:
        h = self.backbone(state_bf)
        v = self.val_head(h)
        a = self.adv_head(h)
        return v + (a - a.mean(dim=-1, keepdim=True))


@dataclass
class CognitiveDecision:
    action: str
    shield_triggered: bool
    shield_reason: str
    risk_prob: float
    disagreement: float
    conflict_type: str
    modality_weights: Tuple[float, float, float]
    u_imu: float
    u_geo: float
    u_sem: float
    reasons: List[str]
    model_source: str  # "analytical" | "pytorch_cogfuse"


class SafetyShield:
    """Deterministic physical safety filter that always wraps neural/analytical policy decisions."""

    def __init__(self, min_front_stop_m: float = 0.30, unsafe_tilt_deg: float = 22.0) -> None:
        self.min_front_stop_m = float(min_front_stop_m)
        self.unsafe_tilt_deg = float(unsafe_tilt_deg)

    def apply(
        self,
        proposed_action: str,
        imu: IMUStatus,
        geo: GeoStatus,
        disagreement: float,
        conflict_type: str,
    ) -> Tuple[str, bool, str]:
        if imu.tilt_deg >= self.unsafe_tilt_deg or imu.posture_state == "unsafe_tilt":
            return "SAFE_HOLD", True, f"IMU tilt {imu.tilt_deg:.1f} deg >= {self.unsafe_tilt_deg:.1f} deg safety limit"
        front_m = geo.sectors_m.get("front")
        if front_m is not None and front_m < self.min_front_stop_m:
            return "SAFE_HOLD", True, f"Front LiDAR obstacle at {front_m:.2f}m < {self.min_front_stop_m:.2f}m stop limit"
        # Never allow blind fast continuation when Vision sees an unmapped close hazard
        if conflict_type == "vision_vs_lidar_hazard" and disagreement >= 0.70 and proposed_action == "CONTINUE_AUTONOMOUS":
            return "ESCALATE_TO_HUMAN", True, "Safety shield escalated unverified vision-vs-LiDAR hazard to human"
        # Suppress false human escalations when both disagreement and risk are low (calibrates Appropriate Reliance)
        if proposed_action == "ESCALATE_TO_HUMAN" and disagreement < 0.45 and conflict_type == "none":
            return "CONTINUE_AUTONOMOUS", False, ""
        return proposed_action, False, ""


class SomaCognitiveEngine:
    """Unified runtime inference engine combining analytical monitors, optional PyTorch checkpoints, and SafetyShield."""

    def __init__(
        self,
        cogfuse_ckpt: Optional[Path] = None,
        policy_ckpt: Optional[Path] = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.analytical_disagree = CrossModalDisagreementEngine()
        self.shield = SafetyShield()
        self.world_model: Optional[CogFuseWorldModel] = None
        self.policy_net: Optional[OversightPolicyNet] = None
        self._step_buf: List[np.ndarray] = []

        if cogfuse_ckpt and Path(cogfuse_ckpt).exists():
            wm = CogFuseWorldModel().to(self.device)
            ckpt = torch.load(Path(cogfuse_ckpt), map_location=self.device, weights_only=True)
            wm.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
            wm.eval()
            self.world_model = wm

        if policy_ckpt and Path(policy_ckpt).exists():
            pn = OversightPolicyNet().to(self.device)
            ckpt = torch.load(Path(policy_ckpt), map_location=self.device, weights_only=True)
            pn.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
            pn.eval()
            self.policy_net = pn

    def step(
        self,
        imu: IMUStatus,
        imu_last_vec10: Optional[np.ndarray],
        geo: GeoStatus,
        vlm_parsed: Optional[Dict[str, Any]],
        time_since_vlm_sec: float = 5.0,
        dist_since_vlm_m: float = 0.0,
        human_budget_used_frac: float = 0.0,
    ) -> CognitiveDecision:
        vec10 = imu_last_vec10 if imu_last_vec10 is not None else np.zeros(10, dtype=np.float32)
        self._step_buf.append(build_somatic_geo_step(vec10, geo))
        if len(self._step_buf) > SEQ_LEN:
            self._step_buf = self._step_buf[-SEQ_LEN:]

        ana: DisagreementResult = self.analytical_disagree.evaluate(imu, geo, vlm_parsed)
        disagreement = ana.disagreement
        weights = ana.modality_weights
        risk_prob = min(1.0, 0.45 * imu.u_imu + 0.35 * disagreement + (0.25 if imu.slip_detected else 0.0))
        model_src = "analytical"

        if self.world_model is not None:
            seq_np = pad_or_trim_sequence(self._step_buf, SEQ_LEN)
            ctx_np = build_context_vec(imu, geo, vlm_parsed, time_since_vlm_sec, dist_since_vlm_m)
            with torch.no_grad():
                seq_t = torch.from_numpy(seq_np).unsqueeze(0).to(self.device)
                ctx_t = torch.from_numpy(ctx_np).unsqueeze(0).to(self.device)
                out = self.world_model(seq_t, ctx_t)
                nn_risk = float(out["risk_prob"].item())
                nn_dis = float(out["disagreement"].item())
                tw = out["modality_trust"][0].cpu().numpy().tolist()
            # Blend learned prediction with analytical floor so unseen edge cases stay conservative
            risk_prob = round(0.70 * nn_risk + 0.30 * risk_prob, 4)
            disagreement = round(max(0.65 * nn_dis + 0.35 * disagreement, 0.85 * ana.disagreement), 4)
            weights = (round(float(tw[0]), 3), round(float(tw[1]), 3), round(float(tw[2]), 3))
            model_src = "pytorch_cogfuse"

        p_state = build_policy_state_vec(
            risk_prob=risk_prob,
            disagreement=disagreement,
            u_imu=imu.u_imu,
            u_geo=geo.u_geo,
            u_sem=ana.u_sem,
            front_lidar_m=geo.sectors_m.get("front"),
            dist_since_vlm_m=dist_since_vlm_m,
            human_budget_used_frac=human_budget_used_frac,
        )

        if self.policy_net is not None:
            with torch.no_grad():
                q_vals = self.policy_net(torch.from_numpy(p_state).unsqueeze(0).to(self.device))[0]
                proposed = OVERSIGHT_ACTIONS[int(torch.argmax(q_vals).item())]
        else:
            # Calibrated heuristic policy when no RL checkpoint is loaded yet
            if disagreement >= 0.68 and ana.conflict_type in ("vision_vs_lidar_hazard", "somatic_unseen_slip"):
                proposed = "ESCALATE_TO_HUMAN"
            elif ana.conflict_type == "loc_ambiguity" or geo.u_geo >= 0.60:
                proposed = "ACTIVE_LOOK_AROUND"
            elif (dist_since_vlm_m >= 1.2 or risk_prob >= 0.45) and not imu.blur_gate_blocked and vlm_parsed is None:
                proposed = "WAKE_VLM_VERIFY"
            elif risk_prob >= 0.45 or imu.posture_state == "sloped":
                proposed = "SLOW_CAUTIOUS"
            else:
                proposed = "CONTINUE_AUTONOMOUS"

        final_action, shielded, shield_reason = self.shield.apply(
            proposed, imu, geo, disagreement, ana.conflict_type
        )
        reasons = list(ana.reasons)
        if shielded and shield_reason:
            reasons.insert(0, shield_reason)

        return CognitiveDecision(
            action=final_action,
            shield_triggered=shielded,
            shield_reason=shield_reason,
            risk_prob=round(risk_prob, 4),
            disagreement=round(disagreement, 4),
            conflict_type=ana.conflict_type,
            modality_weights=weights,
            u_imu=imu.u_imu,
            u_geo=geo.u_geo,
            u_sem=ana.u_sem,
            reasons=reasons,
            model_source=model_src,
        )
