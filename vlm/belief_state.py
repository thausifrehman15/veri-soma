"""Probabilistic Bayesian log-odds belief state for VERI-SOMA Level 2 semantic fusion.

Maintains persistent per-door and per-object beliefs in map coordinates, updated incrementally
from asynchronous VLM detections (projected via LiDAR range) and LiDAR geometry evidence,
weighted by localization confidence (loc_conf) and motion blur gating.

Key design invariants:
  - A single noisy VLM frame cannot flip a door from unsure (0.5) to ENTER (>0.8) or glass cancel.
  - LiDAR free-space / gap readings NEVER erase a glass-door belief (glass fools 2D LiDAR).
  - Low localization confidence or high-angular-rate motion blur dampens evidence weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple


def _logit(p: float) -> float:
    p_clamped = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p_clamped / (1.0 - p_clamped))


def _sigmoid(x: float) -> float:
    x_clamped = max(-12.0, min(12.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def compute_vlm_staleness_scale(
    capture_age_sec: float,
    disp_m: float,
    dyaw_deg: float,
    *,
    max_age_sec: float = 5.0,
    max_disp_m: float = 1.5,
    max_dyaw_deg: float = 40.0,
) -> Tuple[float, bool]:
    """Down-weight stale VLM frames when Go2 moved/turned significantly during inference.

    Returns (confidence_scale, is_stale). Stale frames are scaled to 0.35x and MUST NOT
    stamp new lethal virtual walls onto /go2/fused_map.
    """
    is_stale = (
        float(capture_age_sec) > float(max_age_sec)
        or float(disp_m) > float(max_disp_m)
        or abs(float(dyaw_deg)) > float(max_dyaw_deg)
    )
    return (0.35, True) if is_stale else (1.0, False)


@dataclass
class DoorBelief:
    """Persistent Bayesian log-odds belief for a doorway in map coordinates."""

    door_id: str
    xy: Tuple[float, float]
    approach_xy: Optional[Tuple[float, float]] = None
    log_odds_open: float = 0.0            # prior p_open = 0.50
    log_odds_glass: float = -1.386294     # prior p_glass = 0.20
    n_obs: int = 0
    n_vlm_obs: int = 0
    n_lidar_obs: int = 0
    last_vlm_state: str = ""
    last_lidar_sees_gap: Optional[bool] = None
    last_updated_unix: float = 0.0
    viewpoints_xy: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def p_open(self) -> float:
        return round(_sigmoid(self.log_odds_open), 4)

    @property
    def p_glass(self) -> float:
        return round(_sigmoid(self.log_odds_glass), 4)

    @property
    def distinct_viewpoints(self) -> int:
        return len(self.viewpoints_xy)

    def update(
        self,
        *,
        vlm_state: Optional[str] = None,
        vlm_conf: float = 0.0,
        lidar_sees_gap: Optional[bool] = None,
        loc_conf: float = 1.0,
        blur_blocked: bool = False,
        robot_xy: Optional[Tuple[float, float]] = None,
        now_unix: Optional[float] = None,
    ) -> None:
        """Apply one incremental log-odds evidence update from VLM and/or LiDAR."""
        now_u = float(now_unix) if now_unix is not None else time.time()
        w_loc = max(0.10, min(1.0, float(loc_conf)))
        w_blur = 0.20 if blur_blocked else 1.0
        vc = max(0.05, min(1.0, float(vlm_conf))) if vlm_state else 0.0
        w_vlm = w_loc * w_blur * vc

        got_any = False
        st = (vlm_state or "").strip().lower()
        if st in ("open", "open_door"):
            self.log_odds_open += 1.35 * w_vlm
            # Clear open doorway with non-glass visual evidence gently lowers glass prior
            self.log_odds_glass -= 0.45 * w_vlm
            self.n_vlm_obs += 1
            self.last_vlm_state = "open"
            got_any = True
        elif st in ("closed", "closed_door"):
            self.log_odds_open -= 1.50 * w_vlm
            self.n_vlm_obs += 1
            self.last_vlm_state = "closed"
            got_any = True
        elif st in ("glass", "glass_door", "glass_closed", "glass_barrier"):
            self.log_odds_open -= 1.50 * w_vlm
            self.log_odds_glass += 2.10 * w_vlm
            self.n_vlm_obs += 1
            self.last_vlm_state = "glass"
            got_any = True
        elif st in ("glass_open",):
            # Explicit glass panel spotted even if partially open: stay cautious
            self.log_odds_glass += 1.20 * w_vlm
            self.n_vlm_obs += 1
            self.last_vlm_state = "glass"
            got_any = True

        if lidar_sees_gap is not None:
            if lidar_sees_gap:
                # LiDAR sees a gap: moderate evidence for open, NEVER reduces p_glass (glass fools LiDAR!)
                self.log_odds_open += 0.55 * w_loc
                if st in ("glass", "glass_door", "glass_closed", "glass_barrier"):
                    # Classic glass signature: VLM sees glass while LiDAR sees free space!
                    self.log_odds_glass += 0.45 * w_vlm
            else:
                # Solid LiDAR wall across the doorway: strong evidence against open
                self.log_odds_open -= 0.95 * w_loc
            self.n_lidar_obs += 1
            self.last_lidar_sees_gap = bool(lidar_sees_gap)
            got_any = True

        if got_any:
            self.log_odds_open = max(-6.0, min(6.0, self.log_odds_open))
            self.log_odds_glass = max(-6.0, min(6.0, self.log_odds_glass))
            self.n_obs += 1
            self.last_updated_unix = now_u
            if robot_xy is not None:
                rx, ry = float(robot_xy[0]), float(robot_xy[1])
                if all(math.hypot(rx - vx, ry - vy) >= 0.35 for vx, vy in self.viewpoints_xy):
                    self.viewpoints_xy.append((round(rx, 3), round(ry, 3)))
                    if len(self.viewpoints_xy) > 8:
                        self.viewpoints_xy = self.viewpoints_xy[-8:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "door_id": self.door_id,
            "xy": [round(float(self.xy[0]), 3), round(float(self.xy[1]), 3)],
            "approach_xy": (
                [round(float(self.approach_xy[0]), 3), round(float(self.approach_xy[1]), 3)]
                if self.approach_xy is not None
                else None
            ),
            "p_open": self.p_open,
            "p_glass": self.p_glass,
            "log_odds_open": round(self.log_odds_open, 4),
            "log_odds_glass": round(self.log_odds_glass, 4),
            "n_obs": int(self.n_obs),
            "n_vlm_obs": int(self.n_vlm_obs),
            "n_lidar_obs": int(self.n_lidar_obs),
            "last_vlm_state": self.last_vlm_state,
            "last_lidar_sees_gap": self.last_lidar_sees_gap,
            "distinct_viewpoints": self.distinct_viewpoints,
            "last_updated_unix": round(self.last_updated_unix, 2),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DoorBelief":
        xy_raw = d.get("xy") or [0.0, 0.0]
        app_raw = d.get("approach_xy")
        lo_open = d.get("log_odds_open")
        lo_glass = d.get("log_odds_glass")
        if lo_open is None and "p_open" in d:
            lo_open = _logit(float(d["p_open"]))
        if lo_glass is None and "p_glass" in d:
            lo_glass = _logit(float(d["p_glass"]))
        return cls(
            door_id=str(d.get("door_id", "door_0")),
            xy=(float(xy_raw[0]), float(xy_raw[1])),
            approach_xy=(float(app_raw[0]), float(app_raw[1])) if app_raw and len(app_raw) >= 2 else None,
            log_odds_open=float(lo_open if lo_open is not None else 0.0),
            log_odds_glass=float(lo_glass if lo_glass is not None else -1.386294),
            n_obs=int(d.get("n_obs", 0)),
            n_vlm_obs=int(d.get("n_vlm_obs", 0)),
            n_lidar_obs=int(d.get("n_lidar_obs", 0)),
            last_vlm_state=str(d.get("last_vlm_state", "")),
            last_lidar_sees_gap=d.get("last_lidar_sees_gap"),
            last_updated_unix=float(d.get("last_updated_unix", 0.0)),
        )


@dataclass
class ObjectBelief:
    """Persistent Bayesian log-odds belief for a semantic object in map coordinates."""

    object_id: str
    label: str
    category: str
    xy: Tuple[float, float]
    log_odds_exists: float = -0.4055      # prior p_exists = 0.40
    n_obs: int = 0
    dist_source: str = "lidar_fused"
    last_updated_unix: float = 0.0

    @property
    def p_exists(self) -> float:
        return round(_sigmoid(self.log_odds_exists), 4)

    def update(
        self,
        *,
        xy: Tuple[float, float],
        vlm_conf: float,
        loc_conf: float = 1.0,
        blur_blocked: bool = False,
        dist_source: str = "lidar_fused",
        now_unix: Optional[float] = None,
    ) -> None:
        now_u = float(now_unix) if now_unix is not None else time.time()
        w_loc = max(0.10, min(1.0, float(loc_conf)))
        w_blur = 0.20 if blur_blocked else 1.0
        w_src = 1.0 if dist_source == "lidar_fused" else 0.45
        w = w_loc * w_blur * w_src * max(0.05, min(1.0, float(vlm_conf)))

        self.log_odds_exists = max(-5.0, min(6.0, self.log_odds_exists + 1.60 * w))
        alpha = min(0.50, max(0.15, w / max(1.0, self.n_obs + 1.0)))
        self.xy = (
            round((1.0 - alpha) * self.xy[0] + alpha * float(xy[0]), 3),
            round((1.0 - alpha) * self.xy[1] + alpha * float(xy[1]), 3),
        )
        if dist_source == "lidar_fused":
            self.dist_source = "lidar_fused"
        self.n_obs += 1
        self.last_updated_unix = now_u

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "label": self.label,
            "category": self.category,
            "xy": [round(float(self.xy[0]), 3), round(float(self.xy[1]), 3)],
            "p_exists": self.p_exists,
            "n_obs": int(self.n_obs),
            "dist_source": self.dist_source,
            "last_updated_unix": round(self.last_updated_unix, 2),
        }


class BeliefStore:
    """Spatial registry of persistent DoorBelief and ObjectBelief instances in map frame."""

    def __init__(
        self,
        *,
        door_merge_radius_m: float = 1.50,
        object_merge_radius_m: float = 1.00,
    ) -> None:
        self.door_merge_radius_m = float(door_merge_radius_m)
        self.object_merge_radius_m = float(object_merge_radius_m)
        self.doors: Dict[str, DoorBelief] = {}
        self.objects: Dict[str, ObjectBelief] = {}
        self._next_door_idx: int = 1
        self._next_obj_idx: int = 1

    def find_door_near(self, xy: Tuple[float, float], radius_m: Optional[float] = None) -> Optional[DoorBelief]:
        rad = float(radius_m) if radius_m is not None else self.door_merge_radius_m
        px, py = float(xy[0]), float(xy[1])
        best: Optional[DoorBelief] = None
        best_d = rad
        for b in self.doors.values():
            d = math.hypot(px - b.xy[0], py - b.xy[1])
            if d <= best_d:
                best_d = d
                best = b
        return best

    def update_door(
        self,
        *,
        xy: Tuple[float, float],
        vlm_state: Optional[str] = None,
        vlm_conf: float = 0.0,
        lidar_sees_gap: Optional[bool] = None,
        loc_conf: float = 1.0,
        blur_blocked: bool = False,
        robot_xy: Optional[Tuple[float, float]] = None,
        approach_xy: Optional[Tuple[float, float]] = None,
        now_unix: Optional[float] = None,
    ) -> DoorBelief:
        """Associate by map position and apply one Bayesian log-odds update."""
        px, py = float(xy[0]), float(xy[1])
        b = self.find_door_near((px, py))
        if b is None:
            did = f"door_{self._next_door_idx}"
            self._next_door_idx += 1
            b = DoorBelief(door_id=did, xy=(round(px, 3), round(py, 3)), approach_xy=approach_xy)
            self.doors[did] = b
        else:
            alpha = 0.30 if loc_conf >= 0.5 else 0.10
            b.xy = (
                round((1.0 - alpha) * b.xy[0] + alpha * px, 3),
                round((1.0 - alpha) * b.xy[1] + alpha * py, 3),
            )
            if approach_xy is not None and b.approach_xy is None:
                b.approach_xy = (round(float(approach_xy[0]), 3), round(float(approach_xy[1]), 3))

        b.update(
            vlm_state=vlm_state,
            vlm_conf=vlm_conf,
            lidar_sees_gap=lidar_sees_gap,
            loc_conf=loc_conf,
            blur_blocked=blur_blocked,
            robot_xy=robot_xy,
            now_unix=now_unix,
        )
        return b

    def update_object(
        self,
        *,
        label: str,
        category: str,
        xy: Tuple[float, float],
        vlm_conf: float,
        loc_conf: float = 1.0,
        blur_blocked: bool = False,
        dist_source: str = "lidar_fused",
        now_unix: Optional[float] = None,
    ) -> ObjectBelief:
        lbl = str(label or "").strip().lower()
        px, py = float(xy[0]), float(xy[1])
        best: Optional[ObjectBelief] = None
        best_d = self.object_merge_radius_m
        for obj in self.objects.values():
            if obj.label != lbl:
                continue
            d = math.hypot(px - obj.xy[0], py - obj.xy[1])
            if d <= best_d:
                best_d = d
                best = obj
        if best is None:
            oid = f"obj_{self._next_obj_idx}"
            self._next_obj_idx += 1
            best = ObjectBelief(
                object_id=oid,
                label=lbl,
                category=str(category or "furniture").strip().lower(),
                xy=(round(px, 3), round(py, 3)),
                dist_source=dist_source,
            )
            self.objects[oid] = best
        best.update(
            xy=(px, py),
            vlm_conf=vlm_conf,
            loc_conf=loc_conf,
            blur_blocked=blur_blocked,
            dist_source=dist_source,
            now_unix=now_unix,
        )
        return best

    def confirmed_glass_doors(self, p_glass_thresh: float = 0.60, min_vlm_obs: int = 2) -> List[DoorBelief]:
        return [
            b
            for b in self.doors.values()
            if b.p_glass > float(p_glass_thresh) and int(b.n_vlm_obs) >= int(min_vlm_obs)
        ]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "doors": [b.to_dict() for b in self.doors.values()],
            "objects": [o.to_dict() for o in self.objects.values() if o.p_exists >= 0.55],
        }
