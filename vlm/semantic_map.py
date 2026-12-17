"""Persistent Metric-Semantic-Hazard Office World Model (furniture, open/closed doors, people, room zones, hazards)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from ros2_rviz.go2_rviz_bridge import compute_station_approach_pose
from scripts.go2_goto_marker import resolve_safe_station_goal

PERSON_LABELS = {"person", "people", "human", "pedestrian", "man", "woman", "worker"}
DOOR_LABELS = {"door", "doorway", "glass_door", "office_door", "exit_door"}
DOOR_STATE_STALE_SEC = 180.0
DOOR_DISTINCT_POSE_MIN_M = 0.40
DOOR_CLOSE_RANGE_M = 1.50
DOOR_MID_RANGE_M = 3.00


def door_distance_confidence(dist_m: float) -> float:
    """Distance-weighted VLM door-state confidence: 1.0 (<1.5 m), 0.65 (1.5-3.0 m), 0.35 (>3.0 m)."""
    d = float(dist_m)
    if d < DOOR_CLOSE_RANGE_M:
        return 1.0
    if d <= DOOR_MID_RANGE_M:
        return 0.65
    return 0.35
TEMPORARY_LABELS = {"chair", "stool", "armchair", "trash_bin", "plant"}

ORDINAL_WORDS: Dict[str, int] = {
    "first": 0, "1st": 0, "1": 0, "nearest": 0, "closest": 0,
    "second": 1, "2nd": 1, "2": 1,
    "third": 2, "3rd": 2, "3": 2,
    "fourth": 3, "4th": 3, "4": 3,
    "fifth": 4, "5th": 4, "5": 4,
    "sixth": 5, "6th": 5, "6": 5,
    "last": -1, "farthest": -1, "furthest": -1,
}
KNOWN_QUERY_CLASSES = (
    "glass_door", "door", "table", "desk", "chair", "sofa", "couch",
    "cabinet", "tv", "monitor", "whiteboard", "plant", "trash_bin",
)


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="seconds")


def classify_object_persistence(label: str) -> str:
    """Classify map persistence: 'static' (constant tables/doors), 'temporary' (movable chairs), or 'dynamic' (people)."""
    l = (label or "").strip().lower()
    if l in PERSON_LABELS or "person" in l or "human" in l:
        return "dynamic"
    if l in TEMPORARY_LABELS or any(k in l for k in ("chair", "stool", "trash", "bin")):
        return "temporary"
    return "static"


def classify_object_category(label: str) -> str:
    l = (label or "").strip().lower()
    if l in PERSON_LABELS or "person" in l or "human" in l:
        return "person"
    if l in DOOR_LABELS or "door" in l:
        return "door"
    if any(k in l for k in ("chair", "sofa", "couch", "stool", "bench", "armchair")):
        return "seating"
    if any(k in l for k in ("table", "desk", "counter", "cabinet", "shelf", "bookshelf")):
        return "surface"
    if any(k in l for k in ("tv", "television", "monitor", "screen", "whiteboard", "display")):
        return "display"
    return "object"


class SemanticMapStore:
    """Stores VLM+LiDAR office landmarks (with door states), tracked people, room zones, and dynamic hazards in `map`."""

    def __init__(
        self,
        semantic_yaml_path: Optional[Path] = None,
        stations_yaml_path: Optional[Path] = None,
        map_yaml_path: Optional[Path] = None,
        merge_radius_m: float = 1.25,
        standoff_m: float = 0.65,
        min_confirm_observations: int = 1,
        temp_ttl_sec: float = 120.0,
    ) -> None:
        self.semantic_yaml_path = Path(semantic_yaml_path) if semantic_yaml_path else None
        self.stations_yaml_path = Path(stations_yaml_path) if stations_yaml_path else None
        self.map_yaml_path = Path(map_yaml_path) if map_yaml_path else None
        self.merge_radius_m = float(merge_radius_m)
        self.standoff_m = float(standoff_m)
        self.min_confirm_observations = max(1, int(min_confirm_observations))
        self.temp_ttl_sec = max(1.0, float(temp_ttl_sec))
        self.landmarks: List[Dict[str, Any]] = []
        self.pathways: List[Dict[str, Any]] = []
        self.people: List[Dict[str, Any]] = []
        self.room_zones: List[Dict[str, Any]] = []
        self.hazard_zones: List[Dict[str, Any]] = []
        self.visual_loop_anchors: List[Dict[str, Any]] = []
        self._candidates: List[Dict[str, Any]] = []
        self._next_lm_id = 1
        self._next_pw_id = 1
        self._next_person_id = 1
        self._next_hz_id = 1
        self.load()

    def load(self) -> None:
        if not self.semantic_yaml_path or not self.semantic_yaml_path.exists():
            return
        data = yaml.safe_load(self.semantic_yaml_path.read_text(encoding="utf-8")) or {}
        now_u = time.time()
        loaded: List[Dict[str, Any]] = []
        for lm in list(data.get("landmarks") or []):
            entry = dict(lm)
            entry.setdefault("persistence", classify_object_persistence(str(entry.get("label", ""))))
            entry.setdefault("last_seen_unix", round(now_u, 2))
            loaded.append(entry)
        for lm in list(data.get("temporary_landmarks") or []):
            entry = dict(lm)
            entry["persistence"] = "temporary"
            last_u = float(entry.get("last_seen_unix", 0.0) or 0.0)
            if (now_u - last_u) <= self.temp_ttl_sec:
                loaded.append(entry)
        self.landmarks = loaded
        self.pathways = list(data.get("pathways") or [])
        self.people = list(data.get("people") or [])
        self.room_zones = list(data.get("room_zones") or [])
        self.hazard_zones = list(data.get("hazard_zones") or [])
        self.visual_loop_anchors = list(data.get("visual_loop_anchors") or [])
        if self.landmarks:
            self._next_lm_id = max(int(x.get("id", 0)) for x in self.landmarks) + 1
        if self.pathways:
            self._next_pw_id = max(int(x.get("id", 0)) for x in self.pathways) + 1
        if self.people:
            self._next_person_id = max(int(x.get("id", 0)) for x in self.people) + 1
        if self.hazard_zones:
            self._next_hz_id = max(int(x.get("id", 0)) for x in self.hazard_zones) + 1

    def prune_expired_temporary(self, now_unix: Optional[float] = None) -> List[int]:
        """Expire temporary movable landmarks (e.g. chairs) not re-observed within temp_ttl_sec."""
        now_u = time.time() if now_unix is None else float(now_unix)
        kept: List[Dict[str, Any]] = []
        expired_ids: List[int] = []
        for lm in self.landmarks:
            pers = str(lm.get("persistence") or classify_object_persistence(str(lm.get("label", ""))))
            if pers == "temporary":
                last_u = float(lm.get("last_seen_unix", now_u) or now_u)
                if (now_u - last_u) > self.temp_ttl_sec:
                    expired_ids.append(int(lm.get("id", 0)))
                    continue
            kept.append(lm)
        self.landmarks = kept
        return expired_ids

    def save(self) -> None:
        if not self.semantic_yaml_path:
            return
        self.prune_expired_temporary()
        self.refresh_room_zones()
        self.semantic_yaml_path.parent.mkdir(parents=True, exist_ok=True)
        static_lms = [
            x for x in self.landmarks
            if str(x.get("persistence") or classify_object_persistence(str(x.get("label", "")))) != "temporary"
        ]
        temp_lms = [
            x for x in self.landmarks
            if str(x.get("persistence") or classify_object_persistence(str(x.get("label", "")))) == "temporary"
        ]
        payload = {
            "frame_id": "map",
            "updated_iso": _now_iso(),
            "summary": {
                "num_landmarks": len(static_lms),
                "num_temporary_landmarks": len(temp_lms),
                "num_doors": sum(1 for x in static_lms if x.get("category") == "door"),
                "num_pathways": len(self.pathways),
                "num_people": len(self.people),
                "num_room_zones": len(self.room_zones),
                "num_hazards": len(self.hazard_zones),
            },
            "pathways": self.pathways,
            "room_zones": self.room_zones,
            "landmarks": static_lms,
            "temporary_landmarks": temp_lms,
            "people": self.people,
            "hazard_zones": self.hazard_zones,
            "visual_loop_anchors": self.visual_loop_anchors,
        }
        self.semantic_yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    def upsert_landmark(
        self,
        label: str,
        obj_xy: Tuple[float, float],
        robot_xy: Tuple[float, float],
        confidence: float = 0.75,
        state: str = "",
        notes: str = "",
        dist_source: str = "lidar_fused",
        visual_desc: Optional[Sequence[float]] = None,
        glass_suspect: bool = False,
        door_state_source: str = "",
        door_material: str = "",
        now_unix: Optional[float] = None,
        stationary_confirm: bool = False,
    ) -> Dict[str, Any]:
        norm_label = (label or "object").strip().lower()
        cat = classify_object_category(norm_label)
        if cat == "person":
            return self.upsert_person(obj_xy=obj_xy, state=state or "standing", confidence=confidence, notes=notes)

        persistence = classify_object_persistence(norm_label)
        now_u = round(float(now_unix) if now_unix is not None else time.time(), 2)
        ox, oy = float(obj_xy[0]), float(obj_xy[1])
        rx_in, ry_in = float(robot_xy[0]), float(robot_xy[1])
        norm_state = (state or "").strip().lower()
        # Keep state strictly for doors (open/closed) and displays (on/off); ignore standing/sitting leaked onto furniture
        if cat == "door":
            norm_state = norm_state if norm_state in ("open", "closed") else ""
        elif cat == "display":
            norm_state = norm_state if norm_state in ("on", "off") else ""
        else:
            norm_state = ""

        raw_gx, raw_gy, raw_yaw = compute_station_approach_pose((ox, oy), robot_xy, standoff_meters=self.standoff_m)
        gx, gy, gyaw, _ = resolve_safe_station_goal(raw_gx, raw_gy, raw_yaw, self.map_yaml_path)

        eff_merge_r = max(self.merge_radius_m, 1.65) if cat == "door" else self.merge_radius_m
        for lm in self.landmarks:
            if str(lm.get("label", "")).lower() != norm_label:
                continue
            px, py = float(lm["position_xy"][0]), float(lm["position_xy"][1])
            if math.hypot(ox - px, oy - py) <= eff_merge_r:
                alpha = 0.30
                nx = px * (1.0 - alpha) + ox * alpha
                ny = py * (1.0 - alpha) + oy * alpha
                rgx, rgy, ryaw = compute_station_approach_pose((nx, ny), robot_xy, standoff_meters=self.standoff_m)
                sgx, sgy, syaw, _ = resolve_safe_station_goal(rgx, rgy, ryaw, self.map_yaml_path)
                prev_state = str(lm.get("state", ""))
                state_change = ""
                robot_to_door_m = math.hypot(rx_in - px, ry_in - py)
                if cat == "door" and norm_state:
                    new_conf = door_distance_confidence(robot_to_door_m)
                    prev_conf = float(lm.get("state_confidence", 0.65) or 0.65)
                    prev_updated = float(lm.get("state_updated_unix", lm.get("last_seen_unix", now_u)) or now_u)
                    is_glass_guarded = bool(lm.get("glass_suspect")) or norm_label == "glass_door"
                    # Staleness decay applies ONLY to non-glass-suspect doors (glass_suspect stays protected!)
                    if (not is_glass_guarded) and (now_u - prev_updated) > DOOR_STATE_STALE_SEC:
                        eff_prev_conf = min(prev_conf, 0.30)
                    else:
                        eff_prev_conf = prev_conf

                    if glass_suspect and norm_state == "closed":
                        lm["glass_suspect"] = True
                        is_glass_guarded = True

                    lm.pop("close_up_closed_ignored", None)
                    lm.pop("open_flip_pending", None)
                    lm.pop("state_flip_pending", None)

                    if prev_state and norm_state != prev_state:
                        src_low = (door_state_source or "").strip().lower()
                        mat_low = (door_material or "").strip().lower()
                        is_explicit_glass = (norm_label == "glass_door") or (mat_low == "glass")
                        immediate_closed = (
                            prev_state == "open"
                            and norm_state == "closed"
                            and (src_low == "cpu_joined_handle_pair_rule" or is_explicit_glass)
                        )
                        # Close-up generic wooden-leaf guard on already-OPEN doors (exempting handle-rule & explicit glass)
                        if prev_state == "open" and norm_state == "closed" and (not immediate_closed) and robot_to_door_m < 1.65:
                            lm["close_up_closed_ignored"] = True
                            lm["last_seen_unix"] = now_u
                            lm["last_seen_iso"] = _now_iso()
                            return lm

                        # Distinct-pose consecutive streak tracking: repeats from < 0.40 m are ignored (unchanged)
                        prev_target = str(lm.get("_state_flip_target", ""))
                        prev_pose = lm.get("_state_flip_last_pose_xy")
                        if prev_target != norm_state or not prev_pose:
                            streak = 1
                            lm["_state_flip_target"] = norm_state
                            lm["_state_flip_streak"] = streak
                            lm["_state_flip_last_pose_xy"] = [round(rx_in, 3), round(ry_in, 3)]
                        elif math.hypot(rx_in - float(prev_pose[0]), ry_in - float(prev_pose[1])) >= DOOR_DISTINCT_POSE_MIN_M:
                            streak = int(lm.get("_state_flip_streak", 1)) + 1
                            lm["_state_flip_streak"] = streak
                            lm["_state_flip_last_pose_xy"] = [round(rx_in, 3), round(ry_in, 3)]
                        else:
                            streak = int(lm.get("_state_flip_streak", 1))

                        if prev_state == "closed" and norm_state == "open":
                            close_open_allowed = (
                                new_conf > eff_prev_conf
                                and ((not is_glass_guarded) or (is_explicit_glass and robot_to_door_m < DOOR_CLOSE_RANGE_M))
                            )
                            allow_flip = close_open_allowed or (streak >= 2)
                        else:
                            # Symmetric open -> closed: immediate on handle_rule / glass_door(closed), else higher conf or 2 distinct poses
                            allow_flip = immediate_closed or (new_conf > eff_prev_conf) or (streak >= 2)

                        if not allow_flip:
                            if prev_state == "closed" and norm_state == "open":
                                lm["open_flip_pending"] = True
                            lm["state_flip_pending"] = True
                            lm["last_seen_unix"] = now_u
                            lm["last_seen_iso"] = _now_iso()
                            return lm

                        # Approved flip: clear pending state & update confidence/timestamp
                        lm.pop("_state_flip_target", None)
                        lm.pop("_state_flip_streak", None)
                        lm.pop("_state_flip_last_pose_xy", None)
                        lm["state_confidence"] = round(new_conf, 3)
                        lm["state_updated_unix"] = now_u
                        if norm_state == "open":
                            lm["glass_suspect"] = False
                    else:
                        # Same-state observation: clear any opposite-state streak and strengthen confidence
                        lm.pop("_state_flip_target", None)
                        lm.pop("_state_flip_streak", None)
                        lm.pop("_state_flip_last_pose_xy", None)
                        lm["state_confidence"] = round(max(eff_prev_conf, new_conf), 3)
                        lm["state_updated_unix"] = now_u

                if norm_state and prev_state and norm_state != prev_state:
                    state_change = f"{prev_state}->{norm_state}"
                if norm_state:
                    lm["state"] = norm_state
                lm["state_change"] = state_change
                lm["position_xy"] = [round(nx, 3), round(ny, 3)]
                lm["approach_pose"] = {"x": round(sgx, 3), "y": round(sgy, 3), "yaw": round(syaw, 3)}
                lm["observations"] = int(lm.get("observations", 1)) + 1
                lm["confidence"] = round(min(0.99, max(float(lm.get("confidence", 0.5)), float(confidence))), 3)
                if notes:
                    lm["notes"] = notes
                if visual_desc and not lm.get("visual_desc"):
                    lm["visual_desc"] = list(visual_desc)
                lm["persistence"] = persistence
                lm["last_seen_unix"] = now_u
                lm["last_seen_iso"] = _now_iso()
                return lm

        # Multi-frame confirmation buffer for furniture & closed doors while moving (flat walls can fool a single
        # motion-blurred VLM frame). LiDAR-verified OPEN doors, AND high-confidence LiDAR-grounded static landmarks
        # captured during a genuinely stationary dwell frame, confirm immediately so crisp 3-5s stops map cleanly!
        stationary_static_ok = (
            bool(stationary_confirm)
            and str(dist_source) == "lidar_fused"
            and float(confidence) >= 0.85
            and cat in ("surface", "door", "furniture")
        )
        req_obs = 1 if ((cat == "door" and norm_state == "open") or stationary_static_ok) else self.min_confirm_observations
        if req_obs > 1:
            for cand in list(self._candidates):
                cx, cy = float(cand["position_xy"][0]), float(cand["position_xy"][1])
                dist_c = math.hypot(ox - cx, oy - cy)
                if dist_c <= eff_merge_r:
                    if cand["label"] == norm_label:
                        cand["observations"] = int(cand["observations"]) + 1
                        nx = 0.5 * cx + 0.5 * ox
                        ny = 0.5 * cy + 0.5 * oy
                        cand["position_xy"] = [round(nx, 3), round(ny, 3)]
                        cand["confidence"] = round(max(float(cand["confidence"]), float(confidence)), 3)
                        if norm_state:
                            cand["state"] = norm_state
                        if cand["observations"] >= req_obs:
                            self._candidates.remove(cand)
                            ox, oy = nx, ny
                            rgx, rgy, ryaw = compute_station_approach_pose((ox, oy), robot_xy, standoff_meters=self.standoff_m)
                            gx, gy, gyaw, _ = resolve_safe_station_goal(rgx, rgy, ryaw, self.map_yaml_path)
                            obs_init = int(cand["observations"])
                            break
                        return {**cand, "pending_confirmation": True, "id": 0}
                    elif dist_c <= 0.50:
                        # Conflicting label at exact same spot -> reset inconsistent hallucination candidate
                        self._candidates.remove(cand)
            else:
                cand_entry = {
                    "label": norm_label,
                    "category": cat,
                    "state": norm_state,
                    "state_change": "",
                    "position_xy": [round(ox, 3), round(oy, 3)],
                    "confidence": round(float(confidence), 3),
                    "observations": 1,
                }
                self._candidates.append(cand_entry)
                if len(self._candidates) > 60:
                    self._candidates = self._candidates[-60:]
                return {**cand_entry, "pending_confirmation": True, "id": 0}
        else:
            obs_init = 1

        entry = {
            "id": self._next_lm_id,
            "label": norm_label,
            "category": cat,
            "persistence": persistence,
            "state": norm_state,
            "state_change": "",
            "position_xy": [round(ox, 3), round(oy, 3)],
            "approach_pose": {"x": round(gx, 3), "y": round(gy, 3), "yaw": round(gyaw, 3)},
            "confidence": round(float(confidence), 3),
            "dist_source": dist_source,
            "notes": notes,
            "observations": obs_init,
            "first_seen_unix": now_u,
            "last_seen_unix": now_u,
            "last_seen_iso": _now_iso(),
        }
        if cat == "door":
            entry["state_confidence"] = round(door_distance_confidence(math.hypot(rx_in - ox, ry_in - oy)), 3)
            entry["state_updated_unix"] = now_u
            if glass_suspect or (norm_label == "glass_door" and norm_state == "closed"):
                entry["glass_suspect"] = True
        if visual_desc:
            entry["visual_desc"] = list(visual_desc)
        self._next_lm_id += 1
        self.landmarks.append(entry)
        return entry

    def upsert_pathway(
        self,
        start_xy: Tuple[float, float],
        end_xy: Tuple[float, float],
        yaw_rad: float,
        length_m: float,
        width_m: float,
    ) -> Dict[str, Any]:
        """Merge or insert a detected straight office pathway centerline in `map` frame."""
        sx, sy = float(start_xy[0]), float(start_xy[1])
        ex, ey = float(end_xy[0]), float(end_xy[1])
        mx, my = 0.5 * (sx + ex), 0.5 * (sy + ey)

        for pw in self.pathways:
            psx, psy = float(pw["start_xy"][0]), float(pw["start_xy"][1])
            pex, pey = float(pw["end_xy"][0]), float(pw["end_xy"][1])
            pmx, pmy = 0.5 * (psx + pex), 0.5 * (psy + pey)
            pyaw = float(pw.get("yaw_rad", 0.0))
            # Check collinearity (parallel or 180-deg opposite) and point-to-segment proximity along long corridors
            ang_diff = abs(math.atan2(math.sin(yaw_rad - pyaw), math.cos(yaw_rad - pyaw)))
            collinear = (ang_diff <= math.radians(24.0)) or (abs(ang_diff - math.pi) <= math.radians(24.0))
            if not collinear:
                continue
            dx, dy = pex - psx, pey - psy
            seg_len_sq = max(1e-6, dx * dx + dy * dy)
            min_seg_dist = 999.0
            for qx, qy in ((sx, sy), (ex, ey), (mx, my)):
                t_clamped = max(0.0, min(1.0, ((qx - psx) * dx + (qy - psy) * dy) / seg_len_sq))
                proj_x, proj_y = psx + t_clamped * dx, psy + t_clamped * dy
                min_seg_dist = min(min_seg_dist, math.hypot(qx - proj_x, qy - proj_y))
            c, s = math.cos(pyaw), math.sin(pyaw)
            perp_off = abs(-s * (mx - pmx) + c * (my - pmy))
            if min_seg_dist <= 2.4 and perp_off <= 1.8:
                # Project all 4 endpoints onto existing axis to span the full discovered straight hallway
                pts = [(psx, psy), (pex, pey), (sx, sy), (ex, ey)]
                projs = [c * (x - pmx) + s * (y - pmy) for (x, y) in pts]
                t_min, t_max = min(projs), max(projs)
                new_len = max(float(pw["length_m"]), t_max - t_min)
                nsx, nsy = pmx + t_min * c, pmy + t_min * s
                nex, ney = pmx + t_max * c, pmy + t_max * s
                pw["start_xy"] = [round(nsx, 3), round(nsy, 3)]
                pw["end_xy"] = [round(nex, 3), round(ney, 3)]
                pw["length_m"] = round(new_len, 2)
                pw["width_m"] = round(0.7 * float(pw["width_m"]) + 0.3 * float(width_m), 2)
                pw["observations"] = int(pw.get("observations", 1)) + 1
                pw["updated_iso"] = _now_iso()
                return pw

        entry = {
            "id": self._next_pw_id,
            "start_xy": [round(sx, 3), round(sy, 3)],
            "end_xy": [round(ex, 3), round(ey, 3)],
            "yaw_rad": round(float(yaw_rad), 3),
            "length_m": round(float(length_m), 2),
            "width_m": round(float(width_m), 2),
            "observations": 1,
            "updated_iso": _now_iso(),
        }
        self._next_pw_id += 1
        self.pathways.append(entry)
        return entry

    def upsert_person(
        self,
        obj_xy: Tuple[float, float],
        state: str = "standing",
        confidence: float = 0.80,
        notes: str = "",
        merge_radius_m: float = 1.25,
    ) -> Dict[str, Any]:
        """Track detected person position & activity state in `map` frame without polluting static furniture."""
        px, py = float(obj_xy[0]), float(obj_xy[1])
        st = (state or "standing").strip().lower()
        if st in ("none", ""):
            st = "standing"
        now_u = round(time.time(), 2)

        for p in self.people:
            ox, oy = float(p["position_xy"][0]), float(p["position_xy"][1])
            if math.hypot(px - ox, py - oy) <= merge_radius_m:
                p["position_xy"] = [round(0.5 * ox + 0.5 * px, 3), round(0.5 * oy + 0.5 * py, 3)]
                p["state"] = st
                p["confidence"] = round(max(float(p.get("confidence", 0.6)), float(confidence)), 3)
                p["observations"] = int(p.get("observations", 1)) + 1
                p["last_seen_unix"] = now_u
                p["last_seen_iso"] = _now_iso()
                if notes:
                    p["notes"] = notes
                return p

        entry = {
            "id": self._next_person_id,
            "label": "person",
            "category": "person",
            "state": st,
            "position_xy": [round(px, 3), round(py, 3)],
            "confidence": round(float(confidence), 3),
            "observations": 1,
            "notes": notes,
            "last_seen_unix": now_u,
            "last_seen_iso": _now_iso(),
        }
        self._next_person_id += 1
        self.people.append(entry)
        return entry

    def refresh_room_zones(self, cluster_radius_m: float = 3.2) -> List[Dict[str, Any]]:
        """Auto-infer high-level office room zones (Lounge, Meeting Room, Workstation) from co-located objects."""
        zones: List[Dict[str, Any]] = []
        used = set()
        for i, anchor in enumerate(self.landmarks):
            if i in used:
                continue
            ax, ay = float(anchor["position_xy"][0]), float(anchor["position_xy"][1])
            members = [
                (j, lm)
                for j, lm in enumerate(self.landmarks)
                if math.hypot(float(lm["position_xy"][0]) - ax, float(lm["position_xy"][1]) - ay) <= cluster_radius_m
            ]
            labels = [str(m[1]["label"]) for m in members]
            ztype = None
            if any(k in labels for k in ("sofa", "couch")):
                ztype = "lounge_area"
            elif ("table" in labels and labels.count("chair") >= 2) or ("whiteboard" in labels and "table" in labels):
                ztype = "meeting_room"
            elif any(k in labels for k in ("desk", "monitor")) and "chair" in labels:
                ztype = "office_workstation"

            if ztype is not None:
                for j, _ in members:
                    used.add(j)
                cx = sum(float(m[1]["position_xy"][0]) for m in members) / len(members)
                cy = sum(float(m[1]["position_xy"][1]) for m in members) / len(members)
                zones.append({
                    "id": len(zones) + 1,
                    "zone_type": ztype,
                    "center_xy": [round(cx, 3), round(cy, 3)],
                    "member_labels": sorted(set(labels)),
                })
        self.room_zones = zones
        return zones

    def upsert_hazard_zone(
        self,
        hazard_type: str,
        center_xy: Tuple[float, float],
        radius_m: float = 0.65,
        severity: float = 0.75,
        source: str = "vlm_detected",
        disagreement_score: float = 0.0,
        verified_by_human: bool = False,
        note: str = "",
    ) -> Dict[str, Any]:
        htype = (hazard_type or "hazard").strip().lower()
        cx, cy = float(center_xy[0]), float(center_xy[1])
        for hz in self.hazard_zones:
            px, py = float(hz["center_xy"][0]), float(hz["center_xy"][1])
            if math.hypot(cx - px, cy - py) <= max(0.8, float(radius_m)):
                hz["center_xy"] = [round(0.7 * px + 0.3 * cx, 3), round(0.7 * py + 0.3 * cy, 3)]
                hz["severity"] = round(max(float(hz.get("severity", 0.5)), float(severity)), 3)
                hz["disagreement_score"] = round(max(float(hz.get("disagreement_score", 0.0)), float(disagreement_score)), 3)
                if verified_by_human:
                    hz["verified_by_human"] = True
                    hz["source"] = "human_confirmed"
                if note:
                    hz["note"] = note
                hz["updated_iso"] = _now_iso()
                return hz

        entry = {
            "id": self._next_hz_id,
            "hazard_type": htype,
            "center_xy": [round(cx, 3), round(cy, 3)],
            "radius_m": round(float(radius_m), 2),
            "severity": round(float(severity), 3),
            "source": source,
            "disagreement_score": round(float(disagreement_score), 3),
            "verified_by_human": bool(verified_by_human),
            "note": note,
            "updated_iso": _now_iso(),
        }
        self._next_hz_id += 1
        self.hazard_zones.append(entry)
        return entry

    def clear_hazards_near(self, xy: Tuple[float, float], radius_m: float = 1.2) -> int:
        kept = []
        removed = 0
        for hz in self.hazard_zones:
            d = math.hypot(float(xy[0]) - float(hz["center_xy"][0]), float(xy[1]) - float(hz["center_xy"][1]))
            if d <= radius_m:
                removed += 1
            else:
                kept.append(hz)
        self.hazard_zones = kept
        return removed

    def list_navigable_goals(self) -> List[str]:
        """Return a concise list of all navigable ArUco stations and mapped semantic landmarks."""
        items: List[str] = []
        if self.stations_yaml_path and self.stations_yaml_path.exists():
            try:
                sdata = yaml.safe_load(self.stations_yaml_path.read_text(encoding="utf-8")) or {}
                for raw_id, info in sorted((sdata.get("stations") or {}).items(), key=lambda kv: int(kv[0])):
                    sid = int(raw_id)
                    sname = str(info.get("name", f"station_{sid}"))
                    gp = info.get("goal_pose") or {}
                    alias = " (aliases: home, base station)" if sid == 0 else ""
                    items.append(f"station {sid} [{sname}]{alias} @ ({float(gp.get('x', 0.0)):+.1f}, {float(gp.get('y', 0.0)):+.1f})")
            except Exception:
                pass
        for lm in self.landmarks:
            lbl = str(lm.get("label", "object"))
            st = str(lm.get("state", "") or "").strip()
            px, py = float(lm["position_xy"][0]), float(lm["position_xy"][1])
            tag = f"{st} {lbl}".strip() if st else lbl
            items.append(f"{tag} (id={lm['id']}) @ ({px:+.1f}, {py:+.1f})")
        return items

    def find_goal(
        self,
        query: str,
        robot_pose: Optional[Tuple[float, float, float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolve natural-language goal (including ordinal/side queries like 'third door on the right') against the map."""
        q = (query or "").strip().lower()
        # Strip polite conversational fillers so 'can you go to the base station please' resolves cleanly
        q = re.sub(r"^(?:please\s+|can you\s+|could you\s+|would you\s+|hey go2\s+|go2\s+)+", "", q).strip()
        q = re.sub(
            r"^(?:go back to|come back to|go to|proceed to|navigate to|move to|walk to|head to|drive to|travel to|take me to|visit|return to|reach)\s+(?:the\s+)?",
            "",
            q,
        ).strip()
        q = re.sub(r"\b(?:you see|over there|right now|please)\b", "", q).strip(" ?!.,")
        if not q:
            return None

        home_aliases = ("home", "base", "dock", "charging", "origin", "start")
        if self.stations_yaml_path and self.stations_yaml_path.exists():
            sdata = yaml.safe_load(self.stations_yaml_path.read_text(encoding="utf-8")) or {}
            for raw_id, info in (sdata.get("stations") or {}).items():
                sid = int(raw_id)
                sname = str(info.get("name", f"station_{sid}")).lower()
                sname_space = sname.replace("_", " ")
                matched_station = (
                    q in (str(sid), f"station {sid}", f"station_{sid}", f"marker {sid}", sname, sname_space)
                    or re.search(rf"\b(?:station|marker)\s*_?\s*{sid}\b", q) is not None
                    or sname in q
                    or sname_space in q
                    or (sid == 0 and any(re.search(rf"\b{a}\b", q) is not None for a in home_aliases))
                )
                if matched_station:
                    gp = info["goal_pose"]
                    sx, sy, syaw, _ = resolve_safe_station_goal(float(gp["x"]), float(gp["y"]), float(gp["yaw"]), self.map_yaml_path)
                    return {"source": "aruco_station", "label": sname, "x": round(sx, 3), "y": round(sy, 3), "yaw": round(syaw, 3)}

        # Ordinal / side / state spatial query (e.g. "go to the third door on the right", "2nd open door on left", "nearest table")
        tokens = re.findall(r"[a-z0-9_]+", q)
        ord_idx: Optional[int] = None
        ord_word = ""
        for tok in tokens:
            if tok in ORDINAL_WORDS:
                ord_idx = ORDINAL_WORDS[tok]
                ord_word = tok
                break
        side: Optional[str] = "right" if "right" in tokens else ("left" if "left" in tokens else None)
        state_filter: Optional[str] = "open" if "open" in tokens else ("closed" if "closed" in tokens else None)
        target_cls = next((cls for cls in KNOWN_QUERY_CLASSES if cls.replace("_", " ") in q or cls in tokens or (cls + "s") in tokens), None)

        if target_cls is not None and (ord_idx is not None or side is not None or state_filter is not None):
            cands = []
            for lm in self.landmarks:
                lbl = str(lm.get("label", "")).lower()
                st = str(lm.get("state", "")).lower()
                if target_cls == "door":
                    if "door" not in lbl:
                        continue
                elif lbl != target_cls:
                    continue
                if state_filter and st != state_filter:
                    continue
                cands.append(lm)

            if cands:
                # Use live robot_pose if given; otherwise align along the dominant mapped straight pathway
                if robot_pose is not None:
                    rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
                elif self.pathways:
                    pw0 = max(self.pathways, key=lambda p: float(p.get("length_m", 0.0)))
                    rx, ry = float(pw0["start_xy"][0]), float(pw0["start_xy"][1])
                    ryaw = float(pw0.get("yaw_rad", 0.0))
                else:
                    rx, ry, ryaw = 0.0, 0.0, 0.0

                c_y, s_y = math.cos(ryaw), math.sin(ryaw)
                scored = []
                for lm in cands:
                    lx, ly = float(lm["position_xy"][0]), float(lm["position_xy"][1])
                    dx, dy = lx - rx, ly - ry
                    fwd = c_y * dx + s_y * dy
                    lat = -s_y * dx + c_y * dy  # +left, -right in base_link
                    euclid = math.hypot(dx, dy)
                    scored.append((fwd, lat, euclid, lm))

                if side == "right":
                    side_filtered = [x for x in scored if x[1] < -0.15]
                    if side_filtered:
                        scored = side_filtered
                elif side == "left":
                    side_filtered = [x for x in scored if x[1] > 0.15]
                    if side_filtered:
                        scored = side_filtered

                # Prefer objects ahead along the hallway when walking forward
                ahead = [x for x in scored if x[0] >= -0.35]
                if ahead:
                    scored = ahead

                if ord_word in ("nearest", "closest"):
                    scored.sort(key=lambda x: x[2])
                else:
                    scored.sort(key=lambda x: x[0])

                pick_i = 0 if ord_idx is None else ord_idx
                if pick_i < 0:
                    chosen = scored[-1][3]
                elif pick_i < len(scored):
                    chosen = scored[pick_i][3]
                else:
                    # Requested e.g. 3rd door when only 2 exist -> pick farthest available and note count clearly
                    chosen = scored[-1][3]

                ap = chosen["approach_pose"]
                st_tag = f"{chosen.get('state', '')} ".strip()
                side_tag = f" on {side}" if side else ""
                ord_tag = f"#{pick_i + 1}" if (ord_idx is not None and pick_i >= 0) else ("last" if pick_i < 0 else "nearest")
                desc_lbl = f"{(st_tag + ' ') if st_tag else ''}{chosen['label']} ({ord_tag}{side_tag}, id={chosen['id']})"
                return {
                    "source": "spatial_semantic_landmark",
                    "label": desc_lbl,
                    "landmark_id": int(chosen["id"]),
                    "door_state": str(chosen.get("state", "")),
                    "matched_count": len(scored),
                    "x": float(ap["x"]),
                    "y": float(ap["y"]),
                    "yaw": float(ap["yaw"]),
                }

        # Check inferred room zones (e.g. "go to lounge", "go to meeting room")
        self.refresh_room_zones()
        for rz in self.room_zones:
            zt = str(rz["zone_type"]).replace("_", " ")
            if zt in q or any(tok in zt for tok in q.split() if len(tok) >= 4):
                zx, zy = float(rz["center_xy"][0]), float(rz["center_xy"][1])
                sx, sy, syaw, _ = resolve_safe_station_goal(zx, zy, 0.0, self.map_yaml_path)
                return {"source": "room_zone", "label": rz["zone_type"], "x": round(sx, 3), "y": round(sy, 3), "yaw": round(syaw, 3)}

        # Check straight office pathways (e.g. "go to pathway", "corridor", "hallway")
        if self.pathways and any(k in q for k in ("pathway", "corridor", "hallway", "aisle")):
            pw = max(self.pathways, key=lambda p: float(p.get("length_m", 0.0)))
            mx = 0.5 * (float(pw["start_xy"][0]) + float(pw["end_xy"][0]))
            my = 0.5 * (float(pw["start_xy"][1]) + float(pw["end_xy"][1]))
            sx, sy, syaw, _ = resolve_safe_station_goal(mx, my, float(pw.get("yaw_rad", 0.0)), self.map_yaml_path)
            return {
                "source": "pathway",
                "label": f"pathway_{pw['id']}",
                "x": round(sx, 3),
                "y": round(sy, 3),
                "yaw": round(syaw, 3),
            }

        # Fuzzy match VLM office landmarks (including state like "open door")
        q_tokens = set(q.replace("_", " ").split())
        best: Optional[Tuple[float, Dict[str, Any]]] = None
        for lm in self.landmarks:
            lbl = str(lm.get("label", "")).lower()
            st = str(lm.get("state", "")).lower()
            notes = str(lm.get("notes", "")).lower()
            cand_tokens = set(f"{st} {lbl} {notes}".replace("_", " ").split())
            overlap = len(q_tokens & cand_tokens)
            substr = 1.0 if (q in f"{st} {lbl}".strip() or lbl in q) else 0.0
            score = (overlap + substr) * float(lm.get("confidence", 0.7))
            if score > 0.0 and (best is None or score > best[0]):
                best = (score, lm)

        if best is not None:
            lm = best[1]
            ap = lm["approach_pose"]
            full_lbl = f"{lm.get('state', '')} {lm['label']}".strip()
            return {"source": "semantic_landmark", "label": full_lbl, "x": float(ap["x"]), "y": float(ap["y"]), "yaw": float(ap["yaw"])}
        return None

    def check_corridor_hazards(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        margin_m: float = 0.25,
    ) -> List[Dict[str, Any]]:
        sx, sy = float(start_xy[0]), float(start_xy[1])
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        dx, dy = gx - sx, gy - sy
        seg_len_sq = dx * dx + dy * dy
        hits = []
        for hz in self.hazard_zones:
            cx, cy = float(hz["center_xy"][0]), float(hz["center_xy"][1])
            if seg_len_sq < 1e-6:
                dist = math.hypot(cx - sx, cy - sy)
            else:
                t = max(0.0, min(1.0, ((cx - sx) * dx + (cy - sy) * dy) / seg_len_sq))
                px, py = sx + t * dx, sy + t * dy
                dist = math.hypot(cx - px, cy - py)
            if dist <= (float(hz.get("radius_m", 0.6)) + float(margin_m)):
                hits.append(hz)
        return hits


def _paint_grid_disc(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    wx: float,
    wy: float,
    radius_m: float,
    value: int,
    *,
    only_if_unknown: bool = False,
) -> None:
    h, w = grid.shape
    r_cells = max(1, int(math.ceil(radius_m / res)))
    cx = int(math.floor((wx - ox) / res))
    cy = int(math.floor((wy - oy) / res))
    r0, r1 = max(0, cy - r_cells), min(h - 1, cy + r_cells)
    c0, c1 = max(0, cx - r_cells), min(w - 1, cx + r_cells)
    if r0 > r1 or c0 > c1:
        return
    ys = oy + (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * res
    xs = ox + (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * res
    dist2 = (ys[:, None] - wy) ** 2 + (xs[None, :] - wx) ** 2
    mask = dist2 <= (radius_m * radius_m)
    sub = grid[r0 : r1 + 1, c0 : c1 + 1]
    if only_if_unknown:
        mask &= sub == -1
    sub[mask] = value


def _paint_grid_segment(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    half_width_m: float,
    value: int,
    *,
    only_if_unknown: bool = False,
) -> None:
    dx, dy = float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
    dist = math.hypot(dx, dy)
    steps = max(1, int(math.ceil(dist / max(0.02, 0.5 * res))))
    for i in range(steps + 1):
        t = i / steps
        _paint_grid_disc(
            grid, ox, oy, res,
            float(p0[0]) + t * dx,
            float(p0[1]) + t * dy,
            half_width_m,
            value,
            only_if_unknown=only_if_unknown,
        )


def _mask_enclosed_semantic_pockets(
    grid: np.ndarray,
    semantic_mask: np.ndarray,
    max_pocket_cells: int = 6,
    min_enclosed_frac: float = 0.60,
) -> int:
    """Suppress tiny unknown (-1) pockets enclosed by furniture footprints or occupied cells.

    Never masks large open unknown regions (> max_pocket_cells) next to furniture so real
    unexplored openings beside chairs remain valid frontiers.
    """
    h, w = grid.shape
    if not np.any(semantic_mask):
        return 0
    # Candidate unknown cells within 1 cell of a painted semantic furniture footprint
    near_sem = np.zeros_like(semantic_mask)
    near_sem[1:, :] |= semantic_mask[:-1, :]
    near_sem[:-1, :] |= semantic_mask[1:, :]
    near_sem[:, 1:] |= semantic_mask[:, :-1]
    near_sem[:, :-1] |= semantic_mask[:, 1:]
    seed_ys, seed_xs = np.nonzero((grid == -1) & near_sem)
    if len(seed_ys) == 0:
        return 0

    visited = np.zeros((h, w), dtype=bool)
    masked_count = 0
    for sy, sx in zip(seed_ys.tolist(), seed_xs.tolist()):
        if visited[sy, sx] or grid[sy, sx] != -1:
            continue
        comp: List[Tuple[int, int]] = []
        queue: List[Tuple[int, int]] = [(sy, sx)]
        visited[sy, sx] = True
        too_large = False
        while queue:
            cy, cx = queue.pop()
            comp.append((cy, cx))
            if len(comp) > max_pocket_cells:
                too_large = True
                break
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and grid[ny, nx] == -1:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        if too_large or not comp:
            continue
        comp_set = set(comp)
        boundary_total = 0
        boundary_enclosed = 0
        for cy, cx in comp:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if not (0 <= ny < h and 0 <= nx < w):
                        boundary_total += 1
                        boundary_enclosed += 1
                    elif (ny, nx) not in comp_set:
                        boundary_total += 1
                        if grid[ny, nx] >= 50 or semantic_mask[ny, nx]:
                            boundary_enclosed += 1
        if boundary_total > 0 and (boundary_enclosed / float(boundary_total)) >= min_enclosed_frac:
            for cy, cx in comp:
                grid[cy, cx] = 90
            masked_count += len(comp)
    return masked_count


def fuse_lidar_vlm_occupancy_grid(
    grid_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    landmarks: Sequence[Dict[str, Any]],
    hazard_zones: Sequence[Dict[str, Any]],
    pathways: Optional[Sequence[Dict[str, Any]]] = None,
    virtual_walls: Optional[Sequence[Dict[str, Any]]] = None,
    paint_furniture: bool = False,
    traversed_xy: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[List[int], Dict[str, int]]:
    """Fuse 2D LiDAR SLAM OccupancyGrid with VLM-verified non-LiDAR barriers (glass/closed doors, hazards).

    Output-only layer (/go2/fused_map); never fed back into SLAM /scan input.
    - Unknown floor speckles along confirmed LiDAR+VLM pathways -> free (0), never erasing solid walls.
    - Closed doors & glass_suspect / GLASS_CLOSED doors -> solid virtual-wall barrier (100).
    - Open doors (non-glass_suspect) -> navigable doorway gap (0) across threshold.
    - VLM hazards (glass walls, wet floor, cable clutter, drop-offs) -> occupied (95).
    - Static furniture (tables/chairs/sofas/cabinets) stays in SemanticMapStore (/go2/vlm/markers)
      and is NOT painted into /go2/fused_map unless paint_furniture=True (legacy compatibility).
    """
    stats = {
        "pathways_cleared": 0,
        "furniture_painted": 0,
        "closed_doors_sealed": 0,
        "open_doors_carved": 0,
        "hazards_painted": 0,
        "virtual_walls_stamped": 0,
        "semantic_pockets_masked": 0,
    }
    if width <= 0 or height <= 0 or resolution <= 0.0 or len(grid_data) < width * height:
        return list(grid_data), stats

    grid = np.asarray(grid_data[: width * height], dtype=np.int8).reshape((height, width)).copy()
    semantic_mask = np.zeros((height, width), dtype=bool)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])

    # 1. Fill unknown (-1) floor speckles along confirmed straight pathways without overwriting real walls
    for pw in pathways or []:
        sxy = pw.get("start_xy")
        exy = pw.get("end_xy")
        if not sxy or not exy:
            continue
        half_w = min(0.32, 0.25 * float(pw.get("width_m", 1.2) or 1.2))
        _paint_grid_segment(grid, ox, oy, resolution, (sxy[0], sxy[1]), (exy[0], exy[1]), half_w, 0, only_if_unknown=True)
        stats["pathways_cleared"] += 1

    # 2. Paint solid static furniture footprints, compact chair footprints & open/closed/glass_suspect doors
    furniture_radii = {
        "table": 0.58, "desk": 0.58, "counter": 0.52,
        "sofa": 0.58, "couch": 0.58,
        "cabinet": 0.42, "bookshelf": 0.42, "shelf": 0.40,
        "chair": 0.26, "stool": 0.24,
    }
    furniture_occ_val = {"chair": 85, "stool": 85}
    for lm in landmarks or []:
        pos = lm.get("position_xy")
        if not pos or len(pos) < 2:
            continue
        px, py = float(pos[0]), float(pos[1])
        lbl = str(lm.get("label", "")).strip().lower()
        cat = str(lm.get("category") or classify_object_category(lbl)).lower()
        st = str(lm.get("state", "")).strip().lower()
        glass_suspect = bool(lm.get("glass_suspect", False))

        if cat == "door":
            app = lm.get("approach_xy")
            if not app or len(app) < 2:
                ap_pose = lm.get("approach_pose")
                if isinstance(ap_pose, dict) and "x" in ap_pose and "y" in ap_pose:
                    app = [ap_pose["x"], ap_pose["y"]]
                else:
                    app = [px - 1.0, py]
            vx, vy = px - float(app[0]), py - float(app[1])
            vn = math.hypot(vx, vy)
            ux, uy = (vx / vn, vy / vn) if vn > 1e-3 else (1.0, 0.0)
            tx, ty = -uy, ux  # Tangent across the doorway width
            if st != "open":
                is_glass = bool(glass_suspect or lbl == "glass_door")
                if is_glass:
                    # Doorway-width lethal virtual wall (~1.10 m wide x 0.28 m thick) so a side glass door
                    # seals the doorway itself without sealing an adjacent hallway Go2 must walk through!
                    half_span = max(0.50, min(0.70, 0.5 * float(lm.get("width_m", 1.10) or 1.10)))
                    wall_thick = 0.14
                else:
                    half_span = max(0.45, min(0.85, 0.5 * float(lm.get("width_m", 0.95) or 0.95)))
                    wall_thick = 0.14
                p0 = (px - half_span * tx, py - half_span * ty)
                p1 = (px + half_span * tx, py + half_span * ty)
                _paint_grid_segment(grid, ox, oy, resolution, p0, p1, wall_thick, 100)
                stats["closed_doors_sealed"] += 1
                if is_glass:
                    stats["virtual_walls_stamped"] += 1
            else:
                p0 = (px - 0.42 * ux, py - 0.42 * uy)
                p1 = (px + 0.42 * ux, py + 0.42 * uy)
                _paint_grid_segment(grid, ox, oy, resolution, p0, p1, 0.34, 0)
                stats["open_doors_carved"] += 1
        elif paint_furniture and lbl in furniture_radii:
            rad = furniture_radii[lbl]
            _paint_grid_disc(grid, ox, oy, resolution, px, py, rad, int(furniture_occ_val.get(lbl, 90)))
            rc = int(math.floor((px - ox) / resolution))
            rr = int(math.floor((py - oy) / resolution))
            cr = max(1, int(math.ceil(rad / resolution)))
            for yy in range(max(0, rr - cr), min(height, rr + cr + 1)):
                for xx in range(max(0, rc - cr), min(width, rc + cr + 1)):
                    wx = ox + (xx + 0.5) * resolution
                    wy = oy + (yy + 0.5) * resolution
                    if (wx - px) ** 2 + (wy - py) ** 2 <= rad * rad:
                        semantic_mask[yy, xx] = True
            stats["furniture_painted"] += 1

    # 2b. Stamp active explicit virtual walls (GLASS_CLOSED / CLOSED_DOOR jobs)
    for vw in virtual_walls or []:
        if not vw.get("active", True):
            continue
        cxy = vw.get("center_xy")
        if not cxy or len(cxy) < 2:
            continue
        px, py = float(cxy[0]), float(cxy[1])
        nyaw = float(vw.get("normal_yaw", 0.0) or 0.0)
        tx, ty = -math.sin(nyaw), math.cos(nyaw)
        half_span = max(0.45, min(1.10, 0.5 * float(vw.get("width_m", 0.90) or 0.90)))
        _paint_grid_segment(grid, ox, oy, resolution, (px - half_span * tx, py - half_span * ty), (px + half_span * tx, py + half_span * ty), 0.12, 100)
        stats["virtual_walls_stamped"] += 1

    # 2c. Suppress tiny unknown (-1) pockets enclosed by semantic furniture footprints / occupied walls
    stats["semantic_pockets_masked"] = _mask_enclosed_semantic_pockets(grid, semantic_mask)

    # 3. Paint VLM hazards (glass barriers, wet floors, cable clutter, drop-offs, stairs)
    for hz in hazard_zones or []:
        cxy = hz.get("center_xy")
        if not cxy or len(cxy) < 2:
            continue
        rad = max(0.35, min(0.90, float(hz.get("radius_m", 0.55) or 0.55)))
        _paint_grid_disc(grid, ox, oy, resolution, float(cxy[0]), float(cxy[1]), rad, 95)
        stats["hazards_painted"] += 1

    # 4. Never allow VLM virtual walls/hazards to seal cells Go2 has already physically traversed!
    if traversed_xy:
        src_grid = np.asarray(grid_data[: width * height], dtype=np.int8).reshape((height, width))
        rad_cells = max(1, int(math.ceil(0.38 / resolution)))
        for tx, ty in traversed_xy:
            rc = int(math.floor((float(tx) - ox) / resolution))
            rr = int(math.floor((float(ty) - oy) / resolution))
            for yy in range(max(0, rr - rad_cells), min(height, rr + rad_cells + 1)):
                for xx in range(max(0, rc - rad_cells), min(width, rc + rad_cells + 1)):
                    if (xx - rc) ** 2 + (yy - rr) ** 2 <= rad_cells * rad_cells:
                        # Preserve true raw SLAM walls (>= 80), clear only VLM-stamped barriers on traversed path
                        if int(src_grid[yy, xx]) < 80 and int(grid[yy, xx]) >= 50:
                            grid[yy, xx] = 0

    return grid.ravel().tolist(), stats


def clear_robot_footprint_on_fused_grid(
    fused_data: List[int],
    src_data: Sequence[int],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    robot_xy: Tuple[float, float],
    *,
    inner_radius_m: float = 0.22,
    outer_radius_m: float = 0.32,
) -> int:
    """Keep Go2's live physical footprint passable on output-only /go2/fused_map (never fed back to SLAM).

    - Within ``inner_radius_m`` (0.22 m, strictly inside Go2's 0.70x0.31 m torso and below SLAM's
      0.25 m min_laser_range): always clear stray raw noise pixels (even src_data >= 80) so a
      single un-raytraceable speckle under Go2's belly can never lock Nav2 in lethal space.
    - Between ``inner_radius_m`` and ``outer_radius_m`` (0.32 m): clear only VLM-stamped cells
      while preserving true solid raw SLAM walls (src_data >= 80) beside Go2's shoulders.
    """
    if width <= 0 or height <= 0 or resolution <= 0.0 or len(fused_data) < width * height:
        return 0
    ox_m, oy_m = float(origin_xy[0]), float(origin_xy[1])
    r_x, r_y = float(robot_xy[0]), float(robot_xy[1])
    rc = int(math.floor((r_x - ox_m) / resolution))
    rr = int(math.floor((r_y - oy_m) / resolution))
    rad_outer = max(1, int(math.ceil(float(outer_radius_m) / resolution)))
    inner_r2 = float(inner_radius_m) ** 2
    outer_r2 = float(outer_radius_m) ** 2
    cleared = 0
    for yy in range(max(0, rr - rad_outer), min(height, rr + rad_outer + 1)):
        wy = oy_m + (yy + 0.5) * resolution
        dy2 = (wy - r_y) ** 2
        row_off = yy * width
        for xx in range(max(0, rc - rad_outer), min(width, rc + rad_outer + 1)):
            wx = ox_m + (xx + 0.5) * resolution
            d2 = (wx - r_x) ** 2 + dy2
            if d2 > outer_r2:
                continue
            idx = row_off + xx
            if d2 <= inner_r2:
                if int(fused_data[idx]) != 0:
                    fused_data[idx] = 0
                    cleared += 1
            elif int(src_data[idx]) < 80 and int(fused_data[idx]) >= 50:
                fused_data[idx] = 0
                cleared += 1
    return cleared
