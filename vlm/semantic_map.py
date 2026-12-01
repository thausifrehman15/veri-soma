"""Persistent Metric-Semantic-Hazard Office World Model (furniture, open/closed doors, people, room zones, hazards)."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ros2_rviz.go2_rviz_bridge import compute_station_approach_pose
from scripts.go2_goto_marker import resolve_safe_station_goal

PERSON_LABELS = {"person", "people", "human", "pedestrian", "man", "woman", "worker"}
DOOR_LABELS = {"door", "doorway", "glass_door", "office_door", "exit_door"}
TEMPORARY_LABELS = {"chair", "stool", "armchair", "trash_bin", "plant"}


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
    ) -> Dict[str, Any]:
        norm_label = (label or "object").strip().lower()
        cat = classify_object_category(norm_label)
        if cat == "person":
            return self.upsert_person(obj_xy=obj_xy, state=state or "standing", confidence=confidence, notes=notes)

        persistence = classify_object_persistence(norm_label)
        now_u = round(time.time(), 2)
        ox, oy = float(obj_xy[0]), float(obj_xy[1])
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
                lm["persistence"] = persistence
                lm["last_seen_unix"] = now_u
                lm["last_seen_iso"] = _now_iso()
                return lm

        # Multi-frame confirmation buffer for furniture; LiDAR-verified doors pin immediately so open/closed doors aren't missed while passing!
        req_obs = 1 if cat == "door" else self.min_confirm_observations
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
            "last_seen_unix": now_u,
            "last_seen_iso": _now_iso(),
        }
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

    def find_goal(self, query: str) -> Optional[Dict[str, Any]]:
        """Resolve natural-language goal against ArUco stations, office landmarks, open/closed doors, or room zones."""
        q = (query or "").strip().lower()
        if not q:
            return None

        if self.stations_yaml_path and self.stations_yaml_path.exists():
            sdata = yaml.safe_load(self.stations_yaml_path.read_text(encoding="utf-8")) or {}
            for raw_id, info in (sdata.get("stations") or {}).items():
                sid = int(raw_id)
                sname = str(info.get("name", f"station_{sid}")).lower()
                if q in (str(sid), f"station {sid}", f"station_{sid}", sname) or (sid == 0 and "home" in q) or sname in q:
                    gp = info["goal_pose"]
                    sx, sy, syaw, _ = resolve_safe_station_goal(float(gp["x"]), float(gp["y"]), float(gp["yaw"]), self.map_yaml_path)
                    return {"source": "aruco_station", "label": sname, "x": round(sx, 3), "y": round(sy, 3), "yaw": round(syaw, 3)}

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
