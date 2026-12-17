"""Online Topological Belief Graph for open/closed-door loop exploration and multi-hop return.

Pure-Python, ROS-free module layered on top of VERI-SOMA's Bayesian DoorBelief store
(vlm/belief_state.py). Runs in < 1 ms per tick on Jetson Orin NX.

Core invariants:
  1. Walked waypoints are dropped every ~2.0 m and merged within 1.0 m to prevent
     duplicate clutter and false micro-loops on repeated passes.
  2. Walked waypoints are treated as "likely traversable" (never "guaranteed"):
     every hop is validated against the live occupancy grid for SLAM-drift snapping,
     and per-edge failure counters penalize blocked edges so Dijkstra reroutes.
  3. Portal nodes are created ONLY from verified DoorBelief entries (never raw
     unverified map_wall_break noise).
  4. Portal state transitions follow a gap-free 4-state hysteresis machine:
     UNKNOWN -> UNCERTAIN -> OPEN | BLOCKED, with reversible time decay
     (BLOCKED -> UNCERTAIN after 180 s when Go2 is >= 3.0 m away).
  5. Edge traversability uses a correlated glass-first rule (BLOCKED if glass/closed,
     else p_trav = p_open) with a bounded additive uncertainty penalty
     cost = d + LAMBDA_UNC * (1 - p_trav) + fail_penalty (no d / p_trav blowup).
  6. Portal inspection uses an explicit entropy-based Value of Information:
     VoI(p) = H(p_open) * A_unk(p) / max(1.0, d_detour(p)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from vlm.belief_state import DoorBelief

# Walked-waypoint & multi-hop constants
NODE_SPACING_M = 2.0
NODE_MERGE_RADIUS_M = 1.0
PORTAL_ATTACH_RADIUS_M = 3.5
HOP_LOOKAHEAD_M = 4.5
DIRECT_HOME_DIST_M = 5.0

# Bounded additive edge-cost constants
LAMBDA_UNC = 8.0
LAMBDA_FAIL = 6.0
EDGE_FAIL_PENALTY_M = 25.0
EDGE_FAIL_COOLDOWN_SEC = 90.0

# 4-state portal hysteresis thresholds (gap-free)
PORTAL_GLASS_BLOCK_P = 0.65
PORTAL_GLASS_CLEAR_P = 0.40
PORTAL_GLASS_UNCERTAIN_P = 0.50
PORTAL_OPEN_ENTER_P = 0.72
PORTAL_OPEN_EXIT_P = 0.55
PORTAL_CLOSED_BLOCK_P = 0.30
PORTAL_CLOSED_CLEAR_P = 0.45
PORTAL_BLOCKED_DECAY_SEC = 180.0
PORTAL_BLOCKED_DECAY_MIN_DIST_M = 3.0

# Value-of-Information (VoI) & plateau deferral constants
VOI_MIN_THRESHOLD = 0.40
VOI_CONE_RADIUS_M = 3.5
PORTAL_MIN_UNKNOWN_AREA_M2 = 2.0
PLATEAU_DEFERRAL_MAX_SEC = 60.0

PORTAL_UNKNOWN = "UNKNOWN"
PORTAL_UNCERTAIN = "UNCERTAIN"
PORTAL_OPEN = "OPEN"
PORTAL_BLOCKED = "BLOCKED"


def binary_entropy(p: float) -> float:
    """Binary Shannon entropy H(p) in bits [0.0, 1.0], peaking at p=0.5."""
    pc = max(1e-6, min(1.0 - 1e-6, float(p)))
    if pc <= 1e-5 or pc >= 1.0 - 1e-5:
        return 0.0
    return float(-(pc * math.log2(pc) + (1.0 - pc) * math.log2(1.0 - pc)))


def estimate_unknown_area_behind_portal(
    grid_data: Optional[Sequence[int]],
    width: int,
    height: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    portal_xy: Tuple[float, float],
    approach_xy: Optional[Tuple[float, float]] = None,
    cone_radius_m: float = VOI_CONE_RADIUS_M,
) -> float:
    """Estimate unknown (-1) area in m^2 in the forward half-disk behind a portal."""
    if grid_data is None or width < 4 or height < 4 or resolution <= 0.0:
        return 0.0
    px, py = float(portal_xy[0]), float(portal_xy[1])
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    use_dir = approach_xy is not None and math.hypot(px - approach_xy[0], py - approach_xy[1]) > 0.15
    if use_dir:
        dx = px - float(approach_xy[0])
        dy = py - float(approach_xy[1])
        dnorm = math.hypot(dx, dy)
        ux, uy = dx / dnorm, dy / dnorm
    else:
        ux, uy = 0.0, 0.0

    rad_c = max(1, int(math.ceil(cone_radius_m / resolution)))
    pc = int(math.floor((px - ox) / resolution))
    pr = int(math.floor((py - oy) / resolution))
    unk_cells = 0
    r2_max = float(cone_radius_m * cone_radius_m)

    # Stride by 2 cells on fine 0.05 m grids for sub-millisecond evaluation
    step = 2 if resolution <= 0.06 else 1
    cell_area = (resolution * step) ** 2

    for rr in range(max(0, pr - rad_c), min(height, pr + rad_c + 1), step):
        wy = oy + (rr + 0.5) * resolution
        dy_c = wy - py
        row_off = rr * width
        for cc in range(max(0, pc - rad_c), min(width, pc + rad_c + 1), step):
            wx = ox + (cc + 0.5) * resolution
            dx_c = wx - px
            d2 = dx_c * dx_c + dy_c * dy_c
            if d2 > r2_max or d2 < 0.04:
                continue
            if use_dir and (dx_c * ux + dy_c * uy) < 0.0:
                continue
            if int(grid_data[row_off + cc]) == -1:
                unk_cells += 1
    return round(unk_cells * cell_area, 2)


@dataclass
class TopoNode:
    node_id: str
    kind: str  # "WAYPOINT" | "PORTAL"
    xy: Tuple[float, float]
    created_mono: float = 0.0
    last_visited_mono: float = 0.0
    visit_count: int = 1
    # Portal-specific fields (only populated when kind == "PORTAL")
    door_id: str = ""
    approach_xy: Optional[Tuple[float, float]] = None
    portal_state: str = PORTAL_UNKNOWN
    p_open: float = 0.50
    p_glass: float = 0.20
    n_obs: int = 0
    n_vlm_obs: int = 0
    blocked_since_mono: Optional[float] = None
    inspected_mono: Optional[float] = None


@dataclass
class TopoEdge:
    u: str
    v: str
    kind: str  # "TRAVERSED" | "PORTAL"
    length_m: float
    portal_node_id: Optional[str] = None
    fail_count: int = 0
    last_fail_mono: float = -1e9


class TopologicalBeliefGraph:
    """Online topological graph of walked waypoints and Bayesian door portals."""

    def __init__(
        self,
        *,
        node_spacing_m: float = NODE_SPACING_M,
        merge_radius_m: float = NODE_MERGE_RADIUS_M,
        hop_lookahead_m: float = HOP_LOOKAHEAD_M,
        lambda_unc: float = LAMBDA_UNC,
        lambda_fail: float = LAMBDA_FAIL,
        blocked_decay_sec: float = PORTAL_BLOCKED_DECAY_SEC,
        voi_min_threshold: float = VOI_MIN_THRESHOLD,
    ) -> None:
        self.node_spacing_m = float(node_spacing_m)
        self.merge_radius_m = float(merge_radius_m)
        self.hop_lookahead_m = float(hop_lookahead_m)
        self.lambda_unc = float(lambda_unc)
        self.lambda_fail = float(lambda_fail)
        self.blocked_decay_sec = float(blocked_decay_sec)
        self.voi_min_threshold = float(voi_min_threshold)

        self.nodes: Dict[str, TopoNode] = {}
        self.edges: Dict[Tuple[str, str], TopoEdge] = {}
        self.adj: Dict[str, List[str]] = {}
        self.home_node_id: Optional[str] = None
        self.current_node_id: Optional[str] = None
        self._wp_seq: int = 0
        self._door_to_node: Dict[str, str] = {}

    @staticmethod
    def _ekey(u: str, v: str) -> Tuple[str, str]:
        return (u, v) if u <= v else (v, u)

    def _add_node(self, node: TopoNode) -> TopoNode:
        self.nodes[node.node_id] = node
        self.adj.setdefault(node.node_id, [])
        return node

    def _upsert_edge(
        self,
        u: str,
        v: str,
        *,
        kind: str,
        portal_node_id: Optional[str] = None,
    ) -> Optional[TopoEdge]:
        if u == v or u not in self.nodes or v not in self.nodes:
            return None
        key = self._ekey(u, v)
        ux, uy = self.nodes[u].xy
        vx, vy = self.nodes[v].xy
        dist = max(0.20, math.hypot(ux - vx, uy - vy))
        if key in self.edges:
            e = self.edges[key]
            e.length_m = dist
            if kind == "TRAVERSED":
                e.kind = "TRAVERSED"
            return e
        e = TopoEdge(u=key[0], v=key[1], kind=kind, length_m=dist, portal_node_id=portal_node_id)
        self.edges[key] = e
        if v not in self.adj[u]:
            self.adj[u].append(v)
        if u not in self.adj[v]:
            self.adj[v].append(u)
        return e

    def nearest_waypoint(self, xy: Tuple[float, float], max_dist_m: Optional[float] = None) -> Optional[TopoNode]:
        rx, ry = float(xy[0]), float(xy[1])
        best: Optional[TopoNode] = None
        best_d = float("inf")
        for n in self.nodes.values():
            if n.kind != "WAYPOINT":
                continue
            d = math.hypot(n.xy[0] - rx, n.xy[1] - ry)
            if d < best_d:
                best_d = d
                best = n
        if best is not None and (max_dist_m is None or best_d <= max_dist_m):
            return best
        return None

    def record_robot_pose(self, xy: Tuple[float, float], now_mono: float) -> str:
        """Record Go2's live pose into the walked-waypoint graph with 1.0 m merge deduplication."""
        rx, ry = float(xy[0]), float(xy[1])
        now_m = float(now_mono)

        if self.home_node_id is None:
            nid = "wp_0"
            self._wp_seq = 1
            self._add_node(
                TopoNode(
                    node_id=nid,
                    kind="WAYPOINT",
                    xy=(round(rx, 3), round(ry, 3)),
                    created_mono=now_m,
                    last_visited_mono=now_m,
                    visit_count=1,
                )
            )
            self.home_node_id = nid
            self.current_node_id = nid
            return nid

        cur = self.nodes[self.current_node_id]  # type: ignore[index]
        dist_from_cur = math.hypot(rx - cur.xy[0], ry - cur.xy[1])

        # Check if we revisited an existing waypoint within merge radius (closes loops cleanly, no duplicates!)
        near = self.nearest_waypoint((rx, ry), max_dist_m=self.merge_radius_m)
        if near is not None:
            near.last_visited_mono = now_m
            if near.node_id != self.current_node_id:
                near.visit_count += 1
                self._upsert_edge(self.current_node_id, near.node_id, kind="TRAVERSED")  # type: ignore[arg-type]
                self.current_node_id = near.node_id
            return near.node_id

        # Otherwise drop a new waypoint once Go2 has moved >= node_spacing_m from current node
        if dist_from_cur >= self.node_spacing_m:
            nid = f"wp_{self._wp_seq}"
            self._wp_seq += 1
            self._add_node(
                TopoNode(
                    node_id=nid,
                    kind="WAYPOINT",
                    xy=(round(rx, 3), round(ry, 3)),
                    created_mono=now_m,
                    last_visited_mono=now_m,
                    visit_count=1,
                )
            )
            self._upsert_edge(self.current_node_id, nid, kind="TRAVERSED")  # type: ignore[arg-type]
            self.current_node_id = nid
            return nid

        return self.current_node_id  # type: ignore[return-value]

    def _transition_portal_state(
        self,
        node: TopoNode,
        belief: DoorBelief,
        robot_xy: Tuple[float, float],
        now_mono: float,
    ) -> str:
        """Gap-free 4-state hysteresis machine: UNKNOWN -> UNCERTAIN -> OPEN | BLOCKED."""
        prev = node.portal_state
        p_open = float(belief.p_open)
        p_glass = float(belief.p_glass)
        n_obs = int(belief.n_obs)
        n_vlm = int(belief.n_vlm_obs)
        lidar_gap = belief.last_lidar_sees_gap

        node.p_open = p_open
        node.p_glass = p_glass
        node.n_obs = n_obs
        node.n_vlm_obs = n_vlm

        if n_obs <= 0:
            node.portal_state = PORTAL_UNKNOWN
            return node.portal_state

        # Correlated glass-first blocking rule (if glass is confirmed, p_open is ignored)
        glass_blocked = (p_glass >= PORTAL_GLASS_BLOCK_P) and (n_vlm >= 2)
        closed_blocked = (p_open <= PORTAL_CLOSED_BLOCK_P) and (n_vlm >= 2 or lidar_gap is False)

        if prev == PORTAL_BLOCKED:
            dist_r = math.hypot(robot_xy[0] - node.xy[0], robot_xy[1] - node.xy[1])
            blocked_age = (
                (float(now_mono) - node.blocked_since_mono)
                if node.blocked_since_mono is not None
                else 0.0
            )
            evidence_cleared = (p_glass <= PORTAL_GLASS_CLEAR_P) and (p_open >= PORTAL_CLOSED_CLEAR_P)
            decayed = (blocked_age >= self.blocked_decay_sec) and (dist_r >= PORTAL_BLOCKED_DECAY_MIN_DIST_M)
            if evidence_cleared or decayed:
                node.portal_state = PORTAL_UNCERTAIN
                node.blocked_since_mono = None
            return node.portal_state

        if glass_blocked or closed_blocked:
            node.portal_state = PORTAL_BLOCKED
            if node.blocked_since_mono is None:
                node.blocked_since_mono = float(now_mono)
            return node.portal_state

        if prev == PORTAL_OPEN:
            if p_open <= PORTAL_OPEN_EXIT_P or p_glass >= PORTAL_GLASS_UNCERTAIN_P:
                node.portal_state = PORTAL_UNCERTAIN
            return node.portal_state

        # prev is UNKNOWN or UNCERTAIN
        if (
            p_glass <= PORTAL_GLASS_CLEAR_P
            and p_open >= PORTAL_OPEN_ENTER_P
            and (lidar_gap is not False)
        ):
            node.portal_state = PORTAL_OPEN
            node.blocked_since_mono = None
        else:
            node.portal_state = PORTAL_UNCERTAIN
        return node.portal_state

    def sync_door_beliefs(
        self,
        door_beliefs: Dict[str, DoorBelief],
        robot_xy: Tuple[float, float],
        now_mono: float,
    ) -> List[str]:
        """Synchronize PORTAL nodes strictly from verified DoorBelief entries."""
        updated_ids: List[str] = []
        for did, belief in (door_beliefs or {}).items():
            nid = self._door_to_node.get(did)
            if nid is None:
                # Merge with an existing portal within 1.2 m if door IDs changed
                for existing_nid, existing in self.nodes.items():
                    if existing.kind == "PORTAL" and math.hypot(
                        existing.xy[0] - belief.xy[0], existing.xy[1] - belief.xy[1]
                    ) <= 1.20:
                        nid = existing_nid
                        self._door_to_node[did] = nid
                        break
            if nid is None:
                nid = f"portal_{did}"
                self._door_to_node[did] = nid
                self._add_node(
                    TopoNode(
                        node_id=nid,
                        kind="PORTAL",
                        xy=(round(float(belief.xy[0]), 3), round(float(belief.xy[1]), 3)),
                        created_mono=float(now_mono),
                        last_visited_mono=float(now_mono),
                        door_id=did,
                        approach_xy=tuple(belief.approach_xy) if belief.approach_xy is not None else None,
                    )
                )
            pnode = self.nodes[nid]
            pnode.xy = (round(float(belief.xy[0]), 3), round(float(belief.xy[1]), 3))
            if belief.approach_xy is not None:
                pnode.approach_xy = (float(belief.approach_xy[0]), float(belief.approach_xy[1]))
            self._transition_portal_state(pnode, belief, robot_xy, now_mono)

            # Attach portal to nearby walked waypoints on either side (within PORTAL_ATTACH_RADIUS_M)
            for wn in self.nodes.values():
                if wn.kind != "WAYPOINT":
                    continue
                if math.hypot(wn.xy[0] - pnode.xy[0], wn.xy[1] - pnode.xy[1]) <= PORTAL_ATTACH_RADIUS_M:
                    self._upsert_edge(wn.node_id, nid, kind="PORTAL", portal_node_id=nid)
            updated_ids.append(nid)
        return updated_ids

    def record_edge_failure(self, u: str, v: str, now_mono: float) -> int:
        """Increment failure counter on an edge (or nearby edges) so Dijkstra reroutes."""
        key = self._ekey(u, v)
        e = self.edges.get(key)
        if e is None:
            return 0
        e.fail_count += 1
        e.last_fail_mono = float(now_mono)
        return e.fail_count

    def record_hop_failure(self, from_xy: Tuple[float, float], target_node_id: str, now_mono: float) -> int:
        """Penalize the edge between robot's nearest waypoint and a failed hop node."""
        src = self.nearest_waypoint(from_xy)
        if src is None or target_node_id not in self.nodes:
            return 0
        key = self._ekey(src.node_id, target_node_id)
        if key in self.edges:
            return self.record_edge_failure(src.node_id, target_node_id, now_mono)
        # If target was a multi-hop lookahead, penalize the first edge along the current shortest path
        path = self.shortest_path(src.node_id, target_node_id, now_mono)
        if len(path) >= 2:
            return self.record_edge_failure(path[0], path[1], now_mono)
        return 0

    def edge_cost(self, edge: TopoEdge, now_mono: float) -> Optional[float]:
        """Compute bounded additive edge cost, or None when edge is BLOCKED."""
        p_trav = 1.0
        if edge.portal_node_id and edge.portal_node_id in self.nodes:
            pnode = self.nodes[edge.portal_node_id]
            if pnode.portal_state == PORTAL_BLOCKED:
                return None
            # Correlated glass-first rule: non-blocked portal traversability = p_open
            p_trav = max(0.05, min(1.0, float(pnode.p_open)))

        # Bounded additive uncertainty penalty (never blows up like d / p_trav)
        cost = float(edge.length_m) + self.lambda_unc * (1.0 - p_trav)

        # Per-edge failure penalty (with cooldown decay after EDGE_FAIL_COOLDOWN_SEC)
        if edge.fail_count > 0:
            fail_age = float(now_mono) - edge.last_fail_mono
            if fail_age < EDGE_FAIL_COOLDOWN_SEC:
                cost += self.lambda_fail * float(edge.fail_count)
                if edge.fail_count >= 2:
                    cost += EDGE_FAIL_PENALTY_M
        return cost

    def shortest_path(
        self,
        src_id: str,
        dst_id: str,
        now_mono: float,
        *,
        exclude_nodes: Optional[set] = None,
    ) -> List[str]:
        """Run Dijkstra over non-blocked edges; returns list of node_ids or [] if unreachable."""
        if src_id not in self.nodes or dst_id not in self.nodes:
            return []
        if src_id == dst_id:
            return [src_id]
        excl = exclude_nodes or set()
        dist: Dict[str, float] = {src_id: 0.0}
        prev: Dict[str, str] = {}
        pq: List[Tuple[float, str]] = [(0.0, src_id)]
        visited: set = set()

        while pq:
            d_u, u = heapq.heappop(pq)
            if u in visited:
                continue
            visited.add(u)
            if u == dst_id:
                break
            for v in self.adj.get(u, []):
                if v in visited or (v in excl and v != dst_id):
                    continue
                edge = self.edges.get(self._ekey(u, v))
                if edge is None:
                    continue
                ec = self.edge_cost(edge, now_mono)
                if ec is None:
                    continue
                nd = d_u + ec
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))

        if dst_id not in prev:
            return []
        path = [dst_id]
        cur = dst_id
        while cur != src_id:
            cur = prev[cur]
            path.append(cur)
        path.reverse()
        return path

    def path_length(self, path: Sequence[str]) -> float:
        if len(path) < 2:
            return 0.0
        total = 0.0
        for a, b in zip(path[:-1], path[1:]):
            e = self.edges.get(self._ekey(a, b))
            if e is not None:
                total += float(e.length_m)
            elif a in self.nodes and b in self.nodes:
                total += math.hypot(
                    self.nodes[a].xy[0] - self.nodes[b].xy[0],
                    self.nodes[a].xy[1] - self.nodes[b].xy[1],
                )
        return total

    def next_return_hop(
        self,
        robot_xy: Tuple[float, float],
        now_mono: float,
        *,
        snap_fn: Optional[Callable[[Tuple[float, float], Tuple[float, float]], Tuple[float, float]]] = None,
        is_occupied_fn: Optional[Callable[[Tuple[float, float]], bool]] = None,
        exclude_nodes: Optional[set] = None,
    ) -> Optional[Dict[str, Any]]:
        """Select the next likely-traversable multi-hop waypoint toward home_node_id.

        - If robot is within DIRECT_HOME_DIST_M (5.0 m) of home, targets home directly.
        - Otherwise follows Dijkstra on G_t and selects the farthest waypoint within
          HOP_LOOKAHEAD_M (4.5 m) along the path.
        - Validates target against live occupancy grid (via is_occupied_fn / snap_fn)
          to handle SLAM loop-closure drift cleanly.
        """
        if self.home_node_id is None or self.home_node_id not in self.nodes:
            return None
        home = self.nodes[self.home_node_id]
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        dist_home = math.hypot(home.xy[0] - rx, home.xy[1] - ry)

        if dist_home <= DIRECT_HOME_DIST_M:
            txy = home.xy
            if is_occupied_fn is not None and is_occupied_fn(txy) and snap_fn is not None:
                txy = snap_fn(txy, (rx, ry))
            return {
                "node_id": home.node_id,
                "xy": txy,
                "is_final_home": True,
                "path_nodes": [home.node_id],
                "path_len_m": round(dist_home, 2),
            }

        src = self.nearest_waypoint((rx, ry))
        if src is None:
            return None
        path = self.shortest_path(src.node_id, self.home_node_id, now_mono, exclude_nodes=exclude_nodes)
        if not path:
            return None

        # Walk forward along the shortest path to pick a hop ~HOP_LOOKAHEAD_M ahead of Go2
        chosen_id = path[-1]
        for nid in path[1:]:
            n = self.nodes[nid]
            d_r = math.hypot(n.xy[0] - rx, n.xy[1] - ry)
            if d_r >= 1.4:
                chosen_id = nid
            if d_r >= self.hop_lookahead_m:
                break

        chosen = self.nodes[chosen_id]
        txy = chosen.xy
        if is_occupied_fn is not None and is_occupied_fn(txy) and snap_fn is not None:
            txy = snap_fn(txy, (rx, ry))

        return {
            "node_id": chosen_id,
            "xy": txy,
            "is_final_home": chosen_id == self.home_node_id,
            "path_nodes": list(path),
            "path_len_m": round(self.path_length(path), 2),
        }

    def select_best_voi_portal(
        self,
        robot_xy: Tuple[float, float],
        now_mono: float,
        *,
        grid_data: Optional[Sequence[int]],
        grid_width: int,
        grid_height: int,
        grid_resolution: float,
        grid_origin_xy: Tuple[float, float],
    ) -> Optional[Dict[str, Any]]:
        """Rank reachable UNCERTAIN portals by VoI = H(p_open) * A_unk / max(1, d_detour)."""
        src = self.nearest_waypoint(robot_xy)
        if src is None:
            return None

        best: Optional[Dict[str, Any]] = None
        best_voi = self.voi_min_threshold
        for pnode in self.nodes.values():
            if pnode.kind != "PORTAL" or pnode.portal_state != PORTAL_UNCERTAIN:
                continue
            if pnode.inspected_mono is not None and (float(now_mono) - pnode.inspected_mono) < 45.0:
                continue
            h_open = binary_entropy(pnode.p_open)
            if h_open < 0.25:
                continue
            a_unk = estimate_unknown_area_behind_portal(
                grid_data,
                grid_width,
                grid_height,
                grid_resolution,
                grid_origin_xy,
                pnode.xy,
                approach_xy=pnode.approach_xy,
            )
            if a_unk < PORTAL_MIN_UNKNOWN_AREA_M2:
                continue
            path = self.shortest_path(src.node_id, pnode.node_id, now_mono)
            d_detour = (
                self.path_length(path)
                if path
                else math.hypot(pnode.xy[0] - robot_xy[0], pnode.xy[1] - robot_xy[1])
            )
            voi = (h_open * a_unk) / max(1.0, d_detour)
            if voi >= best_voi:
                best_voi = voi
                best = {
                    "node_id": pnode.node_id,
                    "door_id": pnode.door_id,
                    "door_xy": pnode.xy,
                    "approach_xy": pnode.approach_xy or robot_xy,
                    "p_open": pnode.p_open,
                    "p_glass": pnode.p_glass,
                    "entropy_bits": round(h_open, 3),
                    "unknown_area_m2": a_unk,
                    "detour_m": round(d_detour, 2),
                    "voi": round(voi, 3),
                }
        return best

    def has_unexplored_reachable_portal(
        self,
        robot_xy: Tuple[float, float],
        now_mono: float,
        *,
        grid_data: Optional[Sequence[int]],
        grid_width: int,
        grid_height: int,
        grid_resolution: float,
        grid_origin_xy: Tuple[float, float],
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Return (True, portal_info) if any reachable OPEN or high-VoI UNCERTAIN portal has A_unk >= 2.0 m^2."""
        src = self.nearest_waypoint(robot_xy)
        if src is None:
            return False, None

        # 1. Check reachable OPEN portals with unexplored area beyond them
        for pnode in self.nodes.values():
            if pnode.kind != "PORTAL" or pnode.portal_state != PORTAL_OPEN:
                continue
            a_unk = estimate_unknown_area_behind_portal(
                grid_data,
                grid_width,
                grid_height,
                grid_resolution,
                grid_origin_xy,
                pnode.xy,
                approach_xy=pnode.approach_xy,
            )
            if a_unk < PORTAL_MIN_UNKNOWN_AREA_M2:
                continue
            path = self.shortest_path(src.node_id, pnode.node_id, now_mono)
            if path:
                return True, {
                    "node_id": pnode.node_id,
                    "door_id": pnode.door_id,
                    "door_xy": pnode.xy,
                    "portal_state": PORTAL_OPEN,
                    "unknown_area_m2": a_unk,
                }

        # 2. Check high-VoI UNCERTAIN portals
        voi_cand = self.select_best_voi_portal(
            robot_xy,
            now_mono,
            grid_data=grid_data,
            grid_width=grid_width,
            grid_height=grid_height,
            grid_resolution=grid_resolution,
            grid_origin_xy=grid_origin_xy,
        )
        if voi_cand is not None:
            return True, {**voi_cand, "portal_state": PORTAL_UNCERTAIN}
        return False, None

    def mark_portal_inspected(self, node_id: str, now_mono: float) -> None:
        if node_id in self.nodes:
            self.nodes[node_id].inspected_mono = float(now_mono)

    def summary(self) -> Dict[str, Any]:
        wp_n = sum(1 for n in self.nodes.values() if n.kind == "WAYPOINT")
        portal_counts = {
            PORTAL_UNKNOWN: 0,
            PORTAL_UNCERTAIN: 0,
            PORTAL_OPEN: 0,
            PORTAL_BLOCKED: 0,
        }
        for n in self.nodes.values():
            if n.kind == "PORTAL":
                portal_counts[n.portal_state] = portal_counts.get(n.portal_state, 0) + 1
        return {
            "waypoints": wp_n,
            "edges": len(self.edges),
            "portals": portal_counts,
        }
