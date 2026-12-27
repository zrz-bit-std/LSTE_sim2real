"""3-Tier Lexicographic Action Scheduler with Bounded Async Navfn Prefetch (B1/B2).

Strict priority hierarchy:
  Tier 1: Target Hypothesis (approach verified target or bounded parallax step)
  Tier 2: Current active non-negative Place (local frontiers & inner child portals)
  Tier 3: Cross-place expansion (semantic utility / time), DFS parent backtrack,
          automatic deferred-portal unfreeze (D07), and global unknown fallback.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .slim_config import SlimConfig
from .slim_geometry import MapGrid, angle_delta, grid_bfs_path_length, wrap_angle
from .slim_gp_portals import measure_portal_cross_section
from .slim_target_tracker import TargetTracker
from .slim_topo_graph import PortalEdge, TopoGraph


@dataclass(frozen=True)
class ActionCandidate:
    tier: int  # 1, 2, or 3
    kind: str  # target_approach | target_parallax | local_frontier | portal_expand | dfs_backtrack | global_frontier
    goal_xy: Tuple[float, float]
    goal_yaw: float
    path_length_m: float
    initial_heading_rad: float
    utility: float
    portal_id: Optional[int] = None
    place_id: Optional[int] = None
    track_id: int = 0
    candidate_id: str = ""
    junction: Optional[Tuple[float, float]] = None
    through_heading: Optional[float] = None


class BoundedNavfnValidator:
    """Single-worker async Navfn make_plan cache with fast grid-BFS fallback."""

    def __init__(
        self,
        make_plan_fn: Optional[Callable[[Tuple[float, float], Tuple[float, float]], Optional[Tuple[float, float]]]] = None,
        cache_ttl_s: float = 4.0,
        max_cache: int = 48,
    ) -> None:
        self._make_plan_fn = make_plan_fn
        self._cache_ttl_s = float(cache_ttl_s)
        self._max_cache = int(max_cache)
        self._lock = threading.Lock()
        self._cache: "OrderedDict[Tuple[int, int, int, int], Tuple[float, Optional[Tuple[float, float]]]]" = OrderedDict()
        self._inflight: set = set()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slim_navfn")

    @staticmethod
    def _key(start_xy: Tuple[float, float], goal_xy: Tuple[float, float]) -> Tuple[int, int, int, int]:
        return (
            int(round(start_xy[0] * 3.0)),
            int(round(start_xy[1] * 3.0)),
            int(round(goal_xy[0] * 3.0)),
            int(round(goal_xy[1] * 3.0)),
        )

    def evaluate(
        self,
        grid: MapGrid,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        min_clearance: float,
        now: float,
    ) -> Optional[Tuple[float, float]]:
        """Return (path_length_m, initial_heading_rad) or None if unreachable."""
        euclid = math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])
        key = self._key(start_xy, goal_xy)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and (now - hit[0]) <= self._cache_ttl_s:
                self._cache.move_to_end(key)
                res = hit[1]
                if res is None:
                    return None
                if res[0] > max(9.0, 2.6 * euclid + 3.0):
                    bfs_chk = grid_bfs_path_length(grid, start_xy, goal_xy, min_clearance=min_clearance * 0.65)
                    if bfs_chk is None:
                        return None
                return res
            if self._make_plan_fn is not None and key not in self._inflight and len(self._inflight) < 4:
                self._inflight.add(key)
                self._pool.submit(self._run_async, key, start_xy, goal_xy, now)

        # A known clear line needs no grid search while the asynchronous plan is pending.
        if grid.clear_segment(start_xy, goal_xy, min_clearance):
            return euclid, math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])

        # Non-blocking fast grid BFS fallback while Navfn worker is running or offline.
        bfs = grid_bfs_path_length(grid, start_xy, goal_xy, min_clearance=min_clearance * 0.65)
        if bfs is not None:
            return bfs
        # Allow short unobstructed unknown-space direct estimate only if straight LOS avoids occupied walls.
        if 0.25 <= euclid <= 6.0 and not grid.is_occupied_xy(*goal_xy):
            if grid.line_of_sight_clear(start_xy, goal_xy, allow_unknown=True):
                h = math.atan2(goal_xy[1] - start_xy[1], goal_xy[0] - start_xy[0])
                return euclid, h
        return None

    def _run_async(
        self,
        key: Tuple[int, int, int, int],
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        stamp: float,
    ) -> None:
        result = None
        try:
            if self._make_plan_fn is not None:
                result = self._make_plan_fn(start_xy, goal_xy)
        except Exception:
            result = None
        finally:
            with self._lock:
                self._inflight.discard(key)
                self._cache[key] = (stamp, result)
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_cache:
                    self._cache.popitem(last=False)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)


class SlimScheduler:
    """Unified 3-Tier Lexicographic Action Selector with rolling prefetch."""

    def __init__(self, cfg: SlimConfig, validator: Optional[BoundedNavfnValidator] = None) -> None:
        self.cfg = cfg
        self.validator = validator or BoundedNavfnValidator()
        self.prefetched: Optional[ActionCandidate] = None
        self.prefetched_at: float = 0.0
        self.prefetched_map_epoch: int = -1
        self.through_heading: Optional[float] = None

    def clear_prefetch(self) -> None:
        self.prefetched = None

    def is_blocked(
        self,
        xy: Tuple[float, float],
        blocked_zones: Sequence[Tuple[Tuple[float, float], float]],
        now: float,
    ) -> bool:
        return any(
            exp > now and math.hypot(xy[0] - bxy[0], xy[1] - bxy[1]) <= 0.95
            for bxy, exp in blocked_zones
        )

    def _direct(self, grid, start, goal, yaw, kind, blocked, now, **extra):
        margin = self.cfg.robot_radius + self.cfg.min_obstacle_dist
        if self.is_blocked(goal, blocked, now) or not grid.clear_segment(start, goal, margin):
            return None
        dx, dy = goal[0] - start[0], goal[1] - start[1]
        length = math.hypot(dx, dy)
        if length < self.cfg.xy_goal_tolerance + self.cfg.robot_radius:
            return None
        plan = self.validator.evaluate(grid, start, goal, margin, now)
        if plan is None or plan[0] > length + self.cfg.planning_clearance:
            return None
        return ActionCandidate(2, kind, goal, yaw, length, math.atan2(dy, dx), 1.0, **extra)

    def corridor_action(self, grid, topo, xy, yaw, blocked, now, exclude):
        """Prefer an open, unvisited continuation in a locally bounded passage."""
        width = self.cfg.portal_width_max_m
        margin = self.cfg.planning_clearance
        anchor = yaw if self.through_heading is None else self.through_heading
        # Determine the axis from the robot's own pose, including rotated starts.
        # Require opposing wall support, so a free ray across a room cannot claim a corridor.
        def point(theta, d):
            return xy[0] + d * math.cos(theta), xy[1] + d * math.sin(theta)

        def fresh(p):
            if exclude and math.dist(p, exclude) < self.cfg.prefetch_lookahead_m:
                return False
            return not any(math.dist(p, v) < self.cfg.portal_match_radius_m for v in topo.visited_xy)

        options = []
        for offset in (0., math.pi/2, -math.pi/2):
            h = wrap_angle(anchor + offset)
            reach, hit = grid.raycast(xy, h, 2 * width)
            # Missing scan returns can split a passable corridor down the middle.
            # Inspect nearby bearings without crossing unknown cells or changing the axis.
            lanes = [(h, reach)]
            if hit == "unknown":
                spread = math.atan2(margin, 2 * width)
                for step in (1, -1, 2, -2):
                    bearing = h + step * spread
                    lanes.append((bearing, grid.raycast(xy, bearing, 2 * width)[0]))
                lanes.sort(key=lambda item: -item[1])
            if lanes[0][1] - margin < self.cfg.prefetch_lookahead_m:
                continue
            centered = None
            # Follow a supported axis through a gap in one or both walls. The
            # next segment must still be free and point into unvisited space.
            continuing = not offset and self.through_heading is not None
            for d in (0., self.cfg.prefetch_lookahead_m, width, 1.5 * width):
                if d >= lanes[0][1]:
                    break
                p = point(h, d)
                left, ls = grid.raycast(p, h + math.pi/2, width)
                right, rs = grid.raycast(p, h - math.pi/2, width)
                if ls == rs == "occupied" and 2 * margin <= left + right <= width + 2 * margin:
                    centered = (left - right) / 2
                    break
            if centered is None:
                if not continuing:
                    continue
                # Bridge an opening only while a bounded passage remains in view.
                for d in (width / 2, width, 1.5 * width, 2 * width):
                    p = point(h, -d)
                    left, ls = grid.raycast(p, h + math.pi/2, width)
                    right, rs = grid.raycast(p, h - math.pi/2, width)
                    if ls == rs == "occupied" and 2 * margin <= left + right <= width + 2 * margin:
                        break
                else:
                    continue
                centered = 0.
            for bearing, free in lanes:
                reach = free - margin
                if reach < self.cfg.prefetch_lookahead_m:
                    continue
                for dist in (reach, min(reach, width), min(reach, width / 2)):
                    x, y = point(bearing, dist)
                    drift = max(-margin, min(margin, centered)) if bearing == h else 0.
                    goal = (x - drift * math.sin(h), y + drift * math.cos(h))
                    if not fresh(goal):
                        continue
                    cand = self._direct(grid, xy, goal, h, "corridor_advance", blocked, now,
                                        through_heading=h)
                    if cand is not None:
                        if not offset:
                            return cand
                        # Break ties by expanding away from the already covered path,
                        # independent of world axes and of the left/right iteration order.
                        spread = sum(math.dist(goal, p) for p in topo.visited_xy)
                        options.append((topo.semantic_field_score(goal), spread, dist, cand))
                        break
                else:
                    continue
                break
        return max(options, key=lambda v: v[:-1])[-1] if options else None

    def side_probe(self, grid, topo, xy, yaw, active, blocked, now):
        """While passing a bounded side opening, inspect just beyond its throat."""
        axis = active.through_heading
        if active.kind != "corridor_advance" or axis is None:
            return None
        if abs(angle_delta(yaw, axis)) > math.radians(self.cfg.pre_align_exit_deg):
            return None
        width = self.cfg.portal_width_max_m
        # Only leave a through-route if it actually continues beyond this opening.
        forward, hit = grid.raycast(xy, axis, 2 * width)
        if hit == "unknown" and grid.clear_segment(xy, active.goal_xy,
                                                    self.cfg.robot_radius + self.cfg.min_obstacle_dist):
            # A neighboring lane may already be carrying us past a missing scan stripe.
            dx, dy = active.goal_xy[0] - xy[0], active.goal_xy[1] - xy[1]
            forward = max(forward, dx * math.cos(axis) + dy * math.sin(axis))
        if forward < self.cfg.prefetch_lookahead_m:
            return None
        probes = []
        for side in (math.pi/2, -math.pi/2):
            angle = wrap_angle(axis + side)
            geom = measure_portal_cross_section(grid, xy, angle, self.cfg.portal_width_min_m,
                                                width, max_depth=width / 2)
            if geom is None:
                continue
            cx, cy = geom.center_xy
            nx, ny = geom.normal_xy
            if any((p.deferred or p.blocked_until > now or p.crossed)
                   and math.dist(p.geom.center_xy, geom.center_xy) < self.cfg.portal_match_radius_m
                   and abs(angle_delta(p.geom.heading_world, angle)) < math.radians(self.cfg.room_view_core_deg)
                   for p in topo.portals.values()):
                continue
            along = (cx - xy[0]) * math.cos(axis) + (cy - xy[1]) * math.sin(axis)
            if abs(along) > geom.width_m / 2 - self.cfg.robot_radius:
                continue
            # An elbow has no continuing lane beyond the far jamb.
            if forward < along + geom.width_m / 2 + self.cfg.prefetch_lookahead_m:
                continue
            # A pocket needs room for the footprint beyond the opening.
            # Skip recently inspected destinations, never mark them fully explored.
            for depth in (self.cfg.prefetch_lookahead_m + self.cfg.xy_goal_tolerance,
                          self.cfg.prefetch_lookahead_m):
                pt = (cx + depth * nx, cy + depth * ny)
                if any(math.dist(pt, v) < self.cfg.portal_match_radius_m for v in topo.visited_xy):
                    break
                if grid.clearance_at_xy(*pt) < self.cfg.planning_clearance:
                    continue
                # Rejoin on the forward side of the opening, not behind the
                # incoming route. Leave space past the jamb for the next turn.
                shift = along + max(0., geom.width_m / 2 - self.cfg.planning_clearance)
                junction = (xy[0] + shift * math.cos(axis) - self.cfg.robot_radius * nx,
                            xy[1] + shift * math.sin(axis) - self.cfg.robot_radius * ny)
                if not grid.clear_segment(pt, junction, self.cfg.planning_clearance):
                    junction = xy
                cand = self._direct(grid, xy, pt, angle, "side_probe", blocked, now,
                                    junction=junction, through_heading=axis)
                if cand is not None:
                    probes.append((topo.semantic_field_score(pt), cand))
                    break
        return max(probes, key=lambda e: e[0])[1] if probes else None

    def return_from_probe(self, grid, topo, xy, probe, blocked, now):
        # Retain a promising room if there is still useful local work inside it.
        place = topo.places.get(topo.current_place_id)
        if place and place.semantic_score > 0.5 and topo.current_frontiers:
            self.through_heading = None
            return None
        return self._direct(grid, xy, probe.junction, probe.through_heading, "probe_return",
                            blocked, now, through_heading=probe.through_heading)

    def choose_action(
        self,
        grid: MapGrid,
        topo: TopoGraph,
        tracker: TargetTracker,
        robot_xy: Tuple[float, float],
        robot_yaw: float,
        blocked_zones: Sequence[Tuple[Tuple[float, float], float]],
        now: float,
        active_heading: Optional[float] = None,
        active_rem_m: float = 0.0,
        exclude_near_xy: Optional[Tuple[float, float]] = None,
        target_only: bool = False,
    ) -> Optional[ActionCandidate]:
        """Select highest-priority reachable candidate across Tiers 1 -> 2 -> 3."""
        # --- TIER 1: Target Hypothesis (Approach or On-Demand Parallax) ---
        t_props = tracker.propose_goals(
            grid, robot_xy, robot_yaw,
            active_route_heading=active_heading,
            active_route_rem_m=active_rem_m,
        )
        for idx, tp in enumerate(t_props):
            if self.is_blocked(tp.goal_xy, blocked_zones, now):
                continue
            eval_res = self.validator.evaluate(grid, robot_xy, tp.goal_xy, self.cfg.robot_radius, now)
            if eval_res is None:
                continue
            plen, ihead = eval_res
            if tp.kind == "target_parallax":
                direct = math.hypot(tp.goal_xy[0] - robot_xy[0], tp.goal_xy[1] - robot_xy[1])
                if plen > direct + self.cfg.xy_goal_tolerance:
                    continue
            return ActionCandidate(
                tier=1,
                kind=tp.kind,
                goal_xy=tp.goal_xy,
                goal_yaw=tp.goal_yaw,
                path_length_m=plen,
                initial_heading_rad=ihead,
                utility=100.0 - plen,
                track_id=tp.track_id,
                candidate_id=f"t{tp.track_id}_{tp.kind}_{idx}",
            )

        if target_only:
            return None

        # --- TIER 2: Evaluate child entrances before advancing across a junction. ---
        cur_place = topo.places.get(topo.current_place_id)
        explore_local = cur_place is not None and not cur_place.exhausted and not cur_place.deferred
        tier2_cands: List[ActionCandidate] = []
        if explore_local:
            # 2a. Inner uncrossed child portals belonging to current Place (preserves env06 B2->B3).
            for portal in topo.uncrossed_portals(now, include_deferred=False):
                if portal.src_place_id != cur_place.place_id:
                    continue
                cand = self._score_portal_candidate(
                    tier=2, grid=grid, topo=topo, portal=portal, robot_xy=robot_xy,
                    robot_yaw=robot_yaw, blocked_zones=blocked_zones, now=now,
                    exclude_near_xy=exclude_near_xy,
                )
                if cand is not None:
                    tier2_cands.append(cand)

        # Preserve positive child evidence and deferred side turns. Otherwise
        # prefer an open continuation to a nearby fragment behind the robot.
        # While resuming a pass, use the same evidence level as for remaining
        # inside a room. Weak peeks still participate in normal local scoring.
        threshold = 0.5 if self.through_heading is not None else 0.
        positive = [c for c in tier2_cands
                    if topo.portals[c.portal_id].peek_score > threshold
                    and all(math.dist(c.goal_xy, p) >= self.cfg.portal_match_radius_m
                            for p in topo.visited_xy)]
        if positive:
            return max(positive, key=lambda c: c.utility)
        through = self.corridor_action(grid, topo, robot_xy, robot_yaw, blocked_zones, now,
                                       exclude_near_xy)
        if through is not None:
            return through

        if explore_local:
            # 2b. Local unknown frontiers inside current Place (smooth greedy nearest + heading).
            for fr in topo.current_frontiers:
                if math.hypot(fr.viewpoint_xy[0] - robot_xy[0], fr.viewpoint_xy[1] - robot_xy[1]) < 0.68:
                    continue
                if exclude_near_xy is not None and math.hypot(
                    fr.viewpoint_xy[0] - exclude_near_xy[0], fr.viewpoint_xy[1] - exclude_near_xy[1]
                ) < 0.75:
                    continue
                if self.is_blocked(fr.viewpoint_xy, blocked_zones, now):
                    continue
                eval_res = self.validator.evaluate(grid, robot_xy, fr.viewpoint_xy, self.cfg.robot_radius, now)
                if eval_res is None:
                    continue
                plen, ihead = eval_res
                turn = abs(angle_delta(ihead, robot_yaw))
                # Strongly reward straight-ahead continuation & larger unknown arc.
                sem_f = topo.semantic_field_score(fr.centroid_xy)
                sem_mult = max(0.25, 1.0 + 1.8 * sem_f)
                cost = plen + 1.15 * turn
                util = sem_mult * (1.0 + 0.18 * min(fr.arc_width_m, 3.0)) / max(0.5, cost)
                tier2_cands.append(
                    ActionCandidate(
                        tier=2,
                        kind="local_frontier",
                        goal_xy=fr.viewpoint_xy,
                        goal_yaw=fr.viewpoint_yaw,
                        path_length_m=plen,
                        initial_heading_rad=ihead,
                        utility=util,
                        place_id=cur_place.place_id,
                        candidate_id=fr.cluster_id,
                    )
                )

            if tier2_cands:
                # Inside non-root room with an inner doorway (e.g. B2->B3), prefer positive/neutral child portal.
                tier2_cands.sort(key=lambda c: c.utility, reverse=True)
                return tier2_cands[0]

        # --- TIER 3a: Global Uncrossed Non-Deferred Portals ---
        tier3_portals: List[ActionCandidate] = []
        for portal in topo.uncrossed_portals(now, include_deferred=False):
            cand = self._score_portal_candidate(
                tier=3, grid=grid, topo=topo, portal=portal, robot_xy=robot_xy,
                robot_yaw=robot_yaw, blocked_zones=blocked_zones, now=now,
                exclude_near_xy=exclude_near_xy,
            )
            if cand is not None:
                tier3_portals.append(cand)
        if tier3_portals:
            tier3_portals.sort(key=lambda c: c.utility, reverse=True)
            return tier3_portals[0]

        # --- TIER 3b: DFS Parent Backtrack ---
        if cur_place is not None and cur_place.parent_id is not None:
            parent = topo.places.get(cur_place.parent_id)
            if parent is not None:
                back_xy = parent.anchor_xy
                if cur_place.entry_portal_id in topo.portals:
                    ep = topo.portals[cur_place.entry_portal_id]
                    back_xy = (
                        ep.geom.center_xy[0] - 0.65 * ep.geom.normal_xy[0],
                        ep.geom.center_xy[1] - 0.65 * ep.geom.normal_xy[1],
                    )
                near_excl = exclude_near_xy is not None and math.hypot(
                    back_xy[0] - exclude_near_xy[0], back_xy[1] - exclude_near_xy[1]
                ) < 0.75
                if not near_excl and not self.is_blocked(back_xy, blocked_zones, now):
                    eval_res = self.validator.evaluate(grid, robot_xy, back_xy, self.cfg.robot_radius, now)
                    if eval_res is not None:
                        plen, ihead = eval_res
                        if plen >= 0.75 and math.hypot(back_xy[0] - robot_xy[0], back_xy[1] - robot_xy[1]) >= 0.72:
                            return ActionCandidate(
                                tier=3,
                                kind="dfs_backtrack",
                                goal_xy=back_xy,
                                goal_yaw=ihead,
                                path_length_m=plen,
                                initial_heading_rad=ihead,
                                utility=0.5 / max(1.0, plen),
                                place_id=parent.place_id,
                                candidate_id=f"backtrack_p{parent.place_id}",
                            )

        # --- TIER 3c: Auto-Unfreeze Deferred Portals (D07) ---
        unfrozen = topo.unfreeze_nearest_deferred(robot_xy, now)
        if unfrozen is not None:
            cand = self._score_portal_candidate(
                tier=3, grid=grid, topo=topo, portal=unfrozen, robot_xy=robot_xy,
                robot_yaw=robot_yaw, blocked_zones=blocked_zones, now=now,
                exclude_near_xy=None, allow_defer=False,
            )
            if cand is not None:
                return cand

        # --- TIER 3d: Global Unknown Frontier Fallback (guarantees zero empty-wait deadlock) ---
        global_frontiers = topo._extract_frontiers(grid, grid.free_mask, place_id=0)
        best_fb: Optional[ActionCandidate] = None
        for fr in global_frontiers:
            if math.hypot(fr.viewpoint_xy[0] - robot_xy[0], fr.viewpoint_xy[1] - robot_xy[1]) < 0.68:
                continue
            if exclude_near_xy is not None and math.hypot(
                fr.viewpoint_xy[0] - exclude_near_xy[0], fr.viewpoint_xy[1] - exclude_near_xy[1]
            ) < 0.75:
                continue
            if self.is_blocked(fr.viewpoint_xy, blocked_zones, now):
                continue
            eval_res = self.validator.evaluate(grid, robot_xy, fr.viewpoint_xy, self.cfg.robot_radius, now)
            if eval_res is None:
                continue
            plen, ihead = eval_res
            turn = abs(angle_delta(ihead, robot_yaw))
            sem_f = topo.semantic_field_score(fr.centroid_xy)
            util = max(0.25, 1.0 + 1.8 * sem_f) / max(0.5, plen + 0.85 * turn)
            cand = ActionCandidate(
                tier=3,
                kind="global_frontier",
                goal_xy=fr.viewpoint_xy,
                goal_yaw=fr.viewpoint_yaw,
                path_length_m=plen,
                initial_heading_rad=ihead,
                utility=util,
                candidate_id=f"global_{fr.cluster_id}",
            )
            if best_fb is None or cand.utility > best_fb.utility:
                best_fb = cand
        return best_fb

    def _score_portal_candidate(
        self,
        tier: int,
        grid: MapGrid,
        topo: TopoGraph,
        portal: PortalEdge,
        robot_xy: Tuple[float, float],
        robot_yaw: float,
        blocked_zones: Sequence[Tuple[Tuple[float, float], float]],
        now: float,
        exclude_near_xy: Optional[Tuple[float, float]] = None,
        allow_defer: bool = True,
    ) -> Optional[ActionCandidate]:
        goal_xy = None
        for margin in (0.90, 0.65):
            cand_xy = portal.entry_goal_xy(margin=margin)
            if grid.is_occupied_xy(*cand_xy):
                continue
            if not grid.line_of_sight_clear(portal.geom.center_xy, cand_xy, allow_unknown=True):
                continue
            if grid.clearance_at_xy(*cand_xy) < (0.42 if margin > 0.75 else 0.36):
                continue
            if margin > 0.75 and not grid.is_free_xy(*cand_xy):
                continue
            goal_xy = cand_xy
            break
        if goal_xy is None:
            return None
        if math.hypot(goal_xy[0] - robot_xy[0], goal_xy[1] - robot_xy[1]) < 0.72:
            portal.crossed = True
            return None
        if exclude_near_xy is not None and math.hypot(
            goal_xy[0] - exclude_near_xy[0], goal_xy[1] - exclude_near_xy[1]
        ) < 0.75:
            return None
        if self.is_blocked(goal_xy, blocked_zones, now):
            return None
        eval_res = self.validator.evaluate(grid, robot_xy, goal_xy, self.cfg.robot_radius, now)
        if eval_res is None:
            return None
        plen, ihead = eval_res
        turn = abs(angle_delta(ihead, robot_yaw))
        # Defer sharp side turns (> 60 deg) into any negative-semantic peeked room (e.g. env04 west / env05 a1).
        if allow_defer and turn > math.radians(self.cfg.room_turn_defer_deg) and portal.peek_score < -0.02:
            portal.deferred = True
            return None
        # Semantic utility per unit expected travel+turn time (strong reward for task-relevant rooms).
        field_s = topo.semantic_field_score(goal_xy)
        combined_s = max(-0.95, min(1.5, portal.peek_score + 0.85 * field_s))
        if allow_defer and turn > math.radians(self.cfg.room_turn_defer_deg) and combined_s < -0.05:
            portal.deferred = True
            return None
        sem_gain = 1.0 + max(0.0, combined_s) * 4.5 + min(0.0, combined_s) * 0.90
        sem_gain = max(0.20, sem_gain)
        est_time = (plen / max(0.2, self.cfg.max_linear_speed)) + 1.3 * (turn / max(0.3, self.cfg.max_angular_speed)) + 0.6
        portal_yaw = math.atan2(portal.geom.normal_xy[1], portal.geom.normal_xy[0])
        return ActionCandidate(
            tier=tier,
            kind="portal_expand",
            goal_xy=goal_xy,
            goal_yaw=portal_yaw,
            path_length_m=plen,
            initial_heading_rad=ihead,
            utility=sem_gain / est_time,
            portal_id=portal.portal_id,
            place_id=portal.src_place_id,
            candidate_id=f"portal_{portal.portal_id}",
        )

    def update_prefetch(
        self,
        grid: MapGrid,
        topo: TopoGraph,
        tracker: TargetTracker,
        robot_xy: Tuple[float, float],
        robot_yaw: float,
        active_goal_xy: Tuple[float, float],
        blocked_zones: Sequence[Tuple[Tuple[float, float], float]],
        now: float,
    ) -> Optional[ActionCandidate]:
        """B1: Rolling prefetch of the successor candidate while approaching active_goal_xy."""
        if (
            self.prefetched is not None
            and (now - self.prefetched_at) <= 1.2
            and self.prefetched_map_epoch == grid.epoch
        ):
            return self.prefetched
        # Predict robot pose at active_goal_xy so the prefetched successor is already verified from near there.
        cand = self.choose_action(
            grid=grid,
            topo=topo,
            tracker=tracker,
            robot_xy=robot_xy,
            robot_yaw=robot_yaw,
            blocked_zones=blocked_zones,
            now=now,
            exclude_near_xy=active_goal_xy,
        )
        if cand is not None:
            self.prefetched = cand
            self.prefetched_at = now
            self.prefetched_map_epoch = grid.epoch
        return cand
