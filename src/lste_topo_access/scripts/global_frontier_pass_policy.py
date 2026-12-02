#!/usr/bin/env python3
"""Unified PASS/SUS policy, wall-backed occlusion detection, and WI quality filter.

This module is deliberately ROS-free so fragment filtering, wall-backed
furniture shadow detection, corridor-extension protection, and dead-end room
PASS fast-exit can be unit-tested deterministically.
"""

from dataclasses import replace
import math
import numpy as np

from global_frontier_topology_grid import grid_line_is_known_free


def _frontier_centroid_rc(frontier_cells):
    if not frontier_cells:
        return None
    n = float(len(frontier_cells))
    return (
        sum(float(c[0]) for c in frontier_cells) / n,
        sum(float(c[1]) for c in frontier_cells) / n,
    )


def _grid_normal_rc(support, unknown=None):
    """Compute unit direction (dr, dc) from frontier arc into its unknown patch."""
    frontier_cells = getattr(support, "frontier_cells", ()) or ()
    fc = _frontier_centroid_rc(frontier_cells)
    seed_cells = getattr(support, "unknown_seed_cells", None)
    if fc is not None and seed_cells:
        uc = _frontier_centroid_rc(seed_cells)
        if uc is not None:
            dr = uc[0] - fc[0]
            dc = uc[1] - fc[1]
            norm = math.hypot(dr, dc)
            if norm > 1e-6:
                return (dr / norm, dc / norm)
    if fc is not None and unknown is not None and frontier_cells:
        unk = np.asarray(unknown, dtype=bool)
        rows, cols = unk.shape
        adj_seeds = set()
        for r, c in frontier_cells:
            ir, ic = int(r), int(c)
            for dr0, dc0 in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = ir + dr0, ic + dc0
                if 0 <= nr < rows and 0 <= nc < cols and unk[nr, nc]:
                    adj_seeds.add((nr, nc))
        if adj_seeds:
            uc = _frontier_centroid_rc(adj_seeds)
            if uc is not None:
                dr = uc[0] - fc[0]
                dc = uc[1] - fc[1]
                norm = math.hypot(dr, dc)
                if norm > 1e-6:
                    return (dr / norm, dc / norm)
    normal_xy = getattr(support, "normal_xy", None)
    if normal_xy is not None:
        try:
            nx, ny = float(normal_xy[0]), float(normal_xy[1])
            norm = math.hypot(nx, ny)
            if norm > 1e-6:
                # Grid row corresponds to +y, col corresponds to +x in ROS OccupancyGrid
                return (ny / norm, nx / norm)
        except (IndexError, TypeError, ValueError):
            pass
    return None


def _local_gap_width_m(support, occupied, resolution, max_scan_m=1.5, unknown=None):
    """Measure free-space throat width perpendicular to frontier normal."""
    if occupied is None or not getattr(support, "frontier_cells", None):
        return float("inf")
    occ = np.asarray(occupied, dtype=bool)
    rows, cols = occ.shape
    center = _frontier_centroid_rc(support.frontier_cells)
    normal_rc = _grid_normal_rc(support, unknown=unknown)
    if center is None or normal_rc is None:
        return float("inf")
    tr, tc = -normal_rc[1], normal_rc[0]
    res = max(1e-6, float(resolution))
    step = 0.5
    max_steps = int(math.ceil((max_scan_m / res) / step))
    dists = []
    for sign in (1.0, -1.0):
        hit = None
        for k in range(1, max_steps + 1):
            r = int(round(center[0] + sign * k * step * tr))
            c = int(round(center[1] + sign * k * step * tc))
            if not (0 <= r < rows and 0 <= c < cols):
                hit = k * step * res
                break
            if occ[r, c]:
                hit = k * step * res
                break
        if hit is None:
            return float("inf")
        dists.append(hit)
    return float(dists[0] + dists[1])


def _arc_span_m(frontier_cells, resolution):
    """Return max Euclidean span (m) across the frontier arc extreme cells."""
    cells = tuple(frontier_cells or ())
    if len(cells) < 2:
        return 0.0
    extremes = (
        min(cells, key=lambda c: c[0]),
        max(cells, key=lambda c: c[0]),
        min(cells, key=lambda c: c[1]),
        max(cells, key=lambda c: c[1]),
    )
    res = max(1e-6, float(resolution))
    max_d2 = 0
    for i, a in enumerate(extremes):
        for b in extremes[i + 1:]:
            d2 = (int(a[0]) - int(b[0])) ** 2 + (int(a[1]) - int(b[1])) ** 2
            if d2 > max_d2:
                max_d2 = d2
    return math.sqrt(float(max_d2)) * res


def _min_occupied_distance_m(occupied, row, col, resolution, max_radius_m=1.5):
    """Return distance (m) from (row, col) to nearest occupied cell within max_radius_m."""
    if occupied is None:
        return float(max_radius_m)
    occ = np.asarray(occupied, dtype=bool)
    res = max(1e-6, float(resolution))
    r_win = max(1, int(math.ceil(float(max_radius_m) / res)))
    r0 = max(0, int(round(row)) - r_win)
    r1 = min(occ.shape[0], int(round(row)) + r_win + 1)
    c0 = max(0, int(round(col)) - r_win)
    c1 = min(occ.shape[1], int(round(col)) + r_win + 1)
    if r0 >= r1 or c0 >= c1:
        return float(max_radius_m)
    occ_rc = np.argwhere(occ[r0:r1, c0:c1])
    if occ_rc.size == 0:
        return float(max_radius_m)
    d2 = (occ_rc[:, 0] + r0 - float(row)) ** 2 + (occ_rc[:, 1] + c0 - float(col)) ** 2
    return min(float(max_radius_m), math.sqrt(float(np.min(d2))) * res)


def _support_is_corner_pocket(
    support,
    occupied,
    unknown,
    resolution,
    *,
    corner_radius_m=0.85,
    max_corner_arc_span_m=0.75,
    min_gap_width_m=0.70,
):
    """Return True when a small frontier arc sits in an enclosed room corner pocket."""
    frontier_cells = getattr(support, "frontier_cells", ()) or ()
    if occupied is None or not frontier_cells:
        return False
    if _arc_span_m(frontier_cells, resolution) >= float(max_corner_arc_span_m):
        return False
    occ = np.asarray(occupied, dtype=bool)
    rows, cols = occ.shape
    center = _frontier_centroid_rc(frontier_cells)
    if center is None:
        return False
    res = max(1e-6, float(resolution))
    max_steps = max(2, int(math.ceil(float(corner_radius_m) / (res * 0.5))))
    hit_angles = []
    for k in range(8):
        ang_deg = k * 45.0
        ang = math.radians(ang_deg)
        dr, dc = math.sin(ang), math.cos(ang)
        for step_idx in range(1, max_steps + 1):
            r = int(round(center[0] + step_idx * 0.5 * dr))
            c = int(round(center[1] + step_idx * 0.5 * dc))
            if not (0 <= r < rows and 0 <= c < cols):
                break
            if occ[r, c]:
                hit_angles.append(ang_deg)
                break
    if not hit_angles:
        return False
    enclosed = len(hit_angles) >= 4
    if not enclosed and len(hit_angles) >= 2:
        for i, a in enumerate(hit_angles):
            for b in hit_angles[i + 1:]:
                diff = abs(a - b) % 360.0
                if diff > 180.0:
                    diff = 360.0 - diff
                if 60.0 <= diff <= 135.0:
                    enclosed = True
                    break
            if enclosed:
                break
    if not enclosed:
        return False
    if _min_occupied_distance_m(occ, center[0], center[1], res, max_radius_m=corner_radius_m) > float(corner_radius_m):
        return False
    normal_rc = _grid_normal_rc(support, unknown=unknown)
    if normal_rc is not None:
        probe_m = max(1.5, float(corner_radius_m) * 1.8)
        probe_steps = max(3, int(math.ceil(probe_m / (res * 0.5))))
        unk = None if unknown is None else np.asarray(unknown, dtype=bool)
        open_corridor = True
        saw_unk = False
        for step_idx in range(1, probe_steps + 1):
            r = int(round(center[0] + step_idx * 0.5 * normal_rc[0]))
            c = int(round(center[1] + step_idx * 0.5 * normal_rc[1]))
            if not (0 <= r < rows and 0 <= c < cols) or occ[r, c]:
                open_corridor = False
                break
            if unk is not None:
                if unk[r, c]:
                    saw_unk = True
                elif saw_unk or step_idx > 3:
                    open_corridor = False
                    break
        if open_corridor and _local_gap_width_m(support, occ, res, unknown=unknown) >= float(min_gap_width_m):
            return False
    return True


def find_open_space_viewpoint_rc(
    center_rc,
    normal_rc,
    known_free,
    occupied,
    resolution,
    *,
    allowed_mask=None,
    min_clearance_m=0.55,
    preferred_clearance_m=0.75,
    min_dist_m=0.45,
    max_dist_m=1.80,
    frontier_cells=None,
):
    """Find a collision-clear, line-of-sight observation cell inside known space."""
    if center_rc is None or known_free is None or occupied is None:
        return None
    free = np.asarray(known_free, dtype=bool)
    occ = np.asarray(occupied, dtype=bool)
    valid = free & (~occ)
    if allowed_mask is not None:
        valid = valid & np.asarray(allowed_mask, dtype=bool)
    rows, cols = valid.shape
    res = max(1e-6, float(resolution))
    r_win = max(2, int(math.ceil(float(max_dist_m) / res)))
    cr, cc = float(center_rc[0]), float(center_rc[1])
    r0 = max(0, int(math.floor(cr)) - r_win)
    r1 = min(rows, int(math.ceil(cr)) + r_win + 1)
    c0 = max(0, int(math.floor(cc)) - r_win)
    c1 = min(cols, int(math.ceil(cc)) + r_win + 1)
    if r0 >= r1 or c0 >= c1:
        return None
    cand_rc = np.argwhere(valid[r0:r1, c0:c1])
    if cand_rc.size == 0:
        return None
    cand_r = cand_rc[:, 0].astype(np.float64) + r0
    cand_c = cand_rc[:, 1].astype(np.float64) + c0
    dist_m = np.hypot(cand_r - cr, cand_c - cc) * res
    keep = (dist_m >= float(min_dist_m)) & (dist_m <= float(max_dist_m))
    if normal_rc is not None:
        known_dot = (cr - cand_r) * float(normal_rc[0]) + (cc - cand_c) * float(normal_rc[1])
        keep = keep & (known_dot >= 0.0)
    if not np.any(keep):
        return None
    cand_r = cand_r[keep].astype(np.int64)
    cand_c = cand_c[keep].astype(np.int64)
    dist_m = dist_m[keep]

    pad_cells = max(2, int(math.ceil((float(preferred_clearance_m) + 0.5) / res)))
    or0 = max(0, r0 - pad_cells)
    or1 = min(rows, r1 + pad_cells)
    oc0 = max(0, c0 - pad_cells)
    oc1 = min(cols, c1 + pad_cells)
    occ_rc = np.argwhere(occ[or0:or1, oc0:oc1])
    cap_clr = float(preferred_clearance_m) + 0.5
    if occ_rc.size == 0:
        clearances = np.full(cand_r.shape[0], cap_clr, dtype=np.float64)
    else:
        occ_r = (occ_rc[:, 0] + or0).astype(np.float64)
        occ_c = (occ_rc[:, 1] + oc0).astype(np.float64)
        d2 = (cand_r[:, None] - occ_r[None, :]) ** 2 + (cand_c[:, None] - occ_c[None, :]) ** 2
        clearances = np.minimum(cap_clr, np.sqrt(np.min(d2, axis=1)) * res)

    ok_idx = np.flatnonzero(clearances >= float(min_clearance_m))
    if ok_idx.size == 0:
        return None

    anchor_r = max(0, min(rows - 1, int(round(cr))))
    anchor_c = max(0, min(cols - 1, int(round(cc))))
    if not free[anchor_r, anchor_c] and frontier_cells:
        free_f = [(int(fr), int(fc)) for fr, fc in frontier_cells if 0 <= int(fr) < rows and 0 <= int(fc) < cols and free[int(fr), int(fc)]]
        if free_f:
            anchor_r, anchor_c = min(free_f, key=lambda cell: (cell[0] - cr) ** 2 + (cell[1] - cc) ** 2)

    score_cap = float(preferred_clearance_m) + 0.35
    order = sorted(
        ok_idx.tolist(),
        key=lambda i: (min(float(clearances[i]), score_cap), -abs(float(dist_m[i]) - 1.0)),
        reverse=True,
    )
    for i in order:
        rr, cc_i = int(cand_r[i]), int(cand_c[i])
        if grid_line_is_known_free(free, rr, cc_i, anchor_r, anchor_c):
            return (rr, cc_i)
    return None


def filter_frontier_supports(
    supports,
    occupied,
    resolution,
    *,
    min_arc_cells=3,
    min_support_cells=6,
    min_gap_width_m=0.70,
    known_free=None,
    unknown=None,
    allowed_viewpoint_mask=None,
    corner_filter_enabled=True,
    corner_radius_m=0.85,
    max_corner_arc_span_m=0.75,
    wall_backed_corner_ray_m=1.4,
    min_viewpoint_clearance_m=0.55,
    protected_portal_rc=(),
    portal_protect_radius_m=1.1,
    cell_xy=None,
    map_to_physical_xy=None,
):
    """Filter tiny fragments, narrow gaps, room-corner pockets, and attach open viewpoints."""
    kept = []
    dropped = []
    res = max(1e-6, float(resolution))
    portal_pts = tuple(protected_portal_rc or ())
    portal_r_cells = float(portal_protect_radius_m) / res
    for idx, support in enumerate(supports or ()):
        frontier_cells = getattr(support, "frontier_cells", ()) or ()
        arc_n = len(frontier_cells)
        sup_n = len(getattr(support, "support_cells", ()) or ())
        if arc_n < int(min_arc_cells) or sup_n < int(min_support_cells):
            dropped.append((idx, "fragment_too_small"))
            continue
        if float(min_gap_width_m) > 0.0 and occupied is not None:
            width = _local_gap_width_m(support, occupied, res, unknown=unknown)
            if width < float(min_gap_width_m):
                dropped.append((idx, "narrow_furniture_gap"))
                continue
        center = _frontier_centroid_rc(frontier_cells)
        is_portal_protected = bool(
            center is not None
            and portal_pts
            and any(
                math.hypot(center[0] - float(pr), center[1] - float(pc)) <= portal_r_cells
                for pr, pc in portal_pts
            )
        )
        if corner_filter_enabled and occupied is not None and not is_portal_protected:
            if _support_is_corner_pocket(
                support,
                occupied,
                unknown,
                res,
                corner_radius_m=corner_radius_m,
                max_corner_arc_span_m=max_corner_arc_span_m,
                min_gap_width_m=min_gap_width_m,
            ):
                dropped.append((idx, "room_corner_pocket"))
                continue
            arc_span = _arc_span_m(frontier_cells, res)
            d_occ = (
                _min_occupied_distance_m(occupied, center[0], center[1], res, max_radius_m=1.0)
                if center is not None
                else 1.0
            )
            if (
                known_free is not None
                and unknown is not None
                and float(wall_backed_corner_ray_m) > 0.0
                and (arc_span < float(max_corner_arc_span_m) or d_occ < 0.65)
                and support_is_wall_backed(
                    support,
                    known_free,
                    unknown,
                    occupied,
                    res,
                    max_ray_m=float(wall_backed_corner_ray_m),
                )
            ):
                dropped.append((idx, "wall_backed_corner"))
                continue
            if known_free is not None and allowed_viewpoint_mask is not None and center is not None:
                normal_rc = _grid_normal_rc(support, unknown=unknown)
                vp_rc = find_open_space_viewpoint_rc(
                    center,
                    normal_rc,
                    known_free,
                    occupied,
                    res,
                    allowed_mask=allowed_viewpoint_mask,
                    min_clearance_m=float(min_viewpoint_clearance_m),
                    frontier_cells=frontier_cells,
                )
                if vp_rc is None:
                    if d_occ < 0.65 and arc_span < max(float(max_corner_arc_span_m), 0.85):
                        relaxed_vp = find_open_space_viewpoint_rc(
                            center,
                            normal_rc,
                            known_free,
                            occupied,
                            res,
                            allowed_mask=allowed_viewpoint_mask,
                            min_clearance_m=min(float(min_viewpoint_clearance_m), 0.45),
                            frontier_cells=frontier_cells,
                        )
                        if relaxed_vp is None:
                            dropped.append((idx, "no_open_space_viewpoint"))
                            continue
                        vp_rc = relaxed_vp
                if vp_rc is not None and callable(cell_xy):
                    try:
                        mx, my = cell_xy(vp_rc[0], vp_rc[1])
                        vp_phys = (
                            (float(mx), float(my))
                            if map_to_physical_xy is None
                            else map_to_physical_xy(float(mx), float(my))
                        )
                        if vp_phys is not None:
                            support = replace(
                                support,
                                preferred_viewpoint_xy=(float(vp_phys[0]), float(vp_phys[1])),
                            )
                    except (TypeError, ValueError):
                        pass
        kept.append(support)
    return tuple(kept), tuple(dropped)


def support_is_wall_backed(
    support,
    known_free,
    unknown,
    occupied,
    resolution,
    *,
    max_ray_m=2.2,
):
    """Return True if unknown patch behind frontier is backed by an observed wall.

    Desks, cabinets, and shelves inside a room cast an unknown shadow against
    the room's already-observed outer wall.  Casting rays along the unknown
    normal hits ``occupied`` within ``max_ray_m`` without opening into known-free
    corridor space.
    """
    if occupied is None or unknown is None or known_free is None:
        return False
    occ = np.asarray(occupied, dtype=bool)
    unk = np.asarray(unknown, dtype=bool)
    free = np.asarray(known_free, dtype=bool)
    rows, cols = occ.shape
    center = _frontier_centroid_rc(getattr(support, "frontier_cells", ()))
    normal_rc = _grid_normal_rc(support, unknown=unk)
    if center is None or normal_rc is None:
        return False
    res = max(1e-6, float(resolution))
    max_steps = max(2, int(math.ceil(float(max_ray_m) / (res * 0.5))))
    base_angle = math.atan2(normal_rc[0], normal_rc[1])
    wall_hits = 0
    for offset_deg in (0.0, -15.0, 15.0):
        ang = base_angle + math.radians(offset_deg)
        dr, dc = math.sin(ang), math.cos(ang)
        saw_unknown = False
        hit_wall = False
        for k in range(2, max_steps + 1):
            r = int(round(center[0] + k * 0.5 * dr))
            c = int(round(center[1] + k * 0.5 * dc))
            if not (0 <= r < rows and 0 <= c < cols):
                break
            if unk[r, c]:
                saw_unknown = True
                continue
            if occ[r, c]:
                if saw_unknown or k <= 4:
                    hit_wall = True
                break
            if free[r, c] and saw_unknown:
                # Re-entered known free space after unknown -> not a dead-end shadow
                hit_wall = False
                break
        if hit_wall:
            wall_hits += 1
    return wall_hits >= 2


def place_is_corridor_extending(
    dfs_stack,
    supports,
    *,
    known_free,
    unknown,
    occupied,
    resolution,
    uncrossed_child_portals=(),
    pending_gp_branches=(),
    corridor_min_unknown_cells=30,
    max_ray_m=2.2,
):
    """Protect root Places, sub-corridors with parents, and open continuations."""
    if len(dfs_stack or ()) <= 1:
        return True
    if uncrossed_child_portals or pending_gp_branches:
        return True
    for support in supports or ():
        sup_n = len(getattr(support, "support_cells", ()) or ())
        if sup_n < int(corridor_min_unknown_cells):
            continue
        if not support_is_wall_backed(
            support, known_free, unknown, occupied, resolution,
            max_ray_m=max_ray_m,
        ):
            return True
    return False


def evaluate_place_pass_policy(
    *,
    lste_state,
    pass_duration_s,
    min_pass_seconds,
    max_pass_seconds,
    dfs_stack,
    place_evidence,
    supports,
    known_free,
    unknown,
    occupied,
    resolution,
    uncrossed_child_portals=(),
    pending_gp_branches=(),
    occluded_check_done=False,
    place_sus_locked=False,
    max_ray_m=2.2,
    corridor_min_unknown_cells=30,
):
    """Unified PASS/SUS corridor-push vs dead-end-room fast-exit policy."""
    if place_sus_locked:
        return {
            "mode": "sus_place_locked",
            "prune_indices": (),
            "fast_exit": False,
            "corridor_extending": False,
            "wall_backed_indices": (),
        }
    state_name = str(lste_state or "").strip().upper()
    if state_name != "PASS":
        return {
            "mode": "explore_all",
            "prune_indices": (),
            "fast_exit": False,
            "corridor_extending": False,
            "wall_backed_indices": (),
        }
    evidence = place_evidence or {}
    if (
        int(evidence.get("target_hits", 0) or 0) > 0
        or int(evidence.get("context_hits", 0) or 0) > 0
    ):
        return {
            "mode": "explore_all",
            "prune_indices": (),
            "fast_exit": False,
            "corridor_extending": False,
            "wall_backed_indices": (),
        }
    supports = tuple(supports or ())
    wall_backed = tuple(
        idx for idx, s in enumerate(supports)
        if support_is_wall_backed(
            s, known_free, unknown, occupied, resolution, max_ray_m=max_ray_m,
        )
    )
    corridor_ext = place_is_corridor_extending(
        dfs_stack,
        supports,
        known_free=known_free,
        unknown=unknown,
        occupied=occupied,
        resolution=resolution,
        uncrossed_child_portals=uncrossed_child_portals,
        pending_gp_branches=pending_gp_branches,
        corridor_min_unknown_cells=corridor_min_unknown_cells,
        max_ray_m=max_ray_m,
    )
    if corridor_ext:
        return {
            "mode": "corridor_fast_push",
            "prune_indices": wall_backed,
            "fast_exit": False,
            "corridor_extending": True,
            "wall_backed_indices": wall_backed,
        }
    dur = max(0.0, float(pass_duration_s or 0.0))
    if dur < float(min_pass_seconds):
        return {
            "mode": "room_pass_observing",
            "prune_indices": wall_backed,
            "fast_exit": False,
            "corridor_extending": False,
            "wall_backed_indices": wall_backed,
        }
    # Bounded 1-step incremental check if a large non-wall-backed shelf shadow
    # remains and we have not yet exceeded max_pass_seconds.
    wall_backed_set = set(wall_backed)
    non_wall_large = [
        (len(getattr(s, "support_cells", ()) or ()), idx)
        for idx, s in enumerate(supports)
        if idx not in wall_backed_set
        and len(getattr(s, "support_cells", ()) or ()) >= max(8, int(corridor_min_unknown_cells) // 2)
    ]
    if non_wall_large and not occluded_check_done and dur < float(max_pass_seconds):
        best_idx = max(non_wall_large)[1]
        prune = tuple(idx for idx in range(len(supports)) if idx != best_idx)
        return {
            "mode": "room_pass_occluded_check",
            "prune_indices": prune,
            "fast_exit": False,
            "corridor_extending": False,
            "wall_backed_indices": wall_backed,
        }
    return {
        "mode": "room_pass_fast_exit",
        "prune_indices": tuple(range(len(supports))),
        "fast_exit": True,
        "corridor_extending": False,
        "wall_backed_indices": wall_backed,
    }
