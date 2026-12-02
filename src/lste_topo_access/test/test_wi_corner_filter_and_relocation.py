#!/usr/bin/env python3
"""Regression tests for room-corner WI filtering, pinhole sealing, and off-wall relocation."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from global_frontier_candidate_work_items import (  # noqa: E402
    GlobalFrontierCandidateWorkItemMixin,
)
from global_frontier_models import FrontierSelectionRequest  # noqa: E402
from global_frontier_pass_policy import (  # noqa: E402
    _grid_normal_rc,
    _local_gap_width_m,
    filter_frontier_supports,
    support_is_wall_backed,
)
from global_frontier_work_item_components import (  # noqa: E402
    ObservationSupport,
    observation_supports,
)
from global_frontier_work_items import PlaceWorkItemLedger  # noqa: E402


class RealCoordinateNormalAndLeakTest(unittest.TestCase):
    def test_grid_normal_and_wall_backed_under_real_odom_transform(self):
        res = 0.1
        origin_x, origin_y = -20.0, -20.0
        free = np.zeros((50, 50), dtype=bool)
        unknown = np.zeros((50, 50), dtype=bool)
        occ = np.zeros((50, 50), dtype=bool)

        free[15:35, 10:25] = True
        unknown[20:28, 25:31] = True
        occ[18:30, 31] = True

        frontier = np.zeros((50, 50), dtype=bool)
        frontier[20:28, 24] = True

        def cell_xy(r, c):
            return (origin_x + (c + 0.5) * res, origin_y + (r + 0.5) * res)

        # Non-zero rotation + translation so odom support_cells live in a different frame
        ang = 0.35
        ca, sa = math.cos(ang), math.sin(ang)

        def map_to_phys(x, y):
            return (5.0 + ca * x - sa * y, -3.0 + sa * x + ca * y)

        supports = observation_supports(
            frontier,
            unknown,
            cell_xy=cell_xy,
            map_to_physical_xy=map_to_phys,
            resolution=res,
            sensor_horizon_m=3.0,
            occupied=occ,
        )
        self.assertEqual(len(supports), 1)
        sup = supports[0]
        normal_rc = _grid_normal_rc(sup, unknown=unknown)
        self.assertIsNotNone(normal_rc)
        # Unknown lies in +col direction -> normal_rc ~ (0, +1)
        self.assertGreater(normal_rc[1], 0.9)
        self.assertLess(abs(normal_rc[0]), 0.2)
        self.assertTrue(
            support_is_wall_backed(sup, free, unknown, occ, resolution=res, max_ray_m=2.0)
        )
        # Wide open tangent along row direction should exceed 0.70 m
        self.assertGreater(_local_gap_width_m(sup, occ, res, unknown=unknown), 0.70)

    def test_pinched_diagonal_corner_seam_does_not_flood_exterior(self):
        res = 0.1
        free = np.zeros((60, 60), dtype=bool)
        unknown = np.ones((60, 60), dtype=bool)
        occ = np.zeros((60, 60), dtype=bool)

        # Room interior [10:25, 10:25]
        free[10:25, 10:25] = True
        # Top wall with a 1-cell pinhole at (25, 24)
        occ[25, 10:24] = True
        occ[25, 25:35] = True
        occ[10:25, 25] = True
        unknown[free | occ] = False

        frontier = np.zeros((60, 60), dtype=bool)
        frontier[24, 24] = True
        frontier[24, 23] = True
        frontier[24, 22] = True

        supports = observation_supports(
            frontier,
            unknown,
            cell_xy=lambda r, c: ((c + 0.5) * res, (r + 0.5) * res),
            resolution=res,
            sensor_horizon_m=5.0,
            occupied=occ,
        )
        # Exterior unknown must not be flooded through the 1-cell pinched gap
        self.assertEqual(len(supports), 1)
        self.assertEqual(len(supports[0].support_cells), 1)


class CornerPocketFilterTest(unittest.TestCase):
    def _build_corner_and_doorway(self):
        res = 0.1
        free = np.zeros((80, 80), dtype=bool)
        unknown = np.zeros((80, 80), dtype=bool)
        occ = np.zeros((80, 80), dtype=bool)

        # Room interior [10:60, 10:60]
        free[10:60, 10:60] = True
        # Outer walls on top (row 60) and right (col 60)
        occ[60, 10:61] = True
        occ[10:61, 60] = True

        # 1) Small 90-degree corner pocket near (59, 59): 4x4 unknown pocket
        free[56:60, 56:60] = False
        unknown[57:60, 57:60] = True
        corner_arc = frozenset([(56, 57), (56, 58), (56, 59), (57, 56), (58, 56), (59, 56)])
        corner_sup = ObservationSupport(
            frontier_cells=corner_arc,
            support_cells=frozenset((r, c) for r in range(57, 60) for c in range(57, 60)),
            unknown_seed_cells=frozenset([(57, 57), (57, 58), (58, 57)]),
        )

        # 2) Tight wall-backed pocket along right wall (rows 32..40, cols 57..59 -> 0.80 m span)
        free[32:41, 57:60] = False
        unknown[32:41, 57:60] = True
        wb_arc = frozenset([(r, 56) for r in range(32, 41)])
        wb_sup = ObservationSupport(
            frontier_cells=wb_arc,
            support_cells=frozenset((r, c) for r in range(32, 41) for c in range(57, 60)),
            unknown_seed_cells=frozenset([(r, 57) for r in range(32, 41)]),
        )

        # 3) Genuine wide doorway in bottom wall (row 10, cols 25..34 -> 1.0 m wide)
        occ[10, 10:25] = True
        occ[10, 35:61] = True
        unknown[0:10, 24:36] = True
        door_arc = frozenset([(11, c) for c in range(25, 35)])
        door_sup = ObservationSupport(
            frontier_cells=door_arc,
            support_cells=frozenset((r, c) for r in range(2, 11) for c in range(25, 35)),
            unknown_seed_cells=frozenset([(10, c) for c in range(25, 35)]),
        )
        return res, free, unknown, occ, corner_sup, wb_sup, door_sup

    def test_drops_corner_and_wall_backed_but_keeps_doorway_and_portal(self):
        res, free, unknown, occ, corner_sup, wb_sup, door_sup = self._build_corner_and_doorway()
        kept, dropped = filter_frontier_supports(
            [corner_sup, wb_sup, door_sup],
            occ,
            res,
            min_arc_cells=3,
            min_support_cells=6,
            min_gap_width_m=0.70,
            known_free=free,
            unknown=unknown,
            allowed_viewpoint_mask=free,
            corner_filter_enabled=True,
            cell_xy=lambda r, c: ((c + 0.5) * res, (r + 0.5) * res),
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].frontier_cells, door_sup.frontier_cells)
        self.assertIsNotNone(kept[0].preferred_viewpoint_xy)
        self.assertEqual(
            dropped,
            ((0, "room_corner_pocket"), (1, "wall_backed_corner")),
        )

        # Portal protection preserves a corner-adjacent support if a portal is registered there
        kept_prot, dropped_prot = filter_frontier_supports(
            [corner_sup],
            occ,
            res,
            known_free=free,
            unknown=unknown,
            allowed_viewpoint_mask=free,
            corner_filter_enabled=True,
            protected_portal_rc=((57.0, 57.0),),
        )
        self.assertEqual(len(kept_prot), 1)
        self.assertEqual(dropped_prot, ())


class OffWallViewpointRelocationTest(unittest.TestCase):
    def _make_host(self):
        class Host(GlobalFrontierCandidateWorkItemMixin):
            pass

        host = Host()
        host.place_work_items = PlaceWorkItemLedger(merge_radius=0.8)
        host.wi_open_space_relocation_enabled = True
        host.wi_min_wall_clearance_m = 0.60
        host.frontier_approach_distance = 1.0
        host.completed_radius = 0.95
        host.candidate_costmap_distance = lambda _val, _x, _y: 1.0
        host.frontier_information = lambda _unk, _r, _c: 10.0
        host.cell_xy = lambda _msg, r, c: ((c + 0.5) * 0.1, (r + 0.5) * 0.1)

        def nearest(_msg, steps, dx, dy):
            c = max(0, min(steps.shape[1] - 1, int(round(dx / 0.1))))
            r = max(0, min(steps.shape[0] - 1, int(round(dy / 0.1))))
            if steps[r, c] >= 0:
                return (r, c)
            reach = np.argwhere(steps >= 0)
            if reach.size == 0:
                return None
            idx = int(np.argmin((reach[:, 0] - r) ** 2 + (reach[:, 1] - c) ** 2))
            return int(reach[idx, 0]), int(reach[idx, 1])

        host.nearest_reachable_cell = nearest
        return host

    def test_selection_request_carries_known_free_and_pushes_viewpoint_off_wall(self):
        req_fields = getattr(FrontierSelectionRequest, "__dataclass_fields__", {})
        self.assertIn("known_free", req_fields)

        host = self._make_host()
        host.place_work_items._new_item(
            1,
            frozenset([(1, 1)]),
            0.0,
            anchor_xy=(4.0, 2.0),
            normal_xy=(1.0, 0.0),
        )
        free = np.ones((40, 50), dtype=bool)
        occ = np.zeros((40, 50), dtype=bool)
        # Wall right above the normal viewpoint (x=3.0, y=2.0 -> r=20, c=30)
        occ[23, 20:42] = True
        free[23, 20:42] = False

        loose_steps = np.ones((40, 50), dtype=np.float32) * 5.0
        loose_steps[23, 20:42] = -1.0
        # strict_steps excludes cells within 0.45 m of row 23 (rows 19..27)
        strict_steps = loose_steps.copy()
        strict_steps[19:28, 18:44] = -1.0

        msg = SimpleNamespace(
            header=SimpleNamespace(frame_id="map"),
            info=SimpleNamespace(
                resolution=0.1,
                origin=SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0)),
            ),
        )
        req = FrontierSelectionRequest(
            message=msg,
            steps=loose_steps,
            unknown=~free,
            occupied=occ,
            now=1.0,
            excluded=None,
            validation=object(),
            robot_map=(1.0, 1.0),
            heading_reference=0.0,
            max_heading_delta=None,
            route_seed=(10, 10),
            semantic_hint=None,
            semantic_pursuit=False,
            preferred_steps=strict_steps,
            preferred_mask=strict_steps >= 0,
            selection_tier="strict_clearance",
            route_anchor_xy=(1.0, 1.0),
            score_path_from_steps=False,
            components=SimpleNamespace(epoch=1),
            allowed_region_tiers=None,
            allow_portal_transitions=False,
            known_free=free,
        )
        ctx = SimpleNamespace(source_place_id=1)
        candidates = host.pending_local_work_item_candidates(req, ctx, None, None)
        self.assertEqual(len(candidates), 1)
        cand = candidates[0][2]
        clr = host._cell_obstacle_clearance_m(occ, cand.row, cand.col, 0.1, max_radius_m=1.2)
        self.assertGreaterEqual(clr, 0.60)
        self.assertGreaterEqual(strict_steps[cand.row, cand.col], 0.0)


    def test_two_cell_wall_seam_does_not_leak_unknown_patch(self):
        from global_frontier_work_item_components import _local_unknown_patch
        unknown = np.ones((20, 20), dtype=bool)
        occ = np.zeros((20, 20), dtype=bool)
        # Wall at row=10 with a 2-cell gap at col=10,11 (occupied at col=9 and col=12)
        occ[10, :10] = True
        occ[10, 12:] = True
        unknown[10, :10] = False
        unknown[10, 12:] = False
        unknown[:10, :] = False
        seeds = {(10, 10), (10, 11)}
        patch = _local_unknown_patch(
            unknown, seeds, {(9, 10), (9, 11)}, horizon_cells=10, occupied=occ,
        )
        self.assertFalse(any(r >= 11 for r, _c in patch))

    def test_wide_room_corner_dropped_and_doorway_preserved(self):
        from global_frontier_pass_policy import filter_frontier_supports
        from global_frontier_work_item_components import ObservationSupport
        res = 0.05  # 5 cm
        occ = np.zeros((100, 100), dtype=bool)
        # Room corner walls at r=10 and c=10
        occ[10, 10:90] = True
        occ[10:90, 10] = True
        # Wide corner arc (span ~ 1.2 m = 24 cells) near (12, 12)..(30, 12)
        corner_arc = frozenset((r, 12) for r in range(13, 35))
        corner_sup = ObservationSupport(
            frontier_cells=corner_arc,
            support_cells=frozenset((r, 11) for r in range(13, 35)),
            unknown_seed_cells=frozenset((r, 11) for r in range(13, 35)),
        )
        # 0.90 m doorway opening at r=70, c=50..68 (walls at r=70, c<50 and c>=68)
        occ[70, 10:50] = True
        occ[70, 68:90] = True
        free = np.zeros((100, 100), dtype=bool)
        free[11:70, 11:90] = True
        free[occ] = False
        unk = (~free) & (~occ)
        door_arc = frozenset((69, c) for c in range(51, 67))
        door_sup = ObservationSupport(
            frontier_cells=door_arc,
            support_cells=frozenset((r, c) for r in range(70, 95) for c in range(51, 67)),
            unknown_seed_cells=frozenset((70, c) for c in range(51, 67)),
        )
        kept, dropped = filter_frontier_supports(
            (corner_sup, door_sup), occ, res,
            known_free=free, unknown=unk,
            corner_filter_enabled=True,
            corner_radius_m=1.35,
            max_corner_arc_span_m=1.80,
            is_child_room=True,
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0], door_sup)
        self.assertEqual(dropped[0][1], "room_corner_pocket")

    def test_prune_corner_work_items_clears_stale_wall_corner_but_keeps_protected(self):
        from global_frontier_pass_policy import anchor_is_corner_dead_end
        from global_frontier_work_items import PlaceWorkItemLedger, WORK_RESOLVED, WORK_UNRESOLVED
        res = 0.05
        occ = np.zeros((100, 100), dtype=bool)
        occ[10, 10:90] = True
        occ[10:90, 10] = True
        free = np.zeros((100, 100), dtype=bool)
        free[11:90, 11:90] = True
        unk = (~free) & (~occ)

        ledger = PlaceWorkItemLedger(0.8, 0.8)
        # Corner WI at (r=18, c=18) -> 0.40 m from both walls
        wi_corner = ledger.ensure_place_work_item_for_test if hasattr(ledger, "ensure_place_work_item_for_test") else None
        del wi_corner
        from global_frontier_work_item_components import ObservationSupport
        s_corner = ObservationSupport(
            frontier_cells=frozenset([(18, 18), (18, 19), (19, 18)]),
            support_cells=frozenset((r, c) for r in range(15, 20) for c in range(15, 20)),
            anchor_xy=(18 * res, 18 * res),
            normal_xy=(-0.7, -0.7),
        )
        s_hs = ObservationSupport(
            frontier_cells=frozenset([(50, 18), (51, 18), (52, 18)]),
            support_cells=frozenset((r, c) for r in range(48, 54) for c in range(15, 20)),
            anchor_xy=(18 * res, 50 * res),
            normal_xy=(-1.0, 0.0),
        )
        ledger.reconcile(2, (s_corner, s_hs), now=1.0)
        hs_rc = ((50, 20),)

        def _ev(item):
            ax, ay = item["anchor_xy"]
            return anchor_is_corner_dead_end(
                (ay / res, ax / res),
                item.get("normal_xy"),
                free, unk, occ, res,
                corner_radius_m=1.35,
                semantic_hotspot_rc=hs_rc,
                is_child_room=True,
                active_frontier_rc=((50, 18),),
            )

        pruned = ledger.prune_corner_work_items(2, _ev, now=2.0)
        self.assertEqual(len(pruned), 1)
        self.assertEqual(pruned[0][1], "corner_dead_end_pruned")
        snap = {w["id"]: w for w in ledger.snapshot()}
        self.assertEqual(snap[pruned[0][0]]["state"], WORK_RESOLVED)
        other = [w for wid, w in snap.items() if wid != pruned[0][0]][0]
        self.assertEqual(other["state"], WORK_UNRESOLVED)

    def test_corner_viewpoint_pushed_inward_toward_semantic_hotspot_and_nudges_yaw(self):
        from global_frontier_candidate_work_items import GlobalFrontierCandidateWorkItemMixin
        from global_frontier_planning_routes import GlobalFrontierPlanningRouteMixin
        from global_frontier_work_items import PlaceWorkItemLedger

        class Host(GlobalFrontierCandidateWorkItemMixin, GlobalFrontierPlanningRouteMixin):
            def __init__(self):
                self.place_work_items = PlaceWorkItemLedger(0.8, 0.8)
                self.wi_open_space_relocation_enabled = True
                self.wi_min_wall_clearance_m = 0.75
                self.wi_corner_radius_m = 1.35
                self.frontier_observation_depth = 1.2
                self.active_reassociation_radius = 1.0
                self.semantic_hotspots = SimpleNamespace(
                    _clusters_by_place={2: [{"id": 1, "x": 3.2, "y": 3.2, "weight": 4.0}]}
                )

            def cell_xy(self, message, row, col):
                res = float(message.info.resolution)
                return (
                    float(message.info.origin.position.x) + (float(col) + 0.5) * res,
                    float(message.info.origin.position.y) + (float(row) + 0.5) * res,
                )

            def candidate_costmap_distance(self, validation, x, y):
                del validation, x, y
                return 1.0

            def frontier_information(self, unknown, row, col):
                del unknown, row, col
                return 10.0

        host = Host()
        # Corner walls at r=0 and c=0 (x=0, y=0). Anchor at (1.0, 1.0), normal=(-0.7, -0.7)
        # Normal ladder viewpoint at (1.0+0.85, 1.0+0.85)=(1.85, 1.85) has clearance 1.85?
        # Place walls at r=6 (y=0.6) and c=6 (x=0.6), anchor at (1.0, 1.5), normal=(-1, 0)
        # Normal viewpoint at (2.2, 1.5) -> pushed away from corner / toward hotspot at (3.2, 3.2)
        host.place_work_items._new_item(
            2, frozenset([(15, 10)]), 0.0, anchor_xy=(1.0, 1.5), normal_xy=(-1.0, 0.0),
        )
        free = np.ones((50, 50), dtype=bool)
        occ = np.zeros((50, 50), dtype=bool)
        occ[6, 6:45] = True
        occ[6:45, 6] = True
        free[occ] = False
        steps = np.ones((50, 50), dtype=np.float32) * 5.0
        steps[occ] = -1.0
        msg = SimpleNamespace(
            header=SimpleNamespace(frame_id="map"),
            info=SimpleNamespace(resolution=0.1, origin=SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0))),
        )
        req = FrontierSelectionRequest(
            message=msg, steps=steps, unknown=~free, occupied=occ, now=1.0,
            excluded=None, validation=object(), robot_map=(2.5, 2.5),
            heading_reference=0.0, max_heading_delta=None, route_seed=(25, 25),
            semantic_hint=None, semantic_pursuit=False, preferred_steps=steps,
            preferred_mask=steps >= 0, selection_tier="strict_clearance",
            route_anchor_xy=(2.5, 2.5), score_path_from_steps=False,
            components=SimpleNamespace(epoch=1), allowed_region_tiers=None,
            allow_portal_transitions=False, known_free=free,
        )
        cands = host.pending_local_work_item_candidates(req, SimpleNamespace(source_place_id=2), None, None)
        self.assertEqual(len(cands), 1)
        cand = cands[0][2]
        # Viewpoint should be pushed into open space (higher y/x toward hotspot, not near wall r=6)
        self.assertGreater(cand.y, 1.5)
        self.assertIsNotNone(cand.work_item_normal_xy)


if __name__ == "__main__":
    unittest.main()
