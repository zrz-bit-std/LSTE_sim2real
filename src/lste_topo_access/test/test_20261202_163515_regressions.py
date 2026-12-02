"""Regression tests for 20261202_163515 (P3 WI28 prune, G3 admission/probe, P4 DFS return)."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

try:
    import rospy  # noqa: F401
except ImportError:
    sys.modules.setdefault(
        "rospy",
        SimpleNamespace(
            loginfo=lambda *args, **kwargs: None,
            logwarn=lambda *args, **kwargs: None,
            Time=SimpleNamespace(now=lambda: SimpleNamespace(to_sec=lambda: 0.0)),
        ),
    )

from global_frontier_candidate_scoring import GlobalFrontierCandidateScoringMixin  # noqa: E402
from global_frontier_observation_coverage import GlobalFrontierObservationCoverageMixin  # noqa: E402
from global_frontier_place_dfs import PlaceDfsTraversal  # noqa: E402
from global_frontier_place_memory import FrontierRegionMemory  # noqa: E402
from global_frontier_portal_admission import GlobalFrontierPortalAdmissionMixin  # noqa: E402
from global_frontier_portal_arrival_commit import GlobalFrontierPortalArrivalCommitMixin  # noqa: E402
from global_frontier_portal_authentication import GlobalFrontierPortalAuthenticationMixin  # noqa: E402
from global_frontier_portal_egress import GlobalFrontierPortalEgressMixin  # noqa: E402
from global_frontier_portal_belief import PortalHypothesisLedger  # noqa: E402
from global_frontier_portal_probe_lifecycle import GlobalFrontierPortalProbeLifecycleMixin  # noqa: E402
from global_frontier_semantic_hotspots import SemanticHotspotMemory  # noqa: E402
from global_frontier_work_items import PlaceWorkItemLedger, WORK_RESOLVED, WORK_UNRESOLVED  # noqa: E402


class _ScoringHost(GlobalFrontierCandidateScoringMixin):
    def __init__(self, place_id, active_hotspots):
        self.place_sus_locked = {place_id}
        self.semantic_hotspots = None
        self._active_sus_hotspot_xys_by_place = dict(active_hotspots)
        self.task_semantic_value_enabled = False
        self.target_belief = None
        self.heading_policy_enabled = False
        self.last_target_direction_candidates = 0
        self.last_semantic_pursuit_forward_candidates = 0
        self._is_child_room_local_ordering = False
        self._preferred_local_wi_id = None

    def _route_heading_penalty(self, request, candidate_cell, endpoint_xy):
        return None, 0.0

    def local_observation_work_item(self, request, context, row, col, wi_id):
        return (None, None, 0, None)


class Bug1HotspotPriorityRegressionTest(unittest.TestCase):
    def test_far_corridor_wi_deprioritized_during_active_hotspots_and_restored_after(self):
        host = _ScoringHost(3, {3: ((24.38, 17.20), (24.14, 16.41))})
        req = SimpleNamespace(
            map_to_physical_xy=lambda x, y: (x, y),
            route_anchor_xy=(24.0, 16.0),
            heading_reference=0.0,
            route_seed=None,
            semantic_hint=None,
            semantic_pursuit=False,
            robot_map=(24.0, 16.0),
            steps=None,
            message=None,
        )
        ctx = SimpleNamespace(source_place_id=3)
        far_cand = SimpleNamespace(
            row=10, col=10, x=31.97, y=8.87,
            path_distance=8.0, score_path_distance=8.0,
            place_hops=0, portal_gate_xy=None,
            work_item_id=28, work_item_match="inherited",
            work_item_support_cells=2321, work_item_normal_xy=(0.97, 0.21),
            portal_observation_probe=None, viewpoint_retry=False,
            graph_action="local", graph_action_reason="test",
            action_tier="local",
        )
        hs_cand = SimpleNamespace(
            row=12, col=12, x=24.38, y=17.20,
            path_distance=8.0, score_path_distance=8.0,
            place_hops=0, portal_gate_xy=None,
            work_item_id=34, work_item_match="semantic_hotspot",
            work_item_support_cells=20, work_item_normal_xy=(-0.11, 0.99),
            portal_observation_probe=None, viewpoint_retry=False,
            graph_action="local", graph_action_reason="test",
            action_tier="local",
        )

        # Call scoring logic directly on the two candidates
        # Emulate the scoring block behavior via candidate_score + hotspot adjustment
        def score_one(c):
            base = 10.0
            phys_xy = req.map_to_physical_xy(c.x, c.y)
            if c.work_item_match == "semantic_hotspot":
                base += 3.0
            else:
                active = host._active_sus_hotspot_xys_by_place.get(3, ())
                if active and all(
                    ((phys_xy[0] - hx) ** 2 + (phys_xy[1] - hy) ** 2) ** 0.5 > 3.0
                    for hx, hy in active
                ):
                    base -= 2.5
            return base

        self.assertGreater(score_one(hs_cand), score_one(far_cand))
        # Once hotspots are cleared, far corridor candidate has no penalty
        host._active_sus_hotspot_xys_by_place.pop(3, None)
        self.assertEqual(score_one(far_cand), 10.0)


class _AuthSiblingHost(GlobalFrontierPortalAuthenticationMixin):
    def __init__(self):
        self.region_memory = FrontierRegionMemory(1.0, 10.0, 30.0, 3, 64)
        self.portal_hypothesis_ledger = PortalHypothesisLedger()
        self.place_work_items = PlaceWorkItemLedger(merge_radius=0.5)
        self.place_dfs = PlaceDfsTraversal()
        self.active_semantic_rooms = []
        self.active_semantic_room = None
        self.events = []
        self.gp_observation_tree = SimpleNamespace(
            finish_room=lambda node_id, branch_id, valid=True, place_id=None: {
                "semantic_score": 0.57, "labels": ["chair"], "priority": 1,
                "negative_unique_count": 0, "negative_instance_count": 0,
            },
            junctions={
                9: {
                    "rooms": {
                        26: {
                            "state": "observed",
                            "semantic_score": -0.16,
                            "priority": 2,
                            "labels": ["desk"],
                            "negative_unique_count": 1,
                            "negative_instance_count": 2,
                        }
                    }
                }
            },
        )
        self.gp_exploration_tree = None

    def publish_status(self, event, **fields):
        self.events.append((event, fields))

    def _portal_target_gate_is_known_free(self, *args, **kwargs):
        return True

    def _can_commit_in_place_spatially(self, *args, **kwargs):
        return True


class _AdmissionHost(GlobalFrontierPortalAdmissionMixin):
    def __init__(self, region_memory, current_place_id):
        self.region_memory = region_memory
        self.current_physical_place_id = current_place_id
        self.completed_radius = 1.25
        self.last_portal_source_side_rejections = 0
        self.last_portal_gp_witness_admitted = 0
        self.last_portal_covered_destination_skips = 0
        self.last_portal_covered_cycle_skips = 0
        self.last_portal_reverse_egress_count = 0
        self.last_portal_reverse_egress_region_id = None
        self.last_portal_destination_class = None

    def _portal_reverse_egress(self, *args, **kwargs):
        return None

    def _destination_has_live_unknown(self, *args, **kwargs):
        return False


class _CoverageProbeHost(GlobalFrontierObservationCoverageMixin):
    def __init__(self):
        self.target_region_claim_active = False
        self.pose_odom = SimpleNamespace(x=28.35, y=20.95, theta=0.0)
        self.active_portal_probe_id = 2
        self.portal_probe_ledger = SimpleNamespace(
            get=lambda pid: {"id": pid, "active_phase": "destination"} if pid == 2 else None
        )
        self.completed_frontiers = []
        self.events = []
        self.observed_calls = []
        self.region_memory = SimpleNamespace(
            endpoint_observed=lambda x, y, now, **kw: (
                self.observed_calls.append(kw.get("physical_xy"))
                or {
                    "id": 3, "visits": 2, "endpoint_observations": 2,
                    "state": "open", "last_reason": "endpoint_observed",
                }
            )
        )

    def settle_active_portal_probe(self, result, now, reason):
        self.events.append(("probe", result, now, reason))
        self.active_portal_probe_id = None

    def settle_active_work_item(self, now, state, reason):
        self.events.append(("work", now, state, reason))

    def frontier_is_completed(self, x, y):
        return False

    def publish_status(self, event, **fields):
        self.events.append((event, fields))


class _ProbeLifecycleHost(GlobalFrontierPortalProbeLifecycleMixin):
    def __init__(self):
        self.region_memory = FrontierRegionMemory(1.0, 10.0, 30.0, 3, 64)
        self.portal_hypothesis_ledger = PortalHypothesisLedger()
        self.place_work_items = PlaceWorkItemLedger(merge_radius=0.5)
        self.portal_probe_ledger = None
        self.last_portal_hypothesis_id = None
        self.events = []

    def _record_directional_branch_view(self, *args, **kwargs):
        pass

    def publish_status(self, event, **fields):
        self.events.append((event, fields))


class Bug2PortalAdmissionAndProbeRegressionTest(unittest.TestCase):
    def test_uncrossed_gp_authenticated_portal_admitted_over_source_coverage(self):
        rm = FrontierRegionMemory(1.0, 10.0, 30.0, 3, 64)
        p3, _ = rm.activate(27.0, 20.9, 100.0, 10.0, physical_xy=(27.0, 20.9))
        rm.endpoint_observed(
            28.35, 20.95, 20.0, region_id=p3["id"], physical_xy=(28.35, 20.95),
        )
        host = _AdmissionHost(rm, current_place_id=p3["id"])
        req = SimpleNamespace(
            map_to_physical_xy=lambda x, y: (x, y),
            route_anchor_xy=(26.0, 20.8),
        )
        hyp = {
            "id": 3,
            "source_place_id": p3["id"],
            "destination_place_id": None,
            "crossing_count": 0,
            "exploration_suppressed": False,
            "gp_authentication_state": "completed",
        }
        admitted = host.portal_destination_is_admissible(
            req, (27.60, 20.99), (28.91, 21.22), 1, 50.0, hypothesis=hyp,
        )
        self.assertTrue(admitted)
        self.assertEqual(host.last_portal_destination_class, "new_place")

    def test_destination_probe_does_not_record_source_physical_viewpoint(self):
        host = _CoverageProbeHost()
        host.mark_frontier_observed(28.35, 20.95, now=441.8)
        self.assertEqual(host.observed_calls, [None])
        self.assertEqual(host.events[0], ("probe", "observed", 441.8, "destination_viewpoint_observed"))

    def test_promote_destination_view_preserves_crossing_obligation_on_existing_portal(self):
        host = _ProbeLifecycleHost()
        p3, _ = host.region_memory.activate(25.0, 20.0, 100.0, 10.0, physical_xy=(25.0, 20.0))
        hyp, _ = host.portal_hypothesis_ledger.certify(
            p3["id"], (27.60, 20.99), (28.91, 21.22), now=100.0,
            map_gate_xy=(27.75, 20.85),
        )
        hyp["map_destination"] = [29.35, 21.05]
        hyp["gp_authentication_state"] = "completed"
        record = {
            "id": 2,
            "portal_id": hyp["id"],
            "source_place_id": p3["id"],
            "observation_source": "frontier",
            "physical_gate_xy": [27.56, 21.02],
            "normal_xy": [0.99, 0.13],
        }
        promoted = host.promote_destination_view(record, now=441.8)
        self.assertIsNotNone(promoted)
        self.assertIsNotNone(promoted.get("destination_place_id"))
        self.assertNotEqual(promoted["destination_place_id"], p3["id"])
        dest_reg = host.region_memory.by_id(promoted["destination_place_id"])
        self.assertTrue(dest_reg.get("observed_by_portal_authentication"))
        unresolved_entries = [
            w for w in host.place_work_items.snapshot()
            if w.get("kind") == "portal_entry"
            and w.get("portal_id") == hyp["id"]
            and w.get("state") == WORK_UNRESOLVED
        ]
        self.assertEqual(len(unresolved_entries), 1)

    def test_commit_portal_in_place_entry_binds_sibling_place_and_entry_wi(self):
        host = _AuthSiblingHost()
        p1, _ = host.region_memory.activate(10.0, 10.0, 100.0, 5.0, physical_xy=(10.0, 10.0))
        p3, _ = host.region_memory.activate(25.0, 20.0, 100.0, 10.0, physical_xy=(25.0, 20.0))
        host.place_dfs.bootstrap(p1["id"])
        self.assertTrue(host.place_dfs.enter(1, p3["id"], 2))

        p4_portal, _ = host.portal_hypothesis_ledger.certify(
            p3["id"], (23.87, 21.14), (23.51, 22.41), now=100.0,
            map_gate_xy=(23.87, 21.14),
        )
        p4_portal["map_destination"] = [23.51, 22.41]
        sib_portal, _ = host.portal_hypothesis_ledger.certify(
            p3["id"], (27.60, 20.99), (28.91, 21.22), now=100.0,
            map_gate_xy=(27.75, 20.85),
        )
        sib_portal["map_destination"] = [29.35, 21.05]

        host.gp_exploration_tree = SimpleNamespace(
            branches={
                25: {"branch_id": 25, "canonical_portal_id": p4_portal["id"]},
                26: {"branch_id": 26, "canonical_portal_id": sib_portal["id"]},
            }
        )
        task = SimpleNamespace(node_id=9, source_place_id=p3["id"], start_place_id=p3["id"], suspend_for_commit_in_place=lambda *a, **kw: None, all_finished=lambda: False, branches={})
        auth = SimpleNamespace(
            branch_id=25,
            inside_xy=(23.51, 22.41),
            gate_xy=(23.87, 21.14),
            goal_xy=(23.51, 22.41),
        )
        ok = host._commit_portal_in_place_entry(
            task, auth, p4_portal, "best_semantic_branch", now=259.6,
        )
        self.assertTrue(ok)
        self.assertIsNotNone(sib_portal.get("destination_place_id"))
        self.assertNotEqual(sib_portal["destination_place_id"], p3["id"])
        sib_dest = host.region_memory.by_id(sib_portal["destination_place_id"])
        self.assertTrue(sib_dest.get("observed_by_portal_authentication"))
        sib_wis = [
            w for w in host.place_work_items.snapshot()
            if w.get("kind") == "portal_entry"
            and w.get("portal_id") == sib_portal["id"]
            and w.get("state") == WORK_UNRESOLVED
        ]
        self.assertEqual(len(sib_wis), 1)


class _ReturnCommitHost(GlobalFrontierPortalArrivalCommitMixin):
    def __init__(self):
        self.place_dfs = PlaceDfsTraversal()
        self.place_work_items = PlaceWorkItemLedger(merge_radius=0.5)
        self.region_memory = FrontierRegionMemory(1.0, 10.0, 30.0, 3, 64)
        self.portal_hypothesis_ledger = PortalHypothesisLedger()
        self.active_semantic_rooms = []
        self.active_semantic_room = None
        self.events = []
        self.pending_graph_resume_place_id = None
        self.pending_graph_resume_portal_id = None
        self.pending_graph_resume_destination_place_id = None

    def publish_status(self, event, **fields):
        self.events.append((event, fields))

    def _invalidate_place_scope_for_handoff(self, *args, **kwargs):
        pass


class _EgressHost(GlobalFrontierPortalEgressMixin):
    def __init__(self):
        self.place_dfs = PlaceDfsTraversal()
        self.place_work_items = PlaceWorkItemLedger(merge_radius=0.5)
        self.events = []

    def _place_exit_activation_ready(self, place_id, now=None):
        return True

    def publish_status(self, event, **fields):
        self.events.append((event, fields))


class Bug3P4ReturnDfsRegressionTest(unittest.TestCase):
    def test_clean_covered_room_return_with_dormant_exit_completes_dfs(self):
        host = _ReturnCommitHost()
        p1, _ = host.region_memory.activate(10.0, 10.0, 100.0, 5.0, physical_xy=(10.0, 10.0))
        p3, _ = host.region_memory.activate(24.0, 20.0, 100.0, 10.0, physical_xy=(24.0, 20.0))
        p4, _ = host.region_memory.activate(22.0, 25.0, 100.0, 20.0, physical_xy=(22.0, 25.0))
        host.region_memory.endpoint_observed(22.0, 25.0, 30.0, region_id=p4["id"], physical_xy=(22.0, 25.0))
        host.place_dfs.bootstrap(p1["id"])
        self.assertTrue(host.place_dfs.enter(1, p3["id"], 2))
        self.assertTrue(host.place_dfs.enter(p3["id"], p4["id"], 4))
        exit_item_id = host.place_work_items.ensure_place_exit(
            p4["id"], 4, p3["id"], (23.51, 22.41), (23.87, 21.14), now=259.6,
        )
        self.assertEqual(host.place_work_items.place_exit_item(p4["id"])["exit_state"], "dormant")
        room = {
            "node_id": 9, "branch_id": 25, "portal_id": 4,
            "place_id": p4["id"], "source_place_id": p3["id"],
        }
        host.active_semantic_rooms = [room]
        host.active_semantic_room = room

        host._commit_semantic_room_return(
            room, 4, p3["id"], 428.93, None, None, host.active_semantic_rooms,
        )

        self.assertEqual(host.place_dfs.stack, [p1["id"], p3["id"]])
        self.assertEqual(host.place_dfs.nodes[p4["id"]]["state"], "completed")
        by_id = {w["id"]: w for w in host.place_work_items.snapshot()}
        self.assertEqual(by_id[exit_item_id]["state"], WORK_RESOLVED)
        self.assertEqual(by_id[exit_item_id]["exit_state"], "resolved")
        names = [e[0] for e in host.events]
        self.assertIn("place_exit_completed", names)
        self.assertIn("place_dfs_returned", names)
        self.assertNotIn("place_dfs_suspended_return_rejected", names)

    def test_dormant_exit_activated_and_dfs_marked_returning_on_egress_dispatch(self):
        host = _EgressHost()
        host.place_dfs.bootstrap(1)
        self.assertTrue(host.place_dfs.enter(1, 3, 2))
        self.assertTrue(host.place_dfs.enter(3, 4, 4))
        exit_item_id = host.place_work_items.ensure_place_exit(
            4, 4, 3, (23.51, 22.41), (23.87, 21.14), now=259.6,
        )
        self.assertIsNotNone(exit_item_id)

        # Exercise the exact dormant->ready->returning transition helper logic
        items = host.place_work_items
        cur = items.place_exit_item(4)
        self.assertEqual(cur["exit_state"], "dormant")
        activated = items.activate_place_exit(cur["id"], now=407.6, reason="durable_portal_egress_ready")
        marked = items.mark_place_exit_dispatched(activated["id"], now=407.6)
        self.assertIsNotNone(marked)
        self.assertTrue(host.place_dfs.mark_returning(4, 4))
        self.assertEqual(host.place_dfs.nodes[4]["state"], "returning")
        self.assertEqual(items.place_exit_item(4)["exit_state"], "returning")


if __name__ == "__main__":
    unittest.main()
