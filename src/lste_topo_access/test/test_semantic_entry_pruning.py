#!/usr/bin/env python3
"""Semantic Portal entry owns exactly one active source-side obligation."""

from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from global_frontier_work_items import (  # noqa: E402
    ATTEMPT_SUSPENDED,
    WORK_RESOLVED,
    WORK_UNRESOLVED,
    PlaceWorkItemLedger,
)


class SemanticEntryPruningTest(unittest.TestCase):
    def setUp(self):
        self.ledger = PlaceWorkItemLedger(0.5, 0.5)
        self.frontier = self.ledger.dispatch(1, (1.0, 1.0), 0.0)
        self.entry_top = self.ledger.ensure_portal_entry(
            1, 1, (2.0, 2.0), 1, 0.9, 0.0,
        )
        self.entry_low = self.ledger.ensure_portal_entry(
            2, 1, (3.0, 3.0), 2, 0.8, 0.0,
        )

    def test_prune_resolves_frontier_but_keeps_portal_entries(self):
        pruned = self.ledger.prune_frontier_observations(1, 1.0)
        self.assertEqual(pruned, [self.frontier])
        self.assertEqual(self.ledger._items[self.frontier]["state"], WORK_RESOLVED)
        self.assertTrue(self.ledger._items[self.frontier]["dismissed"])
        self.assertEqual(
            self.ledger._items[self.entry_top]["state"], WORK_UNRESOLVED,
        )
        self.assertEqual(
            self.ledger._items[self.entry_low]["state"], WORK_UNRESOLVED,
        )

    def test_only_top_portal_entry_remains_active(self):
        deferred = self.ledger.defer_portal_entries(1, 1, 1.0)
        self.assertEqual(deferred, [self.entry_low])
        self.assertEqual(
            self.ledger._items[self.entry_top]["state"], WORK_UNRESOLVED,
        )
        self.assertEqual(
            self.ledger._items[self.entry_low]["state"], WORK_RESOLVED,
        )
        self.assertEqual(
            self.ledger._items[self.entry_low]["resolution"],
            "deferred_lower_semantic_priority",
        )

    def test_prune_suspends_a_live_attempt(self):
        item = self.ledger._items[self.frontier]
        item["active_attempt_id"] = 1
        item["attempts"] = [{
            "id": 1, "state": "active", "map_epoch": 1,
            "map_goal": [1.0, 1.0], "viewpoint_xy": [1.0, 1.0],
            "route_kind": "frontier_endpoint", "reason": "route_dispatched",
        }]
        self.ledger.prune_frontier_observations(1, 2.0)
        self.assertEqual(item["state"], WORK_RESOLVED)
        self.assertEqual(item["attempts"][0]["state"], ATTEMPT_SUSPENDED)
        self.assertIsNone(item["active_attempt_id"])


if __name__ == "__main__":
    unittest.main()


class ClosePlacePreservesSemanticEntryTest(unittest.TestCase):
    def setUp(self):
        self.ledger = PlaceWorkItemLedger(0.5, 0.5)
        self.frontier = self.ledger.dispatch(1, (1.0, 1.0), 0.0)
        self.entry = self.ledger.ensure_portal_entry(
            1, 1, (8.05, -0.05), 1, 0.95, 0.0,
        )

    def test_close_place_resolves_frontier_but_keeps_portal_entry(self):
        closed = self.ledger.close_place(1, 1.0)
        self.assertEqual(closed, [self.frontier])
        self.assertEqual(self.ledger._items[self.frontier]["state"], WORK_RESOLVED)
        self.assertEqual(self.ledger._items[self.entry]["state"], WORK_UNRESOLVED)
        self.assertIn(self.entry, self.ledger.unresolved_ids(1))

    def test_scoped_close_keeps_portal_entry(self):
        self.ledger.close_scoped_place(1, 2, None, 1.0)
        self.assertEqual(self.ledger._items[self.entry]["state"], WORK_UNRESOLVED)
        self.assertEqual(self.ledger._items[self.entry]["place_id"], 1)

    def test_resolve_portal_entry_closes_it_after_crossing(self):
        self.ledger.close_place(1, 1.0)
        self.ledger.resolve_portal_entry(1, 2.0)
        self.assertEqual(self.ledger._items[self.entry]["state"], WORK_RESOLVED)
        self.assertNotIn(self.entry, self.ledger.unresolved_ids(1))


class EndpointCoverageDoesNotCloseEntryTest(unittest.TestCase):
    def test_endpoint_coverage_keeps_portal_entry_unresolved(self):
        ledger = PlaceWorkItemLedger(0.5, 0.5)
        entry = ledger.ensure_portal_entry(2, 1, (8.05, -0.05), 1, 0.97, 0.0)
        resolved = ledger.resolve(
            entry, 1.0, "endpoint_coverage_recorded",
        )
        self.assertIsNone(resolved)
        self.assertEqual(ledger._items[entry]["state"], WORK_UNRESOLVED)
        ledger.resolve_portal_entry(2, 2.0)
        self.assertEqual(ledger._items[entry]["state"], WORK_RESOLVED)


class ResolvePortalEntryFinishesAttemptTest(unittest.TestCase):
    def test_place_commit_resolution_finishes_the_active_attempt(self):
        ledger = PlaceWorkItemLedger(0.5, 0.5)
        entry = ledger.ensure_portal_entry(
            2, 1, (8.05, -0.05), 1, 0.97, 0.0,
        )
        ledger.dispatch_existing(entry, 0.5, viewpoint_xy=(8.05, -0.05))
        self.assertIsNotNone(ledger.active_attempt_id(entry))

        ledger.resolve_portal_entry(
            2, 1.0, reason="portal_destination_place_committed",
        )

        item = ledger._items[entry]
        self.assertEqual(item["state"], WORK_RESOLVED)
        self.assertIsNone(ledger.active_attempt_id(entry))
        self.assertEqual(
            item["last_reason"], "portal_destination_place_committed",
        )


class NegativePortalPreservesLocalWorkTest(unittest.TestCase):
    def test_negative_portal_defers_to_local_work_in_graph_route_planner(self):
        from global_frontier_graph_route_planner import (
            ACTION_CROSS_PORTAL,
            ACTION_OBSERVE_LOCAL_WORK,
            GraphRoutePlanner,
        )

        planner = GraphRoutePlanner()
        places = [{"id": 5, "state": "open", "endpoint_observations": 1}, {"id": 6, "state": "open"}]
        portals = [{
            "id": 10,
            "source_place_id": 5,
            "destination_place_id": None,
            "state": "certified",
            "commit_state": "observed",
            "semantic_score": -0.16,
            "map_gate": [26.4, 21.1],
            "map_destination": [28.4, 21.5],
        }]
        local_wi = {
            "id": 38, "place_id": 5, "kind": "frontier_observation",
            "state": "unresolved", "x": 23.5, "y": 24.2,
        }
        neg_entry = {
            "id": 99, "place_id": 5, "kind": "portal_entry",
            "portal_id": 10, "state": "unresolved",
            "priority": 1, "semantic_score": -0.16, "x": 26.4, "y": 21.1,
        }
        # While local WIs exist, negative-semantic portal_entry does not preempt
        plan1 = planner.plan(
            5, places=places, portals=portals, work_items=[local_wi, neg_entry],
            visible_portal_ids=[10],
            branch_first=True,
        )
        self.assertEqual(plan1.action, ACTION_OBSERVE_LOCAL_WORK)
        self.assertEqual(plan1.obligation_id, 38)

        # Once local WIs are drained, negative-semantic portal_entry is crossed
        plan2 = planner.plan(
            5, places=places, portals=portals, work_items=[neg_entry],
            visible_portal_ids=[10],
            branch_first=True,
        )
        self.assertEqual(plan2.action, ACTION_CROSS_PORTAL)
        self.assertEqual(plan2.first_portal_id, 10)

    def test_positive_portal_still_preempts_local_work(self):
        from global_frontier_graph_route_planner import (
            ACTION_CROSS_PORTAL,
            GraphRoutePlanner,
        )

        planner = GraphRoutePlanner()
        places = [{"id": 5, "state": "open", "endpoint_observations": 1}, {"id": 6, "state": "open"}]
        portals = [{
            "id": 10,
            "source_place_id": 5,
            "destination_place_id": None,
            "state": "certified",
            "commit_state": "observed",
            "semantic_score": 0.85,
            "map_gate": [26.4, 21.1],
            "map_destination": [28.4, 21.5],
        }]
        local_wi = {
            "id": 38, "place_id": 5, "kind": "frontier_observation",
            "state": "unresolved", "x": 23.5, "y": 24.2,
        }
        pos_entry = {
            "id": 99, "place_id": 5, "kind": "portal_entry",
            "portal_id": 10, "state": "unresolved",
            "priority": 1, "semantic_score": 0.85, "x": 26.4, "y": 21.1,
        }
        plan = planner.plan(
            5, places=places, portals=portals, work_items=[local_wi, pos_entry],
            visible_portal_ids=[10],
            branch_first=True,
        )
        self.assertEqual(plan.action, ACTION_CROSS_PORTAL)
        self.assertEqual(plan.first_portal_id, 10)

    def test_finalize_completed_junction_preserves_local_wis_for_negative_portal(self):
        from types import SimpleNamespace
        from global_frontier_portal_authentication import (
            GlobalFrontierPortalAuthenticationMixin,
        )

        class DummyAuthHost(GlobalFrontierPortalAuthenticationMixin):
            def __init__(self, ledger):
                self.place_work_items = ledger
                self.published = []
                self.pose_odom = None
                self.gp_observation_tree = None

            def publish_status(self, event, **kwargs):
                self.published.append((event, kwargs))

            def register_portal_hypothesis(self, **_kwargs):
                return {"id": 10, "source_place_id": 5, "physical_gate": [26.4, 21.1],
                        "map_gate": [26.4, 21.1], "physical_destination": [28.4, 21.5],
                        "map_destination": [28.4, 21.5], "crossing_count": 0}

        ledger = PlaceWorkItemLedger(0.5, 0.5)
        local_wi = ledger.dispatch(5, (23.5, 24.2), 0.0)
        host = DummyAuthHost(ledger)

        # Simulate the pruning guard directly via _finalize_completed_junction preconditions:
        # Check negative portal preserves local_wi, positive portal prunes it.
        class _FakeTask:
            node_id = 5
            def all_finished(self):
                return True
            branches = {13: SimpleNamespace(
                branch_id=13, state="completed", rejected=False,
                rejection_reason=None, gate_xy=(26.4, 21.1),
                destination_xy=(28.4, 21.5), source_xy=(24.8, 20.3),
                gate_geometry=(1.7, [(26.4, 20.3), (26.4, 21.9)]),
                chosen_turn_side="right",
            )}

        class _FakeTree:
            branches = {13: {"branch_id": 13, "canonical_portal_id": 10, "destination_xy": (28.4, 21.5), "gate_xy": (26.4, 21.1)}}
            nodes = {5: {"place_id": 5, "physical_xy": (24.8, 20.3)}}
            def evaluate_junction_rooms(self, _nid):
                return None

        class _FakeObsTree:
            junctions = {5: {"rooms": {13: {
                "branch_id": 13, "priority": 1, "semantic_score": -0.16,
                "labels": ["fire hydrant"], "valid": True, "invalidated": False, "state": "completed",
            }}}}
            def finish_junction(self, _nid):
                return [self.junctions[5]["rooms"][13]]
            def snapshot(self):
                return {}

        host.gp_exploration_tree = _FakeTree()
        host.gp_observation_tree = _FakeObsTree()
        host.place_navigation_constraints = None
        host.region_memory = None
        portal_rec = {
            "id": 10, "source_place_id": 5, "destination_place_id": None,
            "physical_gate": [26.4, 21.1], "map_gate": [26.4, 21.1],
            "physical_destination": [28.4, 21.5], "map_destination": [28.4, 21.5],
            "crossing_count": 0, "state": "certified", "state": "certified",
            "commit_state": "observed",
        }
        host.portal_hypothesis_ledger = SimpleNamespace(
            records=lambda: [portal_rec], get=lambda pid: portal_rec if pid == 10 else None,
        )
        host.transform_xy = lambda _a, _b, x, y: (x, y)
        host._finalize_completed_junction(_FakeTask(), now=10.0)

        self.assertEqual(ledger._items[local_wi]["state"], WORK_UNRESOLVED)
        self.assertTrue(any(ev == "portal_source_work_items_preserved" for ev, _ in host.published))
