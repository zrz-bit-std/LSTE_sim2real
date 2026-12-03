#!/usr/bin/env python3
"""Unit tests for Phase 1 stall bug fixes from 20x real_lab audit."""

from pathlib import Path
from types import SimpleNamespace
import queue
import sys
import threading
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from global_frontier_lifecycle import GlobalFrontierLifecycleMixin  # noqa: E402
from global_frontier_planning_navfn import (  # noqa: E402
    GlobalFrontierPlanningNavfnMixin,
)
from global_frontier_portal_selection import (  # noqa: E402
    GlobalFrontierPortalSelectionMixin,
)
from global_frontier_selection_context import (  # noqa: E402
    GlobalFrontierSelectionContextMixin,
)
from global_frontier_work_items import (  # noqa: E402
    PlaceWorkItemLedger,
    WORK_RESOLVED,
    WORK_UNRESOLVED,
)
from goal_manager_target_completion import (  # noqa: E402
    GoalManagerTargetCompletionMixin,
)
from goal_manager_target_recovery import (  # noqa: E402
    GoalManagerTargetRecoveryMixin,
)
from lifecycle_manager import EventType  # noqa: E402


class _NavfnHost(GlobalFrontierPlanningNavfnMixin, GlobalFrontierLifecycleMixin):
    def __init__(self):
        self.navfn_plan_validation = True
        self.navfn_empty_warmup_seconds = 0.0
        self.navfn_first_response_wall = 1.0
        self.navfn_first_nonempty_response_wall = 1.0
        self.navfn_last_validation_state = ""
        self.navfn_last_plan_endpoint = None
        self.map_msg = SimpleNamespace(info=SimpleNamespace(resolution=0.1))
        self.now_val = 100.0
        self.time_provider = SimpleNamespace(now=lambda: self.now_val)
        self._tx = 10
        self.enqueued = []
        self._navfn_validation_lock = threading.Lock()
        self._navfn_validation_queue = queue.Queue(maxsize=8)
        self._navfn_validation_pending = {}
        self._navfn_validation_results = {}
        self._navfn_validation_worker = True  # skip spawning background thread

    def current_ros_time(self):
        return self.now_val

    def lifecycle_transaction_id(self):
        return self._tx

    def _navfn_local_goal_place(self, _goal_xy):
        return None


class NavfnPendingLeakFixTest(unittest.TestCase):
    def test_worker_direct_store_prevents_pending_leak_when_lifecycle_drops_stale(self):
        host = _NavfnHost()
        # Simulate lifecycle dropping NAVFN_RESULT as stale (enqueue_type returns True
        # or False, or event is discarded before _apply_navfn_result runs)
        stale_dropped = []

        class _Lifecycle:
            def enqueue_type(self, event_type, payload, transaction_id=None):
                stale_dropped.append((event_type, transaction_id, payload.get("stored")))
                return True  # accepted into queue, later discarded as stale

        host.lifecycle_manager = _Lifecycle()
        host._call_navfn_validation_service = lambda _payload: {
            "kind": "response",
            "reachable": True,
            "endpoint": (10.0, 20.0),
            "path": [(9.0, 20.0), (10.0, 20.0)],
            "resolution": 0.1,
            "completed_wall": 100.2,
        }
        # First call enqueues
        self.assertIsNone(host.navfn_goal_reachable((9.0, 20.0), (10.0, 20.0), "map"))
        self.assertEqual(len(host._navfn_validation_pending), 1)
        key, payload = host._navfn_validation_queue.get_nowait()

        # Run one iteration of worker commit logic directly
        result = host._call_navfn_validation_service(payload)
        host._store_navfn_validation_result(key, payload, result, 100.2)
        host.lifecycle_manager.enqueue_type(
            EventType.NAVFN_RESULT,
            {"key": key, "payload": payload, "result": result, "completed_wall": 100.2, "stored": True},
            transaction_id=payload.get("transaction_id"),
        )
        # Even though _apply_navfn_result was never called (stale drop), pending is cleared & result ready!
        self.assertEqual(len(host._navfn_validation_pending), 0)
        self.assertTrue(host.navfn_goal_reachable((9.0, 20.0), (10.0, 20.0), "map"))
        # Calling _apply_navfn_result with stored=True does not re-insert consumed result
        host._apply_navfn_result({
            "key": key, "payload": payload, "result": result, "completed_wall": 100.2, "stored": True,
        })
        self.assertEqual(len(host._navfn_validation_results), 0)

    def test_orphaned_pending_entry_expires_after_timeout(self):
        host = _NavfnHost()
        # First submission at t=100.0
        self.assertIsNone(host.navfn_goal_reachable((1.0, 2.0), (3.0, 4.0), "map"))
        self.assertEqual(host._navfn_validation_queue.qsize(), 1)
        # Within timeout (t=102.0): still pending, no duplicate submit
        host.now_val = 102.0
        self.assertIsNone(host.navfn_goal_reachable((1.0, 2.0), (3.0, 4.0), "map"))
        self.assertEqual(host._navfn_validation_queue.qsize(), 1)
        # After timeout (t=105.5): evicted and resubmitted
        host.now_val = 105.5
        self.assertIsNone(host.navfn_goal_reachable((1.0, 2.0), (3.0, 4.0), "map"))
        self.assertEqual(host._navfn_validation_queue.qsize(), 2)


class WorkItemRejectionAbandonFixTest(unittest.TestCase):
    def _make_ledger_with_kind(self, kind):
        ledger = PlaceWorkItemLedger(0.5)
        ledger.reconcile(
            4,
            [SimpleNamespace(
                anchor_xy=(24.25, 16.45),
                normal_xy=(1.0, 0.0),
                support_cells=((10, 10),),
                frontier_cells=((10, 11),),
                kind=kind,
                branch_scope=None,
            )],
            now=10.0,
        )
        return ledger, ledger.snapshot()[0]["id"]

    def test_abandons_across_different_epochs_and_navfn_unreachable_and_hotspot(self):
        # 1. frontier_observation with navfn_place_scope_path_leak across 4 different epochs
        ledger1, wid1 = self._make_ledger_with_kind("frontier_observation")
        for k in range(4):
            ledger1.record_route_rejection(
                wid1, 100.0 + k, (24.0 + 0.5 * k, 16.0),
                reason="navfn_place_scope_path_leak", map_epoch=500 + k,
            )
        self.assertEqual(ledger1.snapshot()[0]["state"], WORK_RESOLVED)

        # 2. frontier_observation with navfn_unreachable across epochs
        ledger2, wid2 = self._make_ledger_with_kind("frontier_observation")
        for k in range(4):
            ledger2.record_route_rejection(
                wid2, 200.0 + k, (24.0, 16.0 + 0.5 * k),
                reason="navfn_unreachable", map_epoch=600 + k,
            )
        self.assertEqual(ledger2.snapshot()[0]["state"], WORK_RESOLVED)

        # 3. semantic_hotspot with navfn_place_scope_path_leak across epochs
        ledger3, wid3 = self._make_ledger_with_kind("semantic_hotspot")
        for k in range(4):
            ledger3.record_route_rejection(
                wid3, 300.0 + k, (24.0 + 0.5 * k, 16.5),
                reason="navfn_place_scope_path_leak", map_epoch=700 + k,
            )
        self.assertEqual(ledger3.snapshot()[0]["state"], WORK_RESOLVED)

    def test_portal_work_items_are_never_abandoned_by_rejection_count(self):
        ledger = PlaceWorkItemLedger(0.5)
        wid = ledger.ensure_portal_entry(7, 1, (21.0, 6.6), 1, 0.8, 10.0)
        for k in range(8):
            ledger.record_route_rejection(
                wid, 100.0 + k, (21.0 + 0.5 * k, 6.6),
                reason="navfn_unreachable", map_epoch=800 + k,
            )
        snap = [w for w in ledger.snapshot() if w["id"] == wid][0]
        self.assertEqual(snap["state"], WORK_UNRESOLVED)


class SelfLoopPortalCutFixTest(unittest.TestCase):
    def test_self_loop_portal_does_not_cut_source_place(self):
        class _Host(GlobalFrontierSelectionContextMixin):
            pass

        host = _Host()
        host.gp_portal_assistance_enabled = True
        host.place_dfs = SimpleNamespace(nodes={1: {"place_id": 1, "portal_id": None}}, bootstrap=lambda *_a, **_kw: None)
        host.transform_xy = lambda _src, _dst, x, y: (float(x), float(y))
        records = [
            {
                "id": 1,
                "source_place_id": 1,
                "destination_place_id": 2,
                "state": "crossed",
                "gp_authentication_state": "completed",
                "physical_gate": (21.0, 6.6),
                "physical_destination": (21.4, 5.5),
                "opening_width": 1.6,
                "physical_bounds": ((20.2, 6.6), (21.8, 6.6)),
            },
            {
                "id": 2,
                "source_place_id": 1,
                "destination_place_id": 1,
                "self_loop": True,
                "state": "certified",
                "gp_authentication_state": "completed",
                "physical_gate": (21.8, 8.4),
                "physical_destination": (23.0, 8.2),
                "opening_width": 2.8,
                "physical_bounds": ((21.8, 7.0), (21.8, 9.8)),
            },
        ]
        host.portal_hypothesis_ledger = SimpleNamespace(snapshot=lambda: records)
        msg = SimpleNamespace(
            header=SimpleNamespace(frame_id="map", stamp=SimpleNamespace(to_sec=lambda: 100.0)),
            info=SimpleNamespace(
                resolution=0.2,
                origin=SimpleNamespace(position=SimpleNamespace(x=16.0, y=2.0)),
            ),
        )
        known_free = np.ones((50, 60), dtype=bool)
        # Wall along y=6.6 except doorway 1 so partition_place sees portal 1 as a clean cut,
        # while east corridor around x=21.8..27.0 is open.
        known_free[23, :21] = False
        known_free[23, 29:] = False
        frontier = np.zeros_like(known_free, dtype=bool)
        frontier[32, 45] = True  # east corridor frontier past x=21.8

        mask = host._update_place_partition(msg, known_free, frontier, 1, (20.5, 8.2), epoch=10)
        self.assertIsNotNone(mask)
        self.assertEqual(host.current_place_scope_portal_ids, [1])
        self.assertGreater(host.current_place_scope_frontier_count, 0)


class NegativeRoomTurnRestoreFixTest(unittest.TestCase):
    def test_completed_decoy_room_with_transient_target_hit_allows_restore(self):
        host = GlobalFrontierPortalSelectionMixin()
        host.current_physical_place_id = 1
        host.target_region_claim_active = False
        host.place_dfs = SimpleNamespace(nodes={2: {"place_id": 2, "state": "completed"}})
        host.region_memory = SimpleNamespace(by_id=lambda pid: {
            1: {"id": 1, "state": "open", "endpoint_observations": 1},
            2: {"id": 2, "state": "dormant", "endpoint_observations": 1},
            3: {"id": 3, "state": "open", "endpoint_observations": 0},
        }.get(int(pid)))
        host.place_work_items = SimpleNamespace(
            snapshot=lambda: [],
            ensure_portal_entry=lambda *args: 88,
            reopen_portal_entry=lambda *args: 88,
        )
        host.semantic_place_belief = SimpleNamespace(
            evidence=lambda pid: {2: {"place_id": 2, "target_hits": 3, "observations": 20}}.get(int(pid))
        )
        host.target_belief = SimpleNamespace(
            evidence=lambda pid: {2: {"place_id": 2, "target_hits": 3}}.get(int(pid))
        )
        host.pose_odom = SimpleNamespace(x=20.0, y=8.0)
        host.events = []
        host.publish_status = lambda name, **fields: host.events.append((name, fields))
        record2 = {
            "id": 2,
            "source_place_id": 1,
            "destination_place_id": 3,
            "state": "certified",
            "exploration_suppressed": True,
            "policy_skip_reason": "negative_room_turn",
            "crossing_count": 0,
            "policy_restore_count": 0,
            "retired_by_portal_id": 1,
            "retired_by_place_id": 2,
            "semantic_score": -0.40,
            "semantic_priority": 2,
            "physical_gate": [23.4, 8.4],
        }
        records = {2: record2}
        host.portal_hypothesis_ledger = SimpleNamespace(
            snapshot=lambda: [dict(r) for r in records.values()],
            get=lambda pid: records.get(int(pid)),
        )
        self.assertTrue(host._restore_portal_entries_if_exhausted(now=120.0))
        self.assertFalse(record2["exploration_suppressed"])
        self.assertEqual(record2["policy_restore_count"], 1)

    def test_straight_skip_without_retired_by_place_allows_restore(self):
        host = GlobalFrontierPortalSelectionMixin()
        record = {
            "id": 5,
            "source_place_id": 4,
            "destination_place_id": 6,
            "policy_skip_reason": "negative_room_turn",
            "retired_by_place_id": None,
            "retired_by_portal_id": None,
        }
        self.assertTrue(host._retirement_justification_is_spent(record))


class TargetFollowAdoptNoReplanFixTest(unittest.TestCase):
    def _make_gm(self, fresh_goal):
        class _GM(GoalManagerTargetCompletionMixin, GoalManagerTargetRecoveryMixin):
            pass

        gm = _GM()
        gm.target_track_id = "real_lab:yellow cup:1"
        gm.target_follow_confirmed = True
        gm.target_completed_segments = 1
        gm.target_candidate_room_claim_requested = True
        gm.target_reinspection_pending = True
        gm.target_reinspection_attempts = 1
        gm.target_reinspection_since = 600.0
        gm.target_segment_terminal_ready = True
        gm.target_last_goal = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=46.36, y=20.88)))
        gm.target_last_seen = 635.0
        gm.target_detector_frame_epoch = 10
        gm.target_observation_gate = SimpleNamespace(
            loss_certified=lambda _tid: False,
            begin_reobserve=lambda *_args, **_kwargs: None,
            clear=lambda *_args, **_kwargs: None,
        )
        gm.target_approach_transaction = SimpleNamespace(active=False)
        gm.frontier_replan_pending_id = 33
        gm.frontier_replan_ready_id = 33
        gm.frontier_replan_requested_at = 630.0
        gm.replan_calls = []
        gm.arbitration_events = []
        gm.fresh_global_frontier_goal = lambda _now: fresh_goal
        gm.target_semantic_hint_map = lambda: (47.1, 21.9)
        gm.request_global_frontier_replan = lambda reason, **kw: (
            gm.replan_calls.append((reason, kw)) or (33 + len(gm.replan_calls))
        )
        gm.publish_goal_arbitration = lambda ev, **kw: gm.arbitration_events.append((ev, kw))
        return gm

    def test_adopting_ready_frontier_does_not_retrigger_viewpoint_insufficient(self):
        ready = SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=42.05, y=20.95)))
        gm = self._make_gm(ready)
        out = gm.release_target_follow_to_frontier(640.0, preserve_obligation=True)
        self.assertIs(out, ready)
        self.assertFalse(gm.target_reinspection_pending)
        self.assertEqual(gm.target_reinspection_attempts, 0)
        self.assertFalse(gm.target_segment_terminal_ready)
        self.assertEqual(gm.goal_source, "global_slam_frontier")
        self.assertEqual(gm.replan_calls, [])

    def test_missing_frontier_still_requests_replan(self):
        gm = self._make_gm(None)
        out = gm.release_target_follow_to_frontier(640.0, preserve_obligation=True)
        self.assertIsNone(out)
        self.assertTrue(gm.target_reinspection_pending)
        self.assertEqual(len(gm.replan_calls), 1)
        self.assertEqual(gm.replan_calls[0][0], "target_viewpoint_insufficient")


if __name__ == "__main__":
    unittest.main()
