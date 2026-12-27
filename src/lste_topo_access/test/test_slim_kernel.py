#!/usr/bin/env python3
"""Comprehensive offline unit & regression test suite for the cut50try slim kernel."""

import math
import os
import sys
import unittest

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_TOPO_SCRIPTS = os.path.abspath(os.path.join(_TESTS_DIR, "../scripts"))
_CORE_SCRIPTS = os.path.abspath(os.path.join(_TESTS_DIR, "../../lste_core/scripts"))
_REPO_ROOT = os.path.abspath(os.path.join(_TESTS_DIR, "../../.."))
for p in (_TOPO_SCRIPTS, _CORE_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from slim.slim_config import SlimConfig, load_slim_config
from slim.slim_execution import SlimExecutionController
from slim.slim_geometry import (
    MapGrid,
    RayObservation,
    estimate_target_point,
    optical_heading,
    project_pixel_to_world_ray,
    rot_matrix_from_quat,
)
from slim.slim_gp_portals import PolarGaussianProcess, measure_portal_cross_section
from slim.slim_scheduler import ActionCandidate, SlimScheduler
from slim.slim_target_tracker import DetectionItem, TargetTracker
from slim.slim_topo_graph import TaskSemantics, TopoGraph, compute_semantic_score
from lste_slim_safety_mux import MotionIntent, SafetyMuxCore


def _make_corridor_with_side_room() -> MapGrid:
    """Create a 12m x 12m (120x120 @ 0.1m) synthetic map: corridor + doorway into room."""
    arr = np.full((120, 120), -1, dtype=np.int8)
    # Main horizontal corridor: y in [4.5, 7.5], x in [1.0, 10.0]
    arr[45:75, 10:100] = 0
    arr[44, 10:100] = 100
    arr[75, 10:100] = 100
    arr[44:76, 9] = 100
    # Side room to the north: y in [7.6, 11.0], x in [4.0, 7.5], doorway at x in [5.2, 6.2]
    arr[75, 52:62] = 0
    arr[76:105, 42:75] = 0
    arr[105, 42:76] = 100
    arr[75:106, 41] = 100
    arr[75:106, 75] = 100
    # Leave an unknown patch at east end of corridor and deep in north room.
    arr[46:74, 96:100] = -1
    arr[98:105, 43:74] = -1
    return MapGrid(arr, resolution=0.1, origin_x=0.0, origin_y=0.0, epoch=1)


class TestSlimConfig(unittest.TestCase):
    def test_load_48_params(self):
        yaml_path = os.path.join(_REPO_ROOT, "scripts/config/slim_defaults.yaml")
        cfg = load_slim_config(yaml_path)
        self.assertEqual(SlimConfig.field_count(), 48)
        self.assertAlmostEqual(cfg.robot_radius, 0.25)
        self.assertEqual(cfg.gp_angle_bins, 120)


class TestSlimGeometryAndParallax(unittest.TestCase):
    def test_pure_rotation_rejected(self):
        # Rays from virtually identical origins must NOT produce fake depth.
        rays = [
            RayObservation((1.00, 1.00), (1.0, 0.0)),
            RayObservation((1.01, 1.00), (math.cos(0.2), math.sin(0.2))),
        ]
        self.assertIsNone(estimate_target_point(rays, min_baseline_m=0.20))

    def test_along_route_parallax_triangulates_accurately(self):
        target = (4.0, 2.5)
        rays = []
        for ox, oy in ((1.0, 1.0), (1.4, 1.0), (1.8, 1.0)):
            dx, dy = target[0] - ox, target[1] - oy
            n = math.hypot(dx, dy)
            rays.append(RayObservation((ox, oy), (dx / n, dy / n)))
        est = estimate_target_point(rays, min_baseline_m=0.20, max_rms_m=0.15)
        self.assertIsNotNone(est)
        self.assertLess(math.hypot(est.point_xy[0] - target[0], est.point_xy[1] - target[1]), 0.02)
        self.assertGreaterEqual(est.baseline_m, 0.79)

    def test_optical_bearing_uses_view_axis(self):
        # base_footprint <- kinect_rgb_optical_frame, and the same mount after a turn.
        q = (-0.49999984, 0.49960184, -0.49999984, 0.50039816)
        self.assertAlmostEqual(optical_heading(*q), 0.00079633, places=5)
        self.assertAlmostEqual(optical_heading(0., 2 ** -0.5, 0., 2 ** -0.5), 0.)
        self.assertAlmostEqual(optical_heading(-2 ** -0.5, 0., 0., 2 ** -0.5), math.pi / 2)
        self.assertIsNone(optical_heading(0., 0., 0., 1.))

    def test_pixel_projection_identity(self):
        rot = rot_matrix_from_quat(0.0, 0.0, 0.0, 1.0)
        # Camera frame rotated to point +Z forward -> swap axis to align with world +X
        rot_cam_to_world = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
        res = project_pixel_to_world_ray(0.5, 0.5, 640, 480, 500.0, 500.0, 320.0, 240.0, rot_cam_to_world, (1.0, 2.0, 0.5))
        self.assertIsNotNone(res)
        origin, d = res
        self.assertEqual(origin, (1.0, 2.0))
        self.assertAlmostEqual(d[0], 1.0, places=3)
        self.assertAlmostEqual(d[1], 0.0, places=3)


class TestGPAndStreamingTopology(unittest.TestCase):
    def test_gp_proposes_corridor_and_doorway(self):
        gp = PolarGaussianProcess(bins=120, length_scale=0.14)
        # Synthetic 360-deg scan: open east (0), open west (pi), open north doorway (pi/2), wall south (-pi/2)
        n = 360
        angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
        ranges = np.full(n, 1.0, dtype=float)
        for i, a in enumerate(angles):
            if abs(a) < 0.35 or abs(abs(a) - math.pi) < 0.35:
                ranges[i] = 5.0
            elif abs(a - math.pi / 2.0) < 0.25:
                ranges[i] = 3.2
        props = gp.propose(ranges, -math.pi, 2.0 * math.pi / n, 0.1, 8.0, scan_yaw_world=0.0)
        headings = [p.heading_world for p in props]
        self.assertGreaterEqual(len(headings), 2)
        self.assertTrue(any(abs(h - math.pi / 2.0) < 0.35 for h in headings))

    def test_doorway_measurement_and_anti_bleed(self):
        grid = _make_corridor_with_side_room()
        cfg = SlimConfig()
        geom = measure_portal_cross_section(grid, (5.7, 6.0), math.pi / 2.0, width_min=0.65, width_max=2.5)
        self.assertIsNotNone(geom)
        self.assertAlmostEqual(geom.width_m, 1.0, delta=0.35)

        topo = TopoGraph(cfg)
        sem = TaskSemantics.from_fields(
            "yellow_cup", "yellow cup",
            obj_key_objects=["desk", "monitor", "chair", "keyboard"],
            obj_negative_clues=["cardboard box", "fire extinguisher"],
        )
        topo.set_semantics(sem)
        from slim.slim_gp_portals import DirectionProposal
        topo.update(grid, (5.7, 6.0), 0.0, [DirectionProposal(math.pi / 2.0, 0.5, 3.0, 0.1, 8)], now=1.0)
        self.assertGreaterEqual(len(topo.portals), 1)

        # Looking INTO north doorway attributes peek semantics to portal.
        topo.ingest_env_detections(["desk", "monitor"], (5.7, 6.5), cam_yaw_world=math.pi / 2.0)
        portal = next(iter(topo.portals.values()))
        self.assertGreater(portal.peek_score, 0.0)

        # Cross into north room -> streaming commit creates Place #2.
        topo.update(grid, (5.7, 7.2), math.pi / 2.0, [], now=2.0)
        topo.update(grid, (5.7, 8.1), math.pi / 2.0, [], now=3.0)
        self.assertEqual(topo.current_place_id, 2)
        self.assertTrue(portal.crossed)

        # Looking OUTWARD back toward corridor must NOT pollute Place #2 with corridor negative clues.
        prev_score = topo.places[2].semantic_score
        topo.ingest_env_detections(["cardboard box", "fire extinguisher"], (5.7, 7.9), cam_yaw_world=-math.pi / 2.0)
        self.assertAlmostEqual(topo.places[2].semantic_score, prev_score, places=5)

    def test_b3_preserves_nested_child_doorway_and_defers_negative_turn(self):
        grid = _make_corridor_with_side_room()
        cfg = SlimConfig()
        topo = TopoGraph(cfg)
        sem = TaskSemantics.from_fields("ladder", "ladder", obj_key_objects=["shelf"], obj_negative_clues=["cardboard box"])
        topo.set_semantics(sem)
        from slim.slim_gp_portals import DirectionProposal
        topo.update(grid, (5.7, 6.0), 0.0, [DirectionProposal(math.pi / 2.0, 0.5, 3.0, 0.1, 8)], now=1.0)
        portal = next(iter(topo.portals.values()))
        # Peek negative clues in side room -> sharp > 60 deg side turn gets deferred by scheduler.
        portal.peek_labels["cardboard box"] = 3
        portal.peek_score = compute_semantic_score(portal.peek_labels, sem, cfg)
        self.assertLess(portal.peek_score, -0.10)
        sched = SlimScheduler(cfg)
        tracker = TargetTracker(cfg)
        cand = sched.choose_action(grid, topo, tracker, (5.7, 6.0), 0.0, [], now=2.0)
        self.assertIsNotNone(cand)
        self.assertNotEqual(cand.portal_id, portal.portal_id)
        self.assertTrue(portal.deferred)


class TestTargetTrackerAndSafetyMux(unittest.TestCase):
    def test_arbitration_event_wire_format(self):
        tracker = TargetTracker(SlimConfig())
        tracker.track_id = 7
        tracker._emit_a6("target_semantic_locked", 3.5)
        record = tracker.pending_events.pop()
        self.assertEqual(record["event"], "target_semantic_locked")
        self.assertEqual(record["target_track_id"], 7)
        self.assertNotIn("goal_event", record)  # added by the metrics callback

    def test_false_positive_071312_rejected_and_suppressed(self):
        cfg = SlimConfig()
        tracker = TargetTracker(cfg)
        sem = TaskSemantics.from_fields("yellow_cup", "yellow cup")
        # Simulate 071312: detections arrive only from stationary origin -> no triangulation, MUST NOT complete.
        for i in range(6):
            t = 10.0 + i * 0.2
            tracker.ingest_frame(
                det_stamp=t, now=t + 0.05,
                target_dets=[DetectionItem("yellow cup", 0.50, 0.5, 0.5, 0.04, 0.04)],
                env_dets=[], sem=sem,
                ray_projector_odom=lambda d, s: ((0.0, 0.0), (1.0, 0.0)),
                odom_to_map=lambda xy: xy,
                robot_map_xy=(0.0, 0.0), robot_map_yaw=0.0,
            )
        self.assertFalse(tracker.is_done())

        self.assertEqual(tracker.pending_events[0]["event"], "target_semantic_detected")
        self.assertEqual(tracker.pending_events[0]["score"], 0.50)

        # Now provide valid parallax -> locates target -> arrive & see 4 empty frames -> false positive suppressed.
        target = (3.0, 1.0)
        for i, ox in enumerate((0.0, 0.4, 0.8)):
            t = 15.0 + i * 0.25
            dx, dy = target[0] - ox, target[1] - 0.0
            n = math.hypot(dx, dy)
            tracker.ingest_frame(
                det_stamp=t, now=t + 0.05,
                target_dets=[DetectionItem("yellow cup", 0.55, 0.5, 0.5, 0.04, 0.04)],
                env_dets=[], sem=sem,
                ray_projector_odom=lambda d, s, ox=ox, dx=dx, dy=dy, n=n: ((ox, 0.0), (dx / n, dy / n)),
                odom_to_map=lambda xy: xy,
                robot_map_xy=(ox, 0.0), robot_map_yaw=0.0,
            )
        self.assertEqual(tracker.state, TargetTracker.STATE_LOCATED)
        tracker.begin_terminal_reobserve()
        for i in range(cfg.false_pos_empty_frames):
            t = 17.0 + i * 0.2
            tracker.ingest_frame(
                det_stamp=t, now=t + 0.05, target_dets=[], env_dets=[], sem=sem,
                ray_projector_odom=lambda d, s: None, odom_to_map=lambda xy: xy,
                robot_map_xy=(2.0, 1.0), robot_map_yaw=0.0,
            )
        self.assertEqual(tracker.state, TargetTracker.STATE_IDLE)
        self.assertEqual(len(tracker.false_positive_zones), 1)

    def test_valid_parallax_and_close_fresh_hits_complete(self):
        cfg = SlimConfig()
        tracker = TargetTracker(cfg)
        sem = TaskSemantics.from_fields("yellow_cup", "yellow cup")
        target = (2.0, 0.5)
        for i, ox in enumerate((0.5, 0.8, 1.1, 1.2, 1.3)):
            t = 20.0 + i * 0.2
            dx, dy = target[0] - ox, target[1] - 0.0
            n = math.hypot(dx, dy)
            tracker.ingest_frame(
                det_stamp=t, now=t + 0.05,
                target_dets=[DetectionItem("yellow cup", 0.62, 0.5, 0.5, 0.08, 0.08)],
                env_dets=[], sem=sem,
                ray_projector_odom=lambda d, s, ox=ox, dx=dx, dy=dy, n=n: ((ox, 0.0), (dx / n, dy / n)),
                odom_to_map=lambda xy: xy,
                robot_map_xy=(ox, 0.0), robot_map_yaw=0.0,
            )
        self.assertTrue(tracker.is_done())

    def test_safety_mux_a1_no_visual_override_during_parallax_and_braking(self):
        cfg = SlimConfig()
        mux = SafetyMuxCore(cfg)
        # A1 regression: during PARALLAX, even if target_box_cx is centered (0.5), TEB turn must pass through.
        intent = MotionIntent(seq_id=1, phase="PARALLAX", robot_yaw=0.0, route_initial_yaw=0.5, target_box_cx=0.5)
        lin, ang, reason = mux.filter_velocity(0.25, 0.70, intent, fwd_clearance_m=2.0, all_clearance_m=1.5, now=1.0)
        self.assertGreater(ang, 0.60)
        self.assertNotEqual(reason, "terminal_visual_align")

        # Rear-facing route (> 80 deg) triggers bounded pre-align in place.
        intent_rear = MotionIntent(seq_id=2, phase="EXPLORE", robot_yaw=0.0, route_initial_yaw=2.6)
        lin, ang, reason = mux.filter_velocity(0.0, 0.0, intent_rear, fwd_clearance_m=2.0, all_clearance_m=0.8, now=2.0)
        self.assertEqual(reason, "pre_align")
        self.assertEqual(lin, 0.0)
        self.assertGreater(ang, 0.2)

        # Forward kinematic braking enforces zero velocity at brake_min_gap.
        intent_fwd = MotionIntent(seq_id=3, phase="EXPLORE", robot_yaw=0.0, route_initial_yaw=0.0)
        lin, ang, reason = mux.filter_velocity(0.50, 0.0, intent_fwd, fwd_clearance_m=0.40, all_clearance_m=0.40, now=6.0)
        self.assertEqual(lin, 0.0)

        # Hard zero lock on task_done.
        intent_done = MotionIntent(seq_id=3, phase="DONE", task_done=True)
        lin, ang, reason = mux.filter_velocity(0.40, 0.50, intent_done, fwd_clearance_m=5.0, all_clearance_m=5.0, now=7.0)
        self.assertEqual((lin, ang, reason), (0.0, 0.0, "task_done"))

    def test_expired_track_cannot_reissue_observation_goal(self):
        sent = []
        exe = SlimExecutionController(SlimConfig(), lambda seq, cand, epoch: sent.append(seq))
        for kind, next_id in [("target_parallax", None), ("target_approach", 8)]:
            candidate = ActionCandidate(1, kind, (1., 1.), 0., 1., 0., 1., track_id=7)
            exe.dispatch(candidate, (0., 0.), 0., 1, 1.)
            self.assertFalse(exe.release_stale_target(7))
            self.assertTrue(exe.release_stale_target(next_id))
            self.assertEqual(exe.tick_watchdog((0., 0.), 0., 1, 25.), "ok")
            self.assertIsNone(exe.active)
        self.assertEqual(len(sent), 2)
        self.assertFalse(exe.blocked_zones)
        explore = ActionCandidate(2, "local_frontier", (3., 0.), 0., 3., 0., 1.)
        exe.dispatch(explore, (0., 0.), 0., 1, 30.)
        self.assertFalse(exe.release_stale_target(None))
        self.assertIs(exe.active.candidate, explore)

    def test_single_watchdog_recovery_then_block(self):
        cfg = SlimConfig()
        dispatched = []
        clears = []
        exe = SlimExecutionController(cfg, dispatch_fn=lambda s, c, e: dispatched.append(s), clear_costmaps_fn=lambda: clears.append(1))
        cand = ActionCandidate(2, "local_frontier", (4.0, 0.0), 0.0, 4.0, 0.0, 1.0)
        exe.dispatch(cand, (0.0, 0.0), 0.0, map_epoch=1, now=0.0)
        self.assertEqual(exe.tick_watchdog((0.0, 0.0), 0.0, 1, now=4.0), "ok")
        # Tiny in-place oscillation (0.15 rad) must NOT reset stall timer
        self.assertEqual(exe.tick_watchdog((0.01, 0.0), 0.15, 1, now=4.5), "ok")
        self.assertEqual(exe.tick_watchdog((0.01, 0.0), 0.15, 1, now=6.0), "recovered")
        self.assertEqual(len(clears), 1)
        self.assertEqual(exe.tick_watchdog((0.01, 0.0), 0.15, 1, now=12.0), "failed")
        self.assertIsNone(exe.active)
        self.assertEqual(len(exe.blocked_zones), 1)


    def test_near_portal_never_re_dispatches(self):
        grid = _make_corridor_with_side_room()
        cfg = SlimConfig()
        topo = TopoGraph(cfg)
        from slim.slim_gp_portals import DirectionProposal
        topo.update(grid, (5.7, 6.0), 0.0, [DirectionProposal(math.pi / 2.0, 0.5, 3.0, 0.1, 8)], now=1.0)
        portal = next(iter(topo.portals.values()))
        # Place robot 0.30m from portal entry goal -> scheduler MUST mark crossed & never re-dispatch it!
        gx, gy = portal.entry_goal_xy(margin=0.90)
        sched = SlimScheduler(cfg)
        tracker = TargetTracker(cfg)
        cand = sched.choose_action(grid, topo, tracker, (gx, gy - 0.30), math.pi / 2.0, [], now=2.0)
        self.assertTrue(portal.crossed)
        if cand is not None:
            self.assertGreaterEqual(math.hypot(cand.goal_xy[0] - gx, cand.goal_xy[1] - (gy - 0.30)), 0.65)


    def test_terminal_reobserve_timeout_and_large_close_confirm(self):
        cfg = SlimConfig()
        tracker = TargetTracker(cfg)
        sem = TaskSemantics.from_fields("plant", "plant")
        target = (2.2, 0.0)
        # First triangulate with strong peak score (0.72)
        for i, (ox, oy) in enumerate(((0.0, 0.0), (0.0, 0.3), (0.0, 0.6))):
            t = 30.0 + i * 0.2
            dx, dy = target[0] - ox, target[1] - oy
            n = math.hypot(dx, dy)
            tracker.ingest_frame(
                det_stamp=t, now=t + 0.05,
                target_dets=[DetectionItem("plant", 0.72, 0.5, 0.4, 0.10, 0.10)],
                env_dets=[], sem=sem,
                ray_projector_odom=lambda d, s, ox=ox, oy=oy, dx=dx, dy=dy, n=n: ((ox, oy), (dx / n, dy / n)),
                odom_to_map=lambda xy: xy,
                robot_map_xy=(ox, oy), robot_map_yaw=0.0,
            )
        self.assertEqual(tracker.state, TargetTracker.STATE_LOCATED)
        tracker.begin_terminal_reobserve(now=31.0)
        # Stationary close-up with large 16% box and slightly dipped score (0.23) confirms after 5 fresh frames
        for i in range(5):
            t = 31.2 + i * 0.15
            tracker.ingest_frame(
                det_stamp=t, now=t + 0.05,
                target_dets=[DetectionItem("plant", 0.23, 0.55, 0.36, 0.13, 0.16)],
                env_dets=[], sem=sem,
                ray_projector_odom=lambda d, s: ((0.0, 0.6), (1.0, 0.0)),
                odom_to_map=lambda xy: xy,
                robot_map_xy=(0.0, 0.6), robot_map_yaw=0.0,
            )
        self.assertTrue(tracker.is_done())

        # Verify bounded 4.5s timeout exits reobserving cleanly even without empty frames
        tr2 = TargetTracker(cfg)
        tr2.state = TargetTracker.STATE_APPROACH
        tr2.begin_terminal_reobserve(now=50.0)
        self.assertFalse(tr2.tick_reobserve_timeout(53.0))
        self.assertTrue(tr2.tick_reobserve_timeout(55.0))
        self.assertFalse(tr2.reobserving)


    def test_far_tiny_box_advances_instead_of_staring(self):
        grid = _make_corridor_with_side_room()
        cfg = SlimConfig()
        tr = TargetTracker(cfg)
        tr.state = TargetTracker.STATE_LOCATED
        tr.estimate_map_xy = (4.5, 6.0)
        tr.last_bearing_map = 0.0
        tr.last_box_max_dim = 0.015  # still far away (~4.3m)
        # Must NOT trigger observe-ring brake even though estimate_map_xy is 1.5m away!
        self.assertFalse(tr.is_within_observe_ring((3.0, 6.0)))
        goals = tr.propose_goals(grid, (3.0, 6.0), 0.0)
        self.assertTrue(len(goals) >= 1)
        self.assertGreater(goals[0].goal_xy[0], 3.7)


    def test_round1_sim2real_recess_hysteresis_and_pedestal_los(self):
        # 1) Shallow wall recess must not project portal goal across occupied back wall into exterior unknown space.
        arr = np.full((80, 80), -1, dtype=np.int8)
        arr[30:50, 10:70] = 0  # south corridor y=3.0..5.0
        arr[20:30, 35:50] = 0  # shallow 1.0m recess y=2.0..3.0
        arr[19, 34:51] = 100   # solid back wall at y=1.95
        arr[20:30, 34] = 100
        arr[20:30, 50] = 100
        grid = MapGrid(arr, 0.10, 0.0, 0.0)
        cfg = SlimConfig()
        topo = TopoGraph(cfg)
        from slim.slim_gp_portals import PortalGeometry
        from slim.slim_topo_graph import PortalEdge
        topo.update(grid, (4.2, 3.8), -math.pi / 2.0, [], now=1.0)
        recess_portal = PortalEdge(
            portal_id=99, src_place_id=1, dst_place_id=None,
            geom=PortalGeometry((4.2, 2.35), (3.5, 2.35), (4.9, 2.35), (0.0, -1.0), 1.4, -math.pi / 2.0),
        )
        topo.portals[99] = recess_portal
        sched = SlimScheduler(cfg)
        self.assertIsNone(sched._score_portal_candidate(3, grid, topo, recess_portal, (4.2, 3.8), -math.pi / 2.0, [], now=1.0))

        # 2) Slow 0.08m/tick crossing & reverse backtrack must trigger Schmitt-trigger hysteresis reliably.
        grid2 = _make_corridor_with_side_room()
        topo2 = TopoGraph(cfg)
        from slim.slim_gp_portals import DirectionProposal
        topo2.update(grid2, (5.7, 5.2), math.pi / 2.0, [DirectionProposal(math.pi / 2.0, 0.5, 3.5, 0.1, 8)], now=1.0)
        self.assertEqual(len(topo2.portals), 1)
        p_edge = next(iter(topo2.portals.values()))
        cy = p_edge.geom.center_xy[1]
        for k, dy in enumerate([-0.40, -0.30, -0.20, -0.10, 0.00, 0.10, 0.18, 0.26]):
            topo2.update(grid2, (p_edge.geom.center_xy[0], cy + dy), math.pi / 2.0, [], now=2.0 + k * 0.2)
        self.assertNotEqual(topo2.current_place_id, 1)
        for k, dy in enumerate([0.18, 0.08, -0.04, -0.14, -0.24, -0.32, -0.38]):
            topo2.update(grid2, (p_edge.geom.center_xy[0], cy + dy), -math.pi / 2.0, [], now=5.0 + k * 0.2)
        self.assertEqual(topo2.current_place_id, 1)

        # 3) Pedestal occupied target cell must still allow unobstructed 1.3m ring viewpoints via end_margin_m.
        arr3 = np.zeros((60, 60), dtype=np.int8)
        arr3[30, 30] = 100  # e3_cup_pedestal cell itself occupied
        grid3 = MapGrid(arr3, 0.10, 0.0, 0.0)
        tr = TargetTracker(cfg)
        tr.state = TargetTracker.STATE_LOCATED
        tr.estimate_map_xy = (3.05, 3.05)
        tr.last_box_max_dim = 0.04
        props = tr.propose_goals(grid3, (1.2, 3.05), 0.0)
        self.assertGreaterEqual(len(props), 1)

        # 4) Self hot-handoff (<0.50m goal delta) must be rejected.
        exe = SlimExecutionController(cfg, dispatch_fn=lambda *_: None)
        c1 = ActionCandidate(3, "dfs_backtrack", (2.0, 2.0), 0.0, 1.0, 0.0, 0.5)
        c2 = ActionCandidate(3, "dfs_backtrack", (2.05, 2.02), 0.0, 1.0, 0.0, 0.5)
        exe.dispatch(c1, (1.3, 2.0), 0.0, map_epoch=1, now=1.0)
        self.assertFalse(exe.can_hot_handoff(grid3, (1.3, 2.0), 0.0, c2))


class TestRouteContinuity(unittest.TestCase):
    def setUp(self):
        self.cfg = load_slim_config(os.path.join(_REPO_ROOT, "scripts/config/slim_defaults.yaml"))
        self.topo = TopoGraph(self.cfg)
        self.scheduler = SlimScheduler(self.cfg)
        self.addCleanup(self.scheduler.validator.shutdown)
        self.tracker = TargetTracker(self.cfg)

    def test_split_scan_in_rotated_corridor(self):
        cells = np.zeros((150, 150), dtype=np.int8)
        cells[[65, 84], :] = 100
        cells[75, 86:] = -1
        for k in range(4):
            grid = MapGrid(np.rot90(cells, k), .10, 0., 0.)
            # np.rot90 rotates in array coordinates with increasing row = +y.
            yaw = -k * math.pi / 2
            xy = (7.5 - .05 * math.sin(yaw), 7.5 + .05 * math.cos(yaw))
            self.assertEqual(grid.raycast(xy, yaw, 5.)[1], "unknown")
            chosen = self.scheduler.choose_action(grid, self.topo, self.tracker, xy, yaw, [], 1.)
            self.assertEqual(chosen.kind, "corridor_advance")
            self.assertTrue(grid.clear_segment(xy, chosen.goal_xy,
                                               self.cfg.robot_radius + self.cfg.min_obstacle_dist))
            self.assertGreater(math.cos(chosen.initial_heading_rad - yaw), .95)
            self.assertGreater(chosen.path_length_m, 2.)

    def test_no_unobserved_shortcut_or_blind_forward_step(self):
        for obstacle in (-1, 100):
            cells = np.zeros((80, 80), dtype=np.int8)
            cells[[30, 49], :] = 100
            cells[:, 50:] = obstacle
            grid = MapGrid(cells, .1, 0., 0.)
            self.assertFalse(grid.clear_segment((4., 4.), (6., 4.), .35))
            self.assertIsNone(self.scheduler.corridor_action(grid, self.topo, (4., 4.), 0., [], 1., None))

    def test_both_sides_probe_return_and_no_repeat(self):
        base = np.full((120, 120), 100, dtype=np.int8)
        base[51:69, 5:115] = 0
        base[69:71, 52:68] = 0
        base[71:99, 40:80] = 0
        for cells in (base, base[::-1]):
            grid = MapGrid(cells, .1, 0., 0.)
            topo = TopoGraph(self.cfg)
            origin = (6., 6.)
            route = self.scheduler.corridor_action(grid, topo, origin, 0., [], 1., None)
            self.assertIsNotNone(route)
            probe = self.scheduler.side_probe(grid, topo, origin, 0., route, [], 1.)
            self.assertEqual(probe.kind, "side_probe")
            self.assertGreater(abs(probe.goal_xy[1] - 6.), 1.6)
            topo.visited_xy.append(probe.goal_xy)
            back = self.scheduler.return_from_probe(grid, topo, probe.goal_xy, probe, [], 2.)
            self.assertGreater(back.goal_xy[0], origin[0])
            self.assertTrue(grid.clear_segment(probe.goal_xy, back.goal_xy, self.cfg.planning_clearance))
            self.assertEqual(back.through_heading, route.through_heading)
            self.assertIsNone(self.scheduler.side_probe(grid, topo, origin, 0., route, [], 3.))
            self.assertIsNone(self.scheduler.return_from_probe(grid, topo, probe.goal_xy, probe,
                                                               [(back.goal_xy, 10.)], 3.))

    def test_side_opening_uses_clear_active_lane_across_missing_returns(self):
        cells = np.full((120, 120), 100, dtype=np.int8)
        cells[51:69, 5:115] = 0
        cells[69:71, 52:68] = 0
        cells[71:99, 40:80] = 0
        cells[60, 73:] = -1
        grid = MapGrid(cells, .1, 0., 0.)
        origin = (6., 6.05)
        active = ActionCandidate(2, "corridor_advance", (10., 6.45), 0., 4., .1, 1., through_heading=0.)
        self.assertIsNotNone(self.scheduler.side_probe(grid, self.topo, origin, 0., active, [], 1.))
        cells[51:69, 74] = 100
        blocked = MapGrid(cells, .1, 0., 0.)
        self.assertIsNone(self.scheduler.side_probe(blocked, self.topo, origin, 0., active, [], 1.))

    def test_elbow_turns_without_returning_to_the_corner(self):
        data = np.full((110, 110), 100, dtype=np.int8)
        data[30:50, 5:80] = 0
        data[40:105, 60:80] = 0
        grid = MapGrid(data, .1, 0., 0.)
        active = self.scheduler.corridor_action(grid, self.topo, (3.,4.), 0., [], 1., None)
        self.scheduler.through_heading = active.through_heading
        self.assertIsNone(self.scheduler.side_probe(grid, self.topo, (6.35,4.), 0., active, [], 2.))
        turn = self.scheduler.corridor_action(grid, self.topo, (7.2,4.), 0., [], 3., None)
        self.assertAlmostEqual(turn.through_heading, math.pi/2)
        self.assertGreater(turn.goal_xy[1], 7.)

    def test_equal_branches_favor_less_covered_side_and_mirror(self):
        cells = np.full((140, 140), 100, dtype=np.int8)
        cells[0:70, 60:80] = 0
        cells[60:80, :] = 0
        grid = MapGrid(cells, .1, 0., 0.)
        for sign in (1, -1):
            self.topo.visited_xy = [(7.-sign*k, 2.) for k in range(6)] + [(7.,5.)]
            choice = self.scheduler.corridor_action(grid, self.topo, (7.,7.), math.pi/2, [], 1., None)
            self.assertGreater((choice.goal_xy[0] - 7.) * sign, 1.)

    def test_positive_child_does_not_steal_return_after_a_probe(self):
        from slim.slim_gp_portals import DirectionProposal
        grid = _make_corridor_with_side_room()
        xy = (5.7, 6.)
        self.topo.update(grid, xy, 0., [DirectionProposal(math.pi/2, .5, 3., .1, 8)], now=1.)
        portal = next(iter(self.topo.portals.values()))
        portal.peek_score = .2
        before = self.scheduler.choose_action(grid, self.topo, self.tracker, xy, 0., [], 1.)
        self.assertEqual(before.portal_id, portal.portal_id)
        portal.peek_score = .8
        self.topo.visited_xy.append(before.goal_xy)
        self.scheduler.through_heading = 0.
        after = self.scheduler.choose_action(grid, self.topo, self.tracker, xy, 0., [], 2.)
        self.assertEqual(after.kind, "corridor_advance")
        self.assertFalse(portal.crossed)

    def test_oblique_target_preempts_route_without_premature_lock(self):
        grid = MapGrid(np.zeros((100, 100), dtype=np.int8), .1, 0., 0.)
        xy = (2., 5.)
        tr = self.tracker
        tr.state, tr.track_id = tr.STATE_SIGHTED, 1
        tr.last_bearing_map, tr.last_score = 0., .26
        tr.sight_hits = 1
        self.assertIsNone(self.scheduler.choose_action(grid, self.topo, tr, xy, 0., [], 1., target_only=True))
        tr.sight_hits = 2
        cand = self.scheduler.choose_action(grid, self.topo, tr, xy, .1, [], 2.,
                                            active_heading=math.pi/6, active_rem_m=5., target_only=True)
        self.assertEqual(cand.kind, "target_parallax")
        self.assertGreater(abs(cand.goal_xy[1] - xy[1]), self.cfg.parallax_min_baseline_m)
        self.assertIsNone(tr.estimate_map_xy)
        self.assertFalse(tr.is_done())
        cells = grid.grid.copy()
        cells[:, 25] = 100
        self.assertEqual(tr.propose_goals(MapGrid(cells, .1, 0., 0.), xy, 0.), [])

    def test_dense_views_retain_baseline_but_expire(self):
        tr = self.tracker
        det = DetectionItem("object", .3, .5, .5, .025, .025)
        def expose(t, x):
            origin = (x, 0.)
            tr.ingest_frame(t, t, [det], [], None, lambda *_: (origin, (1., 0.)),
                            lambda p: p, origin, 0.)
        for k in range(15):
            expose(1. + .1*k, .05*k)
        self.assertEqual(len(tr.rays_odom), 8)
        self.assertEqual(tr.rays_odom[0].origin_xy, (0., 0.))
        self.assertAlmostEqual(tr.rays_odom[-1].origin_xy[0], .7)
        self.assertIsNone(tr.estimate_map_xy)
        expose(9., .8)
        self.assertEqual(len(tr.rays_odom), 1)


if __name__ == "__main__":
    unittest.main()
