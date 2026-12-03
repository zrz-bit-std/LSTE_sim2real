#!/usr/bin/env python3
"""Unit tests for Q4 (state-aware speed cap) and Q5 (LOCKED visual centering)."""

import math
import unittest

from lste_cmd_vel_visual_align import (
    TargetVisualAlignController,
    state_speed_ceiling,
)


class SpeedCeilingAndVisualAlignTest(unittest.TestCase):
    def test_state_speed_ceiling(self):
        self.assertAlmostEqual(state_speed_ceiling(0, 0.85), 0.85)
        self.assertAlmostEqual(state_speed_ceiling(1, 0.85), 0.58)
        self.assertAlmostEqual(state_speed_ceiling(2, 0.85), 0.40)
        self.assertAlmostEqual(state_speed_ceiling(0, 0.72, junction_opening=False), 0.72)
        self.assertAlmostEqual(state_speed_ceiling(0, 0.72, junction_opening=True, junction_max_speed=0.42), 0.42)

    def test_locked_visual_align_rotates_toward_target_and_stops_at_center(self):
        ctrl = TargetVisualAlignController(
            hfov_rad=math.radians(62.0),
            deadband_rad=math.radians(5.0),
            kp=1.35,
            max_angular_speed=0.45,
            min_angular_speed=0.10,
            max_detection_age_s=0.65,
        )
        # Target at left edge cx=0.12 -> e_yaw ~ +23.5 deg (+0.41 rad)
        ctrl.record_detection(cx=0.12, now_s=10.0, odom_yaw=0.50)

        # Immediately: rotate left (+w), v=0.0
        ovr, vx, wz, reason = ctrl.compute_command(2, 10.05, 0.50, 0.50, -0.40)
        self.assertTrue(ovr)
        self.assertEqual(vx, 0.0)
        self.assertGreater(wz, 0.0)
        self.assertLessEqual(wz, 0.45)
        self.assertEqual(reason, "target_visual_align_rotate")

        # Robot rotates +0.36 rad between frames -> remaining error ~ 2.9 deg <= 5 deg deadband
        ovr2, vx2, wz2, reason2 = ctrl.compute_command(2, 10.20, 0.86, 0.35, 0.80)
        self.assertTrue(ovr2)
        self.assertAlmostEqual(vx2, 0.35)
        self.assertEqual(wz2, 0.0)  # Immediately brake rotation to prevent overshoot!
        self.assertEqual(reason2, "target_visual_align_centered")

    def test_stale_detection_or_non_locked_releases_override(self):
        ctrl = TargetVisualAlignController(max_detection_age_s=0.65)
        ctrl.record_detection(cx=0.15, now_s=10.0, odom_yaw=0.0)
        # Non-locked state -> pass-through
        ovr, vx, wz, reason = ctrl.compute_command(1, 10.1, 0.0, 0.4, -0.2)
        self.assertFalse(ovr)
        self.assertIsNone(reason)
        # Stale detection -> pass-through
        ovr2, vx2, wz2, reason2 = ctrl.compute_command(2, 11.0, 0.0, 0.4, -0.2)
        self.assertFalse(ovr2)
        self.assertIsNone(reason2)

    def test_centered_sustained_teb_pivot_turn_yields_then_recovers(self):
        ctrl = TargetVisualAlignController(
            hfov_rad=math.radians(62.0),
            deadband_rad=math.radians(5.0),
            max_detection_age_s=0.65,
            pivot_yield_hold_s=0.35,
            pivot_yield_duration_s=6.0,
            pivot_linear_threshold=0.03,
            pivot_angular_threshold=0.15,
        )
        ctrl.record_detection(cx=0.50, now_s=10.0, odom_yaw=1.40)

        # Before hold expires: still brakes residual wz
        ovr1, vx1, wz1, r1 = ctrl.compute_command(2, 10.10, 1.40, -0.001, 0.72)
        self.assertTrue(ovr1)
        self.assertEqual(vx1, 0.0)
        self.assertEqual(wz1, 0.0)
        self.assertEqual(r1, "target_visual_align_centered")

        ovr2, vx2, wz2, r2 = ctrl.compute_command(2, 10.25, 1.40, -0.001, 0.72)
        self.assertTrue(ovr2)
        self.assertEqual(r2, "target_visual_align_centered")

        # Once hold >= 0.35s: yields to TEB pivot turn
        ovr3, vx3, wz3, r3 = ctrl.compute_command(2, 10.50, 1.40, -0.001, 0.72)
        self.assertFalse(ovr3)
        self.assertAlmostEqual(vx3, -0.001)
        self.assertAlmostEqual(wz3, 0.72)
        self.assertIsNone(r3)

        # During yield window even if robot rotated >5 deg off center: keep yielding
        ctrl.record_detection(cx=0.68, now_s=10.95, odom_yaw=1.58)
        ovr4, vx4, wz4, r4 = ctrl.compute_command(2, 11.00, 1.58, 0.0, 0.72)
        self.assertFalse(ovr4)
        self.assertAlmostEqual(wz4, 0.72)
        self.assertIsNone(r4)

        # After yield window expires: normal visual align rotate resumes
        ctrl.record_detection(cx=0.15, now_s=16.95, odom_yaw=0.50)
        ovr5, vx5, wz5, r5 = ctrl.compute_command(2, 17.00, 0.50, 0.0, -0.20)
        self.assertTrue(ovr5)
        self.assertEqual(vx5, 0.0)
        self.assertGreater(wz5, 0.0)
        self.assertEqual(r5, "target_visual_align_rotate")


if __name__ == "__main__":
    unittest.main()
