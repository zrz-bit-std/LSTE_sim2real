#!/usr/bin/env python3
"""ROS-free state-aware speed ceiling and LOCKED visual-centering servo."""

import math


def wrap_angle(rad):
    """Wrap angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(rad), math.cos(rad))


def state_speed_ceiling(
    lste_state,
    base_max_speed,
    sus_max_speed=0.58,
    locked_max_speed=0.40,
    junction_opening=False,
    junction_max_speed=0.42,
):
    """Return forward speed cap by LSTE state (0=PASS, 1=SUS, 2=LOCKED)."""
    base = max(0.0, float(base_max_speed))
    try:
        st = int(lste_state)
    except (TypeError, ValueError):
        return base
    if st == 2:
        return min(base, max(0.0, float(locked_max_speed)))
    if st == 1:
        return min(base, max(0.0, float(sus_max_speed)))
    if junction_opening:
        return min(base, max(0.0, float(junction_max_speed)))
    return base


class TargetVisualAlignController:
    """Closed-loop yaw centering on LOCKED target detections with odom lead."""

    def __init__(
        self,
        hfov_rad=math.radians(62.0),
        deadband_rad=math.radians(5.0),
        kp=1.35,
        max_angular_speed=0.45,
        min_angular_speed=0.10,
        max_detection_age_s=0.65,
        pivot_yield_hold_s=0.35,
        pivot_yield_duration_s=6.0,
        pivot_linear_threshold=0.03,
        pivot_angular_threshold=0.15,
    ):
        self.hfov_rad = float(hfov_rad)
        self.deadband_rad = float(deadband_rad)
        self.kp = float(kp)
        self.max_angular_speed = max(0.05, float(max_angular_speed))
        self.min_angular_speed = max(0.0, float(min_angular_speed))
        self.max_detection_age_s = max(0.05, float(max_detection_age_s))
        self.pivot_yield_hold_s = max(0.0, float(pivot_yield_hold_s))
        self.pivot_yield_duration_s = max(0.0, float(pivot_yield_duration_s))
        self.pivot_linear_threshold = max(0.0, float(pivot_linear_threshold))
        self.pivot_angular_threshold = max(0.0, float(pivot_angular_threshold))
        self.det_cx = None
        self.det_time = None
        self.det_yaw = None
        self.was_aligning = False
        self._centered_pivot_since = None
        self._yield_until = None

    def record_detection(self, cx, now_s, odom_yaw=None):
        try:
            cx_val = float(cx)
            t_val = float(now_s)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(cx_val) and math.isfinite(t_val)):
            return
        self.det_cx = max(0.0, min(1.0, cx_val))
        self.det_time = t_val
        self.det_yaw = None if odom_yaw is None else float(odom_yaw)

    def clear(self):
        self.det_cx = None
        self.det_time = None
        self.det_yaw = None
        self.was_aligning = False
        self._centered_pivot_since = None
        self._yield_until = None

    def compute_command(
        self,
        lste_state,
        now_s,
        current_yaw,
        incoming_linear_x,
        incoming_angular_z,
    ):
        """Return (override, linear_x, angular_z, reason)."""
        try:
            st = int(lste_state)
        except (TypeError, ValueError):
            st = 0
        if (
            st != 2
            or self.det_cx is None
            or self.det_time is None
            or now_s is None
        ):
            self.was_aligning = False
            self._centered_pivot_since = None
            self._yield_until = None
            return False, float(incoming_linear_x), float(incoming_angular_z), None
        age = float(now_s) - float(self.det_time)
        if age < 0.0 or age > self.max_detection_age_s:
            self.was_aligning = False
            self._centered_pivot_since = None
            self._yield_until = None
            return False, float(incoming_linear_x), float(incoming_angular_z), None

        if self._yield_until is not None:
            if float(now_s) < self._yield_until:
                self.was_aligning = False
                return False, float(incoming_linear_x), float(incoming_angular_z), None
            self._yield_until = None

        e_yaw_0 = (0.5 - float(self.det_cx)) * self.hfov_rad
        if current_yaw is not None and self.det_yaw is not None:
            e_yaw_rem = wrap_angle(
                e_yaw_0 - wrap_angle(float(current_yaw) - float(self.det_yaw))
            )
        else:
            e_yaw_rem = e_yaw_0

        if abs(e_yaw_rem) > self.deadband_rad:
            self._centered_pivot_since = None
            raw_w = self.kp * e_yaw_rem
            mag = max(self.min_angular_speed, min(self.max_angular_speed, abs(raw_w)))
            wz = mag if e_yaw_rem > 0.0 else -mag
            self.was_aligning = True
            return True, 0.0, float(wz), "target_visual_align_rotate"

        in_vx = float(incoming_linear_x)
        in_wz = float(incoming_angular_z)
        if (
            in_vx <= self.pivot_linear_threshold
            and abs(in_wz) >= self.pivot_angular_threshold
        ):
            if self._centered_pivot_since is None:
                self._centered_pivot_since = float(now_s)
            if (float(now_s) - self._centered_pivot_since) >= self.pivot_yield_hold_s:
                self._centered_pivot_since = None
                self._yield_until = float(now_s) + self.pivot_yield_duration_s
                self.was_aligning = False
                return False, in_vx, in_wz, None
        else:
            self._centered_pivot_since = None

        # Within deadband: immediately stop residual rotation to prevent overshoot
        # while allowing positive forward approach toward close_box.
        self.was_aligning = False
        vx = max(0.0, in_vx)
        return True, float(vx), 0.0, "target_visual_align_centered"
class SusAObserveController:
    """On Sus-A, halt motion, rotate back to last target bbox yaw, and hold 2s."""

    def __init__(
        self,
        hfov_rad=math.radians(62.0),
        deadband_rad=math.radians(5.0),
        kp=1.35,
        max_angular_speed=0.45,
        min_angular_speed=0.10,
        observe_duration_s=2.0,
        max_bbox_age_s=15.0,
    ):
        self.hfov_rad = float(hfov_rad)
        self.deadband_rad = float(deadband_rad)
        self.kp = float(kp)
        self.max_angular_speed = max(0.05, float(max_angular_speed))
        self.min_angular_speed = max(0.0, float(min_angular_speed))
        self.observe_duration_s = max(0.0, float(observe_duration_s))
        self.max_bbox_age_s = max(0.0, float(max_bbox_age_s))
        self.last_det_cx = None
        self.last_det_time = None
        self.last_det_yaw = None
        self.active_episode = False
        self.episode_completed = False
        self.hold_started_at = None

    @staticmethod
    def is_sus_a(lste_state, subtype):
        try:
            st = int(lste_state)
        except (TypeError, ValueError):
            st = 0
        return st == 1 and str(subtype or "").strip().lower() == "sus-a"

    def record_detection(self, cx, now_s, odom_yaw=None):
        try:
            cx_val = float(cx)
            t_val = float(now_s)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(cx_val) and math.isfinite(t_val)):
            return
        self.last_det_cx = max(0.0, min(1.0, cx_val))
        self.last_det_time = t_val
        self.last_det_yaw = None if odom_yaw is None else float(odom_yaw)

    def clear(self, clear_last_bbox=False):
        self.active_episode = False
        self.episode_completed = False
        self.hold_started_at = None
        if clear_last_bbox:
            self.last_det_cx = None
            self.last_det_time = None
            self.last_det_yaw = None

    def update_state(self, lste_state, subtype):
        if self.is_sus_a(lste_state, subtype):
            if not self.active_episode and not self.episode_completed:
                self.active_episode = True
                self.hold_started_at = None
        else:
            self.active_episode = False
            self.episode_completed = False
            self.hold_started_at = None

    def _has_valid_bbox(self, now_s):
        if self.last_det_cx is None or self.last_det_time is None:
            return False
        age = float(now_s) - float(self.last_det_time)
        return 0.0 <= age <= self.max_bbox_age_s

    def compute_command(
        self,
        lste_state,
        subtype,
        now_s,
        current_yaw,
        incoming_linear_x,
        incoming_angular_z,
    ):
        """Return (override, linear_x, angular_z, reason)."""
        self.update_state(lste_state, subtype)
        if not self.active_episode or self.episode_completed:
            return False, float(incoming_linear_x), float(incoming_angular_z), None
        if now_s is None:
            return True, 0.0, 0.0, "sus_a_observe_hold"

        now_val = float(now_s)
        if self.hold_started_at is not None:
            if (now_val - self.hold_started_at) < self.observe_duration_s:
                return True, 0.0, 0.0, "sus_a_observe_hold"
            self.active_episode = False
            self.episode_completed = True
            self.hold_started_at = None
            return False, float(incoming_linear_x), float(incoming_angular_z), None

        if self._has_valid_bbox(now_val):
            e_yaw_0 = (0.5 - float(self.last_det_cx)) * self.hfov_rad
            if current_yaw is not None and self.last_det_yaw is not None:
                e_yaw_rem = wrap_angle(
                    e_yaw_0 - wrap_angle(float(current_yaw) - float(self.last_det_yaw))
                )
            else:
                e_yaw_rem = e_yaw_0
            if abs(e_yaw_rem) > self.deadband_rad:
                raw_w = self.kp * e_yaw_rem
                mag = max(self.min_angular_speed, min(self.max_angular_speed, abs(raw_w)))
                wz = mag if e_yaw_rem > 0.0 else -mag
                return True, 0.0, float(wz), "sus_a_align_to_last_bbox"

        self.hold_started_at = now_val
        return True, 0.0, 0.0, "sus_a_observe_hold"
