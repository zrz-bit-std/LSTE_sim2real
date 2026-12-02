"""Exercise the real_lab speed profile and the actual lifecycle command wiring."""

import os
from pathlib import Path
import subprocess
import unittest

import yaml

from lste_cmd_vel_visual_align import state_speed_ceiling


ROOT = Path(__file__).resolve().parents[3]


class Sim2RealMuxProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = yaml.safe_load(
            (ROOT / "scripts/config/pipeline_defaults.yaml").read_text()
        )

    def test_scene_profile_retains_distinct_state_and_junction_limits(self):
        cfg = self.profile
        base = cfg["MUX_GOVERNOR_MAX_SPEED"]
        self.assertEqual(base, cfg["TEB_MAX_LINEAR_SPEED"])
        self.assertLess(cfg["MUX_LOCKED_MAX_SPEED"], cfg["MUX_SUS_MAX_SPEED"])
        self.assertLess(cfg["MUX_SUS_MAX_SPEED"], base)
        for state, expected in ((0, base), (1, cfg["MUX_SUS_MAX_SPEED"]),
                                (2, cfg["MUX_LOCKED_MAX_SPEED"])):
            actual = state_speed_ceiling(
                state, base, cfg["MUX_SUS_MAX_SPEED"], cfg["MUX_LOCKED_MAX_SPEED"]
            )
            self.assertAlmostEqual(actual, expected)
        self.assertAlmostEqual(
            state_speed_ceiling(
                0, base, junction_opening=True,
                junction_max_speed=cfg["MUX_JUNCTION_MAX_SPEED"],
            ),
            cfg["MUX_JUNCTION_MAX_SPEED"],
        )

    def test_lifecycle_forwards_scene_profile_to_mux(self):
        env = os.environ.copy()
        env.update({k: str(v).lower() if isinstance(v, bool) else str(v)
                    for k, v in self.profile.items()})
        for key in list(env):
            if key.startswith(("MUX_", "CFG_")):
                del env[key]
        env.update(WS=str(ROOT), LSTE_WS=str(ROOT), WAIT_ROSCORE=":",
                   DETECTOR_ROS_NODE="detector")
        script = ROOT / "scripts/lifecycle/nodes/windows/teb_navigation.sh"
        command = (
            'eval "$(bash "$WS/scripts/config/load_pipeline_config.sh")"; '
            'source "$WS/scripts/lifecycle/nodes/config/controllers.sh"; '
            'source "$1"; '
            'tmux_new_window() { if [[ "$3" == cmd_vel_mux ]]; then '
            'printf "%s" "$4"; fi; }; start_teb_navigation_windows'
        )
        rendered = subprocess.check_output(
            ["bash", "-eu", "-c", command, "mux-profile", str(script)],
            env=env, text=True,
        )
        for parameter, key in (
            ("governor_max_speed", "MUX_GOVERNOR_MAX_SPEED"),
            ("governor_min_gap", "MUX_GOVERNOR_MIN_GAP"),
            ("sus_max_speed", "MUX_SUS_MAX_SPEED"),
            ("locked_max_speed", "MUX_LOCKED_MAX_SPEED"),
            ("junction_side_opening_range", "MUX_JUNCTION_SIDE_OPENING_RANGE"),
            ("junction_max_speed", "MUX_JUNCTION_MAX_SPEED"),
        ):
            self.assertIn("_{}:={}".format(parameter, self.profile[key]), rendered)
        self.assertIn("_odom_topic:=/pro3/wheel_odom", rendered)


if __name__ == "__main__":
    unittest.main()
