#!/usr/bin/env python3
"""Sim2Real geometry, hyperparameter, and lifecycle checks for the cut50try -> realshift port."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest
from xml.etree import ElementTree

import yaml

ROOT = Path(__file__).resolve().parents[3]
for rel in ("src/lste_topo_access/scripts", "src/lste_core/scripts"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from lste_slim_safety_mux import MotionIntent, SafetyMuxCore
from slim.slim_config import SlimConfig, load_slim_config
from slim.slim_topo_graph import TaskSemantics, compute_semantic_score


class RealshiftSim2RealProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe_cfg = yaml.safe_load((ROOT / "scripts/config/pipeline_defaults.yaml").read_text(encoding="utf-8"))
        cls.slim_cfg = load_slim_config(str(ROOT / "scripts/config/slim_defaults.yaml"))
        cls.world = ElementTree.parse(ROOT / cls.pipe_cfg["WORLD"])
        cls.bounds = {}
        for link in cls.world.findall('./world/model[@name="real_world_v2"]/link'):
            x, y, _, _, _, yaw = map(float, link.findtext("pose").split())
            dx, dy, _ = map(float, link.findtext("collision/geometry/box/size").split())
            if yaw != 0:
                raise ValueError("Test expects axis-aligned wall boxes")
            cls.bounds[link.get("name")] = (x - dx / 2.0, x + dx / 2.0, y - dy / 2.0, y + dy / 2.0)

    def test_slim_48_param_budget_and_sim2real_alignment(self):
        self.assertEqual(SlimConfig.field_count(), 48)
        self.assertEqual(self.pipe_cfg["LSTE_KERNEL"], "slim")
        self.assertEqual(self.pipe_cfg["WORLD"], "worlds/sim2real/real_world_v2.world")
        self.assertEqual(self.slim_cfg.task_id, "real_lab")
        self.assertEqual(self.slim_cfg.task_json, "model/Data_exchange/vlm_prompt/lab/real_lab.json")
        self.assertTrue((ROOT / self.slim_cfg.task_json).is_file())
        self.assertEqual(self.slim_cfg.wedetect_runtime, self.pipe_cfg["WDETECT_RUNTIME"])

        # Physical sim2real hyperparameters aligned across slim_defaults.yaml & TEB/costmap launches
        self.assertAlmostEqual(self.slim_cfg.robot_radius, 0.25)
        self.assertAlmostEqual(self.slim_cfg.min_obstacle_dist, 0.10)
        self.assertAlmostEqual(self.slim_cfg.planning_clearance, 0.45)
        self.assertAlmostEqual(self.slim_cfg.max_linear_speed, 0.50)
        self.assertAlmostEqual(self.slim_cfg.max_angular_speed, 0.80)
        self.assertAlmostEqual(self.slim_cfg.brake_decel, 0.60)
        self.assertAlmostEqual(self.slim_cfg.brake_min_gap, 0.30)
        self.assertAlmostEqual(self.slim_cfg.xy_goal_tolerance, 0.35)
        self.assertAlmostEqual(self.slim_cfg.pos_logistic_mid, 0.30)
        self.assertAlmostEqual(self.slim_cfg.prefetch_lookahead_m, 1.15)

        teb_launch = ElementTree.parse(ROOT / "src/lste_topo_access/launch/teb_navigation.launch")
        args = {a.get("name"): a.get("default") for a in teb_launch.findall("./arg")}
        self.assertEqual(float(args["max_linear_speed"]), self.slim_cfg.max_linear_speed)
        self.assertEqual(float(args["teb_xy_goal_tolerance"]), self.slim_cfg.xy_goal_tolerance)
        self.assertEqual(args["start_bridge_and_supervisor"], "true")
        mb_params = {
            p.get("name"): p.get("value")
            for p in teb_launch.findall('./node[@name="move_base"]/param')
        }
        self.assertEqual(float(mb_params["global_costmap/robot_radius"]), self.slim_cfg.robot_radius)
        self.assertEqual(float(mb_params["local_costmap/robot_radius"]), self.slim_cfg.robot_radius)
        self.assertEqual(float(mb_params["TebLocalPlannerROS/footprint_model/radius"]), self.slim_cfg.robot_radius)
        self.assertEqual(float(mb_params["TebLocalPlannerROS/min_obstacle_dist"]), self.slim_cfg.min_obstacle_dist)
        self.assertEqual(float(mb_params["TebLocalPlannerROS/max_vel_theta"]), self.slim_cfg.max_angular_speed)

    def test_spawn_corridor_clearance_and_gmapping_bounds(self):
        low = self.bounds["wall_01_corr_south_w"]
        high = self.bounds["wall_15_cy_left_s_a"]
        x, y = self.pipe_cfg["PRO3_SPAWN_X"], self.pipe_cfg["PRO3_SPAWN_Y"]
        self.assertAlmostEqual((x, y), (15.30, 8.93))
        self.assertAlmostEqual(high[2] - low[3], 1.79)
        self.assertGreater(y - low[3], self.slim_cfg.planning_clearance)
        for name in ("spawn_pro3", "lab_with_pro3"):
            launch = ElementTree.parse(ROOT / "src/lste_core/launch" / f"{name}.launch")
            for dim in ("x", "y", "z", "yaw"):
                val = launch.find(f'./arg[@name="{dim}"]').get("default")
                self.assertEqual(float(val), self.pipe_cfg["PRO3_SPAWN_" + dim.upper()])

        slam_launch = ElementTree.parse(ROOT / "src/lste_topo_access/launch/online_slam_frontier.launch")
        limits = {
            a.get("name"): float(a.get("default"))
            for a in slam_launch.findall("./arg")
            if a.get("name") in ("map_xmin", "map_xmax", "map_ymin", "map_ymax")
        }
        for xmin, xmax, ymin, ymax in self.bounds.values():
            self.assertLess(limits["map_xmin"], xmin)
            self.assertGreater(limits["map_xmax"], xmax)
            self.assertLess(limits["map_ymin"], ymin)
            self.assertGreater(limits["map_ymax"], ymax)

    def test_real_lab_semantic_scoring_calibration(self):
        raw = json.loads((ROOT / self.slim_cfg.task_json).read_text(encoding="utf-8"))
        tp = raw["task_parsed"]
        sem = TaskSemantics.from_fields(
            "real_lab",
            tp["target"]["name"],
            tp["target"]["attributes"],
            tp["obj_related"]["key_objects"],
            tp["env"]["related_structures"],
            tp["obj_related"]["negative_clues"],
            tp["target_ctx"]["left"],
            tp["target_ctx"]["right"],
        )
        self.assertEqual(len(sem.room_terms), 9)
        s_office = compute_semantic_score(Counter({"desk": 2, "chair": 2, "monitor": 1}), sem, self.slim_cfg)
        s_e3 = compute_semantic_score(
            Counter({"conference table": 2, "chair": 2, "monitor": 1, "table lamp": 1, "plant": 1}),
            sem,
            self.slim_cfg,
        )
        s_warehouse = compute_semantic_score(Counter({"cardboard box": 2, "ladder": 1}), sem, self.slim_cfg)
        self.assertGreater(s_office, 0.50)
        self.assertGreater(s_e3, s_office + 0.30)
        self.assertLess(s_warehouse, -0.35)

    def test_slim_safety_mux_sim2real_kinematics(self):
        mux = SafetyMuxCore(self.slim_cfg)
        intent = MotionIntent(seq_id=1, phase="EXPLORE", robot_yaw=0.0, route_initial_yaw=0.0)
        # Open south corridor keeps 0.50 m/s ceiling (ramped via smoothing)
        lin = 0.0
        for t in range(10):
            lin, ang, _ = mux.filter_velocity(0.60, 0.0, intent, fwd_clearance_m=5.0, all_clearance_m=0.895, now=float(t) * 0.05)
        self.assertAlmostEqual(lin, 0.50)
        # Hard kinematic zero stop at sim2real brake_min_gap = 0.30 m
        lin_stop, _, reason = mux.filter_velocity(0.50, 0.0, intent, fwd_clearance_m=0.29, all_clearance_m=0.29, now=1.0)
        self.assertEqual(lin_stop, 0.0)
        self.assertEqual(reason, "kinematic_brake")

    def test_slim_lifecycle_command_rendering(self):
        script = r"""
            WS="$PWD"
            export LSTE_WS="$WS"
            eval "$(bash scripts/config/load_pipeline_config.sh)"
            _resolve() { printf '%s/%s' "$WS" "$1"; }
            source scripts/lifecycle/nodes/config/mission.sh
            DETECTOR_ROS_NODE=/lste_det_node
            source scripts/lifecycle/nodes/config/exploration.sh
            source scripts/lifecycle/nodes/config/controllers.sh
            source scripts/lifecycle/nodes/session.sh
            source scripts/lifecycle/nodes/windows/exploration.sh
            source scripts/lifecycle/nodes/windows/teb_navigation.sh
            echo "KERNEL=$LSTE_KERNEL"
            LEGACY_GP_FRONTIER_ENABLED=false
            WAIT_ROSCORE="true"
            tmux_new_window() { printf 'WIN:%s:%s
' "$3" "$4"; }
            start_exploration_windows
            start_teb_navigation_windows
        """
        env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"]}
        out = subprocess.check_output(["bash", "-eu", "-c", script], cwd=ROOT, env=env, text=True)
        self.assertIn("KERNEL=slim", out)
        self.assertIn("start_frontier:=false", out)
        self.assertIn("WIN:slim_nav:", out)
        self.assertIn("lste_slim_navigator.py", out)
        self.assertIn("start_bridge_and_supervisor:=false", out)
        self.assertIn("WIN:slim_mux:", out)
        self.assertIn("lste_slim_safety_mux.py", out)
        self.assertIn("_kernel:=slim", out)


if __name__ == "__main__":
    unittest.main()
