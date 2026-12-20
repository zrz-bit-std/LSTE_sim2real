"""Sim2real geometry and parameter checks for the LSTE newgen port."""

import math
import os
from pathlib import Path
import subprocess
import unittest
from xml.etree import ElementTree

import yaml

from lste_cmd_vel_visual_align import SmoothSpeedGovernor, compute_swept_scan_metrics


ROOT = Path(__file__).resolve().parents[3]


class RealWorldProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load((ROOT / 'scripts/config/pipeline_defaults.yaml').read_text())
        cls.world = ElementTree.parse(ROOT / cls.cfg['WORLD'])
        cls.bounds = {}
        for link in cls.world.findall('./world/model[@name="real_world_v2"]/link'):
            x, y, _, _, _, yaw = map(float, link.findtext('pose').split())
            dx, dy, _ = map(float, link.findtext('collision/geometry/box/size').split())
            if yaw != 0:
                raise ValueError("Test expects axis-aligned wall boxes")
            cls.bounds[link.get('name')] = x-dx/2, x+dx/2, y-dy/2, y+dy/2

    def test_scene_and_spawn(self):
        self.assertEqual(self.cfg['WORLD'], 'worlds/sim2real/real_world_v2.world')
        self.assertEqual(self.cfg['TASK_ID'], 'real_lab')
        self.assertTrue((ROOT / self.cfg['TASK_JSON']).is_file())
        self.assertEqual(self.cfg['GLOBAL_FRONTIER_METHOD'], 'gp_branch_tree')
        self.assertEqual(self.cfg['TEB_EXECUTION_ARCHITECTURE'], 'persistent_stream')
        self.assertEqual(self.cfg['PRO3_SPAWN_YAW'], 0)
        low = self.bounds['wall_01_corr_south_w']
        high = self.bounds['wall_15_cy_left_s_a']
        x, y = self.cfg['PRO3_SPAWN_X'], self.cfg['PRO3_SPAWN_Y']
        for wall in (low, high):
            self.assertLess(wall[0], x)
            self.assertGreater(wall[1], x)
        self.assertAlmostEqual(high[2] - low[3], 1.79)
        self.assertAlmostEqual(y - low[3], high[2] - y)
        self.assertGreater(y - low[3], self.cfg['GLOBAL_FRONTIER_CLEARANCE'])
        for name in ('spawn_pro3', 'lab_with_pro3'):
            launch = ElementTree.parse(ROOT / 'src/lste_core/launch' / (name + '.launch'))
            for dim in ('x', 'y', 'z', 'yaw'):
                value = launch.find('./arg[@name="%s"]' % dim).get('default')
                self.assertEqual(float(value), self.cfg['PRO3_SPAWN_' + dim.upper()])

    def test_initial_map_in_odom_frame_contains_all_wall_boxes(self):
        # map <- odom is identity on the first real_world_v2 scan.
        launch = ElementTree.parse(ROOT / 'src/lste_topo_access/launch/online_slam_frontier.launch')
        limits = {arg.get('name'): float(arg.get('default')) for arg in launch.findall('./arg')
                  if arg.get('name') in ('map_xmin', 'map_xmax', 'map_ymin', 'map_ymax')}
        for xmin, xmax, ymin, ymax in self.bounds.values():
            self.assertLess(limits['map_xmin'], xmin)
            self.assertGreater(limits['map_xmax'], xmax)
            self.assertLess(limits['map_ymin'], ymin)
            self.assertGreater(limits['map_ymax'], ymax)

    def test_corridor_braking_and_blind_opening(self):
        # Parallel walls at the actual half-width, sampled in the laser frame.
        half = (self.bounds['wall_15_cy_left_s_a'][2] - self.bounds['wall_01_corr_south_w'][3])/2
        inc = math.pi / 180
        ranges = [min(12., half/max(1e-8, abs(math.sin(i * inc)))) for i in range(-180, 180)]
        scan = compute_swept_scan_metrics(ranges, -math.pi, inc)
        self.assertGreater(scan['corridor_straight'], 5.)
        cfg = self.cfg

        def cap(left, right, opening, fwd=6., turn=0.):
            return SmoothSpeedGovernor().evaluate(
                0., 0, cfg['MUX_GOVERNOR_MAX_SPEED'], cfg['MUX_SUS_MAX_SPEED'],
                cfg['MUX_LOCKED_MAX_SPEED'], fwd, left, right, opening, angular_z=turn)

        self.assertEqual(cap(scan['left_min'], scan['right_min'], scan['side_max'])[0], 0.50)
        self.assertEqual(cap(0.50, 1.29, 1.30)[0], 0.36)
        self.assertEqual(cap(0.90, 3.0, 3.0, fwd=1.6)[0], cfg['MUX_JUNCTION_MAX_SPEED'])
        self.assertEqual(cap(2.0, 2.0, 2.0, turn=0.8)[0], 0.33)
        ranges[180] = 0.40
        near = compute_swept_scan_metrics(ranges, -math.pi, inc)
        self.assertAlmostEqual(near['corridor_straight'], 0.40)

    def test_switches_and_ros_arguments(self):
        script = r'''
            WS="$PWD"
            export LSTE_WS="$WS"
            eval "$(bash scripts/config/load_pipeline_config.sh)"
            _resolve() { printf '%s/%s' "$WS" "$1"; }
            source scripts/lifecycle/nodes/config/mission.sh
            source scripts/lifecycle/nodes/config/exploration.sh
            source scripts/lifecycle/nodes/config/controllers.sh
            source scripts/lifecycle/nodes/session.sh
            source scripts/lifecycle/nodes/windows/exploration.sh
            echo "$LSTE_NEWGEN_EXPORTS"
            LEGACY_GP_FRONTIER_ENABLED=false
            tmux_new_window() { printf '%s\n' "$4"; }
            start_exploration_windows
        '''
        env = {'PATH': os.environ['PATH'], 'HOME': os.environ['HOME']}
        def render(**overrides):
            return subprocess.check_output(['bash', '-eu', '-c', script], cwd=ROOT,
                                           env=dict(env, **overrides), text=True)
        cmd = render()
        switches = {k: v for k, v in self.cfg.items() if k.startswith('LSTE_NEWGEN_')}
        self.assertEqual(len(switches), 15)
        for key, value in switches.items():
            self.assertIn(key + '=' + str(value), cmd.split())
            self.assertEqual(value, int(key not in ('LSTE_NEWGEN_A1_PHASES', 'LSTE_NEWGEN_A6_FIND_ONLY')))
        for arg in ('clearance:=0.45', 'room_view_min_depth:=-0.15', 'teb_xy_goal_tolerance:=0.35',
                    'heading_semantic_override_min_margin:=0.2', 'room_view_settle_seconds:=0.65',
                    'portal_auth_early_commit_min_score:=0.16', 'exploration_method:=gp_branch_tree'):
            self.assertIn(arg, cmd.split())
        self.assertIn('LSTE_NEWGEN_B1_DISPATCH=0', render(LSTE_NEWGEN_B1_DISPATCH='off').split())
