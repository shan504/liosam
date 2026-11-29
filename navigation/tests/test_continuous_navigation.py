"""Real gate/swept geometry regressions; no ROS scheduling or robot claims."""
import ast
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GO2 = ROOT / 'original_go2/go2_3d'
sys.path[:0] = [str(GO2), str(GO2.parent / 'patches/dds')]
from bridge_logic import CommandGate
from corridor_boundary import BoundaryGrid, PADDED_FOOTPRINT, polygon_cells
from corridor_motion_guard import MotionCorridorGuard, bounded_command


def make_guard(grid):
    guard = MotionCorridorGuard(PADDED_FOOTPRINT)
    guard.grid = grid
    guard.accept_info(NS(type=0, base=0., multiplier=1.,
                         filter_mask_topic=guard.MASK_TOPIC))
    return guard


class ExactGrid(BoundaryGrid):
    """Original positive-area polygon query, bypassing both new box proofs."""
    def box_allowed(self, lower, upper):
        return False

    def footprint_allowed(self, x, y, yaw, footprint=None):
        local = PADDED_FOOTPRINT if footprint is None else footprint
        c, s = math.cos(yaw), math.sin(yaw)
        polygon = local @ np.array([[c, s], [-s, c]]) + [x, y]
        relative = (polygon-self.origin)/self.resolution
        if ((relative.min(axis=0) < -1e-8).any() or
                (relative.max(axis=0) > [self.width+1e-8, self.height+1e-8]).any()):
            return False
        cells = polygon_cells(polygon, self.resolution, self.origin)
        if (not len(cells) or (cells < 0).any() or
                (cells[:, 0] >= self.width).any() or (cells[:, 1] >= self.height).any()):
            return False
        return bool(self.allowed[cells[:, 1], cells[:, 0]].all())


class GeometryEquivalence(unittest.TestCase):
    def test_optimized_and_exact_sweeps_agree_on_two_maps_and_boundary_islands(self):
        rng = np.random.default_rng(2930)
        for origin, corner in [((-2., -2.), False), ((23., -81.), True)]:
            allowed = np.ones((100, 140), dtype=bool)
            allowed[:10] = allowed[-10:] = False
            allowed[:, :10] = allowed[:, -10:] = False
            allowed[45:49, 65:69] = False  # Interior forbidden island.
            if corner:
                allowed[55:, 75:] = False
            quick = make_guard(BoundaryGrid(allowed.copy(), .05, origin))
            exact = make_guard(ExactGrid(allowed.copy(), .05, origin))
            for _ in range(250):
                xy = np.asarray(origin) + rng.uniform([.3, .3], [6.7, 4.7])
                pose = (*xy, rng.uniform(-math.pi, math.pi))
                command = (rng.uniform(0., .4), 0., rng.uniform(-1.2, 1.2))
                self.assertEqual(quick.check(pose, command, .03),
                                 exact.check(pose, command, .03), (origin, pose, command))
            # New mask contents must invalidate any earlier road-centre proof.
            quick.grid.allowed[:] = True
            self.assertTrue(quick.check((*np.asarray(origin)+[3., 2.], 0.), (.4, 0., 0.), .03))
            quick.grid.allowed[40, 60] = False
            self.assertFalse(quick.check((*np.asarray(origin)+[3., 2.], 0.), (.4, 0., 0.), .03))

    def test_open_road_fast_path_still_requires_fresh_real_pose(self):
        grid = BoundaryGrid(np.ones((100, 140), dtype=bool), .05, (-2., -2.))
        guard = make_guard(grid)
        with patch.object(grid, 'footprint_allowed', side_effect=AssertionError('unneeded raster')):
            self.assertTrue(guard.check((1., 0., 0.), (.4, 0., .08), .03))
            self.assertFalse(guard.check((1., 0., 0.), (.4, 0., .08), .601))
            self.assertEqual(guard.reason, 'corridor_pose_stale')


def bridge_class():
    # Execute unchanged production command/timer methods with ROS I/O replaced.
    base = next(n for n in ast.parse((GO2.parent/'patches/dds/go2_edu_dds_bridge.py').read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == 'Go2EduBridge')
    base.bases = []
    base.body = [n for n in base.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('on_cmd', 'control_tick')]
    cls = next(n for n in ast.parse((GO2/'control_bridge.py').read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'LocalizedBridge')
    ns = dict(time=time, math=math, bounded_command=bounded_command)
    exec(compile(ast.Module(body=[base, cls], type_ignores=[]), 'production_bridge', 'exec'), ns)
    return ns['LocalizedBridge']


class ContinuousCommandGate(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.pose_age = .03
        cls = bridge_class()
        n = self.node = cls.__new__(cls)
        n.gate = CommandGate(max_linear=.4, max_yaw=1.2)
        n.gate.set_enabled(True)
        n.motion_allowed = n.localization_valid = True
        n.localization_received = n.odom_received = n.cloud_received = self.now
        n.cmd_received = n.cmd_nonzero = n.cmd_gate_accepted = 0
        n.cmd_dropped = dict.fromkeys(('motion_not_allowed', 'motion_disabled',
            'localization_invalid_or_stale', 'odometry_or_cloud_stale', 'corridor_boundary', 'nonfinite'), 0)
        n.last_raw_cmd = n.last_control_tick = None
        n.control_tick_gap = n.max_control_tick_gap = 0.
        n.corridor_check_s = n.max_corridor_check_s = 0.
        n.corridor_pose_age_s = None
        n.corridor = make_guard(BoundaryGrid(np.ones((160, 160), dtype=bool), .05, (-4., -4.)))
        n.corridor_latest = None
        n.corridor_tf_errors = (LookupError,)
        n.get_clock = lambda: NS(now=lambda: NS(nanoseconds=round(self.now*1e9)))
        self.stamps = []
        def transform(*args):
            stamp = round((self.now-self.pose_age)*1e9)
            self.stamps.append(stamp)
            sec, nanosec = divmod(stamp, 10**9)
            return NS(header=NS(stamp=NS(sec=sec, nanosec=nanosec)), transform=NS(
                translation=NS(x=0., y=0., z=0.), rotation=NS(x=0., y=0., z=0., w=1.)))
        n.corridor_tf = NS(lookup_transform=transform)
        self.sent = []
        n.send_move = lambda command: self.sent.append(('move', command))
        n.send_stop = lambda: self.sent.append(('stop', None))
        p = patch('time.monotonic', side_effect=lambda: self.now)
        p.start()
        self.addCleanup(p.stop)

    def cmd(self, x=.4):
        self.node.on_cmd(NS(linear=NS(x=x, y=0.), angular=NS(z=0.)))

    def inputs(self):
        self.node.localization_received = self.now
        self.node.odom_received = self.node.cloud_received = self.now-.03

    def test_ten_hz_commands_continue_at_twenty_hz_without_new_match_callbacks(self):
        for tick in range(120):
            self.now = 100.+tick*.05
            if tick % 2 == 0:
                self.inputs()
                self.cmd()
            self.node.control_tick()
        self.assertEqual(self.sent, [('move', (.4, 0., 0.))]*120)
        self.assertEqual(self.node.cmd_received, 60)
        self.assertAlmostEqual(self.node.max_control_tick_gap, .05)
        self.assertAlmostEqual(self.node.corridor_pose_age_s, .03)
        self.assertEqual(self.stamps[-1], round((self.now-.03)*1e9))

    def test_stale_tf_stops_and_requires_a_new_command_after_recovery(self):
        self.cmd()
        self.node.control_tick()
        self.now += .05
        self.inputs()
        self.pose_age = .7
        self.node.control_tick()
        self.assertEqual(self.sent[-1], ('stop', None))
        self.assertIsNone(self.node.gate.command)
        self.assertEqual(self.node.corridor.reason, 'corridor_pose_stale')
        self.pose_age = .03
        self.node.control_tick()
        self.assertEqual(len(self.sent), 2)
        self.cmd(.02)
        self.node.control_tick()
        self.assertEqual(self.sent[-1], ('move', (.02, 0., 0.)))

    def test_boundary_localization_command_timeout_and_zero_remain_effective(self):
        for failure in ('boundary', 'localization', 'heartbeat', 'sensor', 'command'):
            with self.subTest(failure=failure):
                self.node.corridor.grid.allowed[:] = True
                self.node.localization_valid = True
                self.inputs()
                self.cmd()
                self.node.control_tick()
                if failure == 'boundary': self.node.corridor.grid.allowed[80, 80] = False
                if failure == 'localization': self.node.localization_valid = False
                if failure == 'heartbeat': self.node.localization_received -= .6
                if failure == 'sensor': self.node.cloud_received -= 1.1
                if failure == 'command': self.node.gate.received_at -= .6
                self.node.control_tick()
                self.assertEqual(self.sent[-1], ('stop', None))
                self.assertIsNone(self.node.gate.command)
        self.inputs()
        self.node.localization_valid = True
        self.cmd(0.)
        self.node.control_tick()
        self.assertEqual(self.sent[-1], ('move', (0., 0., 0.)))


if __name__ == '__main__':
    unittest.main()
