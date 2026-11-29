"""Actual corridor geometry and final DDS stop behavior, without a robot."""
import ast
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest

import numpy as np
import yaml

GO2 = Path(__file__).resolve().parents[1] / 'original_go2/go2_3d'
sys.path.insert(0, str(GO2))
sys.path.insert(0, str(GO2.parent / 'patches/dds'))
from corridor_boundary import BoundaryGrid, PADDED_FOOTPRINT
from corridor_motion_guard import MotionCorridorGuard, bounded_command, load_footprint
from bridge_logic import CommandGate


def road(offset=(0., 0.)):
    # A measured 1 m wide strip, ten metres long, surrounded by forbidden cells.
    allowed = np.zeros((40, 240), dtype=bool)
    allowed[10:30, 20:220] = True
    return BoundaryGrid(allowed, .05, np.asarray(offset) + [-1., -1.])


def guard(grid):
    result = MotionCorridorGuard(PADDED_FOOTPRINT)
    result.grid = grid
    result.accept_info(NS(type=0, base=0., multiplier=1.,
                          filter_mask_topic='/navigation/corridor_mask'))
    return result


class CorridorCommands(unittest.TestCase):
    def test_two_maps_forward_and_turn_leave_boundary(self):
        for name, offset in [('yard', (0., 0.)), ('orchard', (200., -80.))]:
            with self.subTest(map=name):
                tested = guard(road(offset))
                x, y = np.array(offset) + [3., 0.]
                self.assertTrue(tested.check((x, y, 0.), (.3, 0., 0.), .08))
                self.assertFalse(tested.check((x, y + .1, 0.), (0., 0., 1.2), .08))
                self.assertEqual(tested.reason, 'corridor_predicted_boundary')
                self.assertFalse(tested.check((x, y + .35, 0.), (.3, 0., 0.), .08))
                self.assertEqual(tested.reason, 'corridor_current_footprint_outside')

    def test_forbidden_island_inside_footprint_and_map_exterior(self):
        grid = road()
        grid.allowed[20, 80] = False  # x=3, y=0; all footprint corners remain allowed.
        tested = guard(grid)
        self.assertFalse(tested.check((3., 0., 0.), (.3, 0., 0.), .01))
        self.assertFalse(tested.check((30., 0., 0.), (.3, 0., 0.), .01))

    def test_endcap_and_command_sweep(self):
        tested = guard(road())
        self.assertTrue(tested.check((.41, 0., 0.), (.3, 0., 0.), .01))
        self.assertTrue(tested.check((9.3, 0., 0.), (.3, 0., 0.), .01))
        self.assertFalse(tested.check((9.5, 0., 0.), (.3, 0., 0.), .01))
        self.assertEqual(tested.reason, 'corridor_predicted_boundary')

    def test_mask_info_and_fresh_pose_required_but_zero_always_allowed(self):
        tested = MotionCorridorGuard(PADDED_FOOTPRINT)
        self.assertTrue(tested.check(None, (0., 0., 0.), float('inf')))
        self.assertFalse(tested.check((3., 0., 0.), (.3, 0., 0.), .01))
        tested.grid = road()
        self.assertFalse(tested.check((3., 0., 0.), (.3, 0., 0.), .01))
        tested.accept_info(NS(type=0, base=0., multiplier=1., filter_mask_topic=tested.MASK_TOPIC))
        for age in (.601, -.11, float('nan')):
            self.assertFalse(tested.check((3., 0., 0.), (.3, 0., 0.), age))
        for age in (.31, .40, .60):
            self.assertTrue(tested.check((3., 0., 0.), (.3, 0., 0.), age))
        self.assertTrue(tested.check((3., 0., 0.), (.3, 0., 0.), .01))
        tested.accept_info(NS(type=1, base=0., multiplier=1., filter_mask_topic=tested.MASK_TOPIC))
        self.assertFalse(tested.check((3., 0., 0.), (.3, 0., 0.), .01))

    def test_actual_padded_footprint_configuration_and_no_speed_boost(self):
        data = {}
        for key in ('global_costmap', 'local_costmap'):
            data[key] = {key: {'ros__parameters': {
                'footprint': '[[-.4,-.22],[-.4,.22],[.4,.22],[.4,-.22]]',
                'footprint_padding': .01}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'nav2.yaml'
            path.write_text(yaml.safe_dump(data))
            np.testing.assert_allclose(load_footprint(path), PADDED_FOOTPRINT)
            data['local_costmap']['local_costmap']['ros__parameters']['footprint_padding'] = .02
            path.write_text(yaml.safe_dump(data))
            with self.assertRaises(ValueError):
                load_footprint(path)
        self.assertEqual(bounded_command((.03, 0., .02), .3, 1.2), (.03, 0., .02))
        x, y, w = bounded_command((1., 1., 3.), .3, 1.2)
        self.assertAlmostEqual(math.hypot(x, y), .3)
        self.assertEqual(w, 1.2)


class DDSBoundaryGate(unittest.TestCase):
    def node(self):
        # Compile the production class with only its ROS base replaced. The
        # tested callbacks are unchanged; initialization does not need DDS.
        source = ast.parse((GO2 / 'control_bridge.py').read_text())
        cls = next(node for node in source.body if isinstance(node, ast.ClassDef)
                   and node.name == 'LocalizedBridge')
        class Base:
            def on_cmd(self, message):
                self.gate.receive(message.linear.x, message.linear.y, message.angular.z, time.monotonic())
            def control_tick(self):
                action, _ = self.gate.poll(time.monotonic(), True)
                if action == 'stop':
                    self.send_stop()
        namespace = {'Go2EduBridge': Base, 'time': time, 'math': math}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), 'control_bridge.py', 'exec'), namespace)
        obj = namespace['LocalizedBridge'].__new__(namespace['LocalizedBridge'])
        obj.gate = CommandGate(max_linear=.3, max_yaw=1.2)
        obj.gate.set_enabled(True)
        obj.gate.receive(.3, 0., 0., time.monotonic())
        obj.gate.poll(time.monotonic(), True)
        obj.motion_allowed = obj.localization_valid = True
        obj.localization_received = obj.odom_received = obj.cloud_received = time.monotonic()
        obj.cmd_received = obj.cmd_nonzero = obj.cmd_gate_accepted = 0
        obj.cmd_dropped = {'corridor_boundary': 0}
        obj.corridor_command_allowed = lambda command: False
        obj.stops = []
        obj.send_stop = lambda: obj.stops.append('stop')
        return obj

    def test_rejected_command_clears_previous_velocity_and_stops(self):
        node = self.node()
        node.on_cmd(NS(linear=NS(x=.3, y=0.), angular=NS(z=0.)))
        self.assertEqual(node.stops, ['stop'])
        self.assertIsNone(node.gate.command)
        self.assertEqual(node.cmd_dropped['corridor_boundary'], 1)

    def test_tick_rechecks_old_command_after_pose_or_mask_changes(self):
        node = self.node()
        node.control_tick()
        self.assertEqual(node.stops, ['stop'])
        self.assertIsNone(node.gate.command)
        node.control_tick()
        self.assertEqual(node.stops, ['stop'])


if __name__ == '__main__':
    unittest.main()
