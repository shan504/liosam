"""Actual corridor geometry and final DDS stop behavior, without a robot."""
import ast
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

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
    def test_rejection_geometry_survives_next_success_on_two_maps(self):
        for offset in ((0., 0.), (200., -80.)):
            with self.subTest(origin=offset):
                tested = guard(road(offset))
                x, y = np.asarray(offset) + [3., .35]
                self.assertFalse(tested.check((x, y, 0.), (.3, 0., 0.), .08))
                detail = tested.diagnostics()['last_rejection']
                self.assertEqual(detail['reason'], 'corridor_current_footprint_outside')
                self.assertEqual(detail['pose'], [x, y, 0.])
                self.assertEqual(detail['command'], [.3, 0., 0.])
                self.assertEqual(detail['sample_time_s'], 0.)
                self.assertEqual(detail['pose_age_s'], .08)
                self.assertGreater(detail['outside_cells'], 4)
                self.assertEqual(detail['outside_map_cells'], 0)
                self.assertEqual(len(detail['outside_cell_examples']), 4)
                for cell, xy in zip(detail['outside_cell_examples'], detail['outside_xy_examples']):
                    self.assertFalse(tested.grid.allowed[cell[1], cell[0]])
                    np.testing.assert_allclose(xy, tested.grid.origin+(np.array(cell)+.5)*.05)
                # A subsequent accepted command changes current status only;
                # it cannot erase evidence of the just-observed StopMove cause.
                self.assertTrue(tested.check((x, offset[1], 0.), (.3, 0., 0.), .05))
                self.assertEqual(tested.reason, 'corridor_command_inside')
                saved = tested.diagnostics(tested.last_rejection_time+2.)
                self.assertEqual(saved['last_rejection'], detail)
                self.assertEqual(saved['last_rejection_age_s'], 2.)
                self.assertEqual(saved['rejected_checks_by_reason'],
                                 {'corridor_current_footprint_outside': 1})

    def test_predicted_boundary_and_stale_tf_have_distinct_bounded_evidence(self):
        tested = guard(road())
        self.assertFalse(tested.check((9.5, 0., 0.), (.3, 0., 0.), .02))
        detail = tested.diagnostics()['last_rejection']
        self.assertEqual(detail['reason'], 'corridor_predicted_boundary')
        self.assertGreater(detail['sample_time_s'], 0.)
        self.assertLess(detail['sample_time_s'], tested.horizon)
        self.assertGreater(detail['sample_pose'][0], detail['pose'][0])
        self.assertGreater(detail['outside_cells'], 0)
        # Even continuous rejections retain one small sample, not an expanding
        # per-command history. Stale TF is never misreported as a geometric hit.
        for _ in range(100):
            self.assertFalse(tested.check((3., 0., 0.), (.3, 0., 0.), .7))
        status = tested.diagnostics()
        self.assertEqual(status['rejected_checks_by_reason'],
                         {'corridor_predicted_boundary': 1, 'corridor_pose_stale': 100})
        self.assertNotIn('outside_cells', status['last_rejection'])
        self.assertEqual(status['last_rejection']['pose_age_s'], .7)
        self.assertLess(len(json.dumps(status, allow_nan=False)), 1500)
        self.assertFalse(tested.check(None, (float('nan'), 0., 0.), float('inf')))
        detail = tested.diagnostics()['last_rejection']
        self.assertEqual(detail['command'], [None, 0., 0.])
        self.assertIsNone(detail['pose_age_s'])
        json.dumps(tested.diagnostics(), allow_nan=False)

    def test_failed_diagnostic_never_prevents_motion_rejection(self):
        tested = guard(road())
        with patch('corridor_motion_guard.polygon_cells', side_effect=ValueError('bad geometry')):
            self.assertFalse(tested.check((30., 0., 0.), (.3, 0., 0.), .02))
        detail = tested.diagnostics()['last_rejection']
        self.assertEqual(detail['reason'], 'corridor_current_footprint_outside')
        self.assertEqual(detail['geometry_diagnostic_error'], 'ValueError')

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
        namespace = {'Go2EduBridge': Base, 'time': time, 'math': math,
                     'json': json, 'String': NS}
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
        obj.last_control_tick = None
        obj.control_tick_gap = obj.max_control_tick_gap = 0.
        obj.corridor_check_s = obj.max_corridor_check_s = 0.
        obj.corridor_pose_age_s = None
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

    def test_status_contains_persistent_rejection_before_verbose_sensor_details(self):
        node = self.node()
        node.corridor = guard(road())
        self.assertFalse(node.corridor.check((3., .35, 0.), (.3, 0., 0.), .08))
        self.assertTrue(node.corridor.check((3., 0., 0.), (.3, 0., 0.), .05))
        node.localization_state_received = time.monotonic()
        node.localization_state = 'tracking valid=True'
        node.move_requests = node.nonzero_move_requests = node.stop_requests = 0
        node.last_raw_cmd = node.last_move = node.last_response = None
        node.clock_map = NS(status=lambda: {})
        node.sensor_timing = {}
        node.corridor_tf_errors = (LookupError,)
        node.corridor_latest = None
        def no_tf(*args):
            raise LookupError()
        node.corridor_tf = NS(lookup_transform=no_tf)
        samples = []
        node.motion_status = NS(publish=lambda msg: samples.append(msg.data))
        node.publish_motion_status()
        text = samples[0]
        self.assertIn('corridor=corridor_command_inside', text)
        self.assertLess(text.index('corridor_diagnostics='), text.index('sensor_clock='))
        detail, _ = json.JSONDecoder().raw_decode(text.split('corridor_diagnostics=', 1)[1])
        self.assertEqual(detail['last_rejection']['reason'], 'corridor_current_footprint_outside')
        self.assertGreater(detail['last_rejection']['outside_cells'], 0)


if __name__ == '__main__':
    unittest.main()
