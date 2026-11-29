import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as S
import unittest

import numpy as np

NAV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NAV))
from nav_sensors import body_scan
from sensor_geometry import filter_lidar_self, lidar_xyz, sector_counts
from driver_geometry import validate_driver_config, read_contract, archive_contract
from check_returns import POINT
from native_cloud import place, interpolate
from dense_map import transform


def records(xyz):
    out = np.zeros(len(xyz), dtype=POINT)
    for index, name in enumerate(('x', 'y', 'z')):
        out[name] = np.asarray(xyz)[:, index]
    out['reflectivity'] = np.arange(len(xyz)) + 1
    out['offset_time'] = np.arange(len(xyz)) * 1000
    return out


class SensorSelfAndDirection(unittest.TestCase):
    def test_sensor_cube_inclusive_boundaries_preserves_records(self):
        points = records([[0., 0., .25], [.30, -.30, .30],
                          [.3001, 0., 0.], [0., -.3001, 0.], [0., 0., .3001],
                          [-2., .4, .8], [2., -.4, .8], [np.nan, 0., 0.]])
        before = points.tobytes()
        out, rejected = filter_lidar_self(points)
        self.assertEqual(rejected, 2)
        self.assertEqual(out.tobytes(), points[[2, 3, 4, 5, 6]].tobytes())
        self.assertEqual(before, points.tobytes())
        self.assertEqual(filter_lidar_self(records([[.1, .1, .1]]))[0].shape, (0,))

    def test_cube_is_about_tilted_sensor_not_body_or_map_origin(self):
        mount = np.array([.215, 0., .25, 0., math.sin(math.pi/12), 0., math.cos(math.pi/12)])
        for origin in ([0., 0., .33, 0., 0., 0., 1.],
                       [120., -40., 2.3, 0., 0., math.sin(1.1/2), math.cos(1.1/2)]):
            with self.subTest(origin=origin):
                raw = records([[.25, -.2, .25], [-.31, 0., .31], [2., 0., .5], [-2., 0., .5]])
                selected, _ = filter_lidar_self(raw)
                start = 3_000_000_000
                samples = [(start, np.asarray(origin)), (start+100_000_000, np.asarray(origin))]
                world, _ = place(start, selected, samples, mount, .12, 40.)
                body = body_scan(world, np.asarray(origin))
                expected = np.column_stack([lidar_xyz(selected), selected['reflectivity']])
                expected = transform(expected, mount)
                np.testing.assert_allclose(body, expected, atol=1e-5)
                self.assertNotIn(1., body[:, 3])
                self.assertIn(2., body[:, 3])

    def test_real_publisher_keeps_front_rear_during_motion_and_filters_cover_first(self):
        tree = ast.parse((NAV/'nav_sensors.py').read_text())
        function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'publish_scan')
        import nav_sensors
        namespace = dict(vars(nav_sensors), args=S(go2_cloud=True),
                         Time=lambda **kw: S(**kw))
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'nav_sensors.py', 'exec'), namespace)
        start, duration = 5_000_000_000, 100_000_000
        mount = np.array([.215, 0., .25, 0., math.sin(math.pi/12), 0., math.cos(math.pi/12)])
        namespace['mount'] = mount
        for name, x, y, yaw in [('orchard', 0., 0., 0.), ('yard', 20., -8., 1.3)]:
            with self.subTest(map=name):
                poses = [np.array([x+dx, y, .33, 0., 0., math.sin(angle/2), math.cos(angle/2)])
                         for dx, angle in [(0., yaw), (.12, yaw+.15)]]
                desired = np.array([[2., .1, 1., 1.], [-2., -.1, 1., 2.],
                                    [.1, 2., 1., 3.], [-.1, -2., 1., 4.]], dtype='f4')
                world = transform(desired, poses[0])
                raw = records(np.zeros((6, 3)))
                for i in range(4):
                    sample_index = i % 2
                    sensor = transform(transform(world[i:i+1], poses[sample_index], inverse=True), mount, inverse=True)
                    for j, axis in enumerate(('x', 'y', 'z')):
                        raw[i][axis] = sensor[0, j]
                    raw[i]['offset_time'] = duration * sample_index
                # The protective cover moves with the sensor: erase in its
                # acquisition coordinates before deskew, at both timestamps.
                for i in (4, 5):
                    raw[i]['x'], raw[i]['z'] = .28, .28
                    raw[i]['offset_time'] = (i % 2) * duration
                published = []
                node = S(exclusive=True, samples=[(start, poses[0]), (start+duration, poses[1])],
                         pending=(start, start+duration, raw), diagnostics={}, cloud=object(),
                         get_clock=lambda: S(now=lambda: S(nanoseconds=start+duration+10_000_000)),
                         publish_cloud=lambda pub, stamp, frame, cloud: published.append((stamp, frame, cloud)))
                namespace['publish_scan'](node)
                self.assertEqual(len(published), 1)
                stamp, frame, body = published[0]
                self.assertEqual((stamp.sec, stamp.nanosec, frame), (5, 0, 'base_link'))
                np.testing.assert_allclose(body, desired, atol=2e-5)
                self.assertEqual(node.diagnostics['self_removed_points'], 2)
                self.assertEqual(node.diagnostics['body_sectors'], dict(front=1, rear=1, left=1, right=1))
                self.assertGreater(body[0, 0], 0.)
                self.assertLess(body[1, 0], 0.)


class DriverCoordinateContract(unittest.TestCase):
    def test_identity_and_sdk_missing_defaults_round_trip(self):
        for raw in ({}, {'extrinsic_parameter': {}}):
            config = {'lidar_configs': [dict(ip='192.168.1.3', **raw)]}
            contract = validate_driver_config(config)
            with tempfile.TemporaryDirectory() as directory:
                file = Path(directory)/'driver_geometry.json'
                file.write_text(json.dumps(contract))
                self.assertEqual(read_contract(file), contract)
                self.assertEqual(archive_contract(directory), dict(state='not_recorded'))
                live = Path(directory)/'live'
                live.mkdir()
                (live/'mapping_parameters.json').write_text(json.dumps({'/go2_driver_geometry': contract}))
                self.assertEqual(archive_contract(directory)['state'], 'identity_recorded')

    def test_nonidentity_or_bad_driver_extrinsics_cannot_apply_mount_twice(self):
        for extrinsic in ({'yaw': 180.}, {'pitch': 30.}, {'x': 215}, {'z': 250},
                          {'roll': float('nan')}, {'x': .2}, {'x': True}, {'yaw': '0'}):
            with self.subTest(extrinsic=extrinsic), self.assertRaises(ValueError):
                validate_driver_config({'lidar_configs': [{'extrinsic_parameter': extrinsic}]})
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'driver.json'
            file.write_text(json.dumps(dict(version=1, coordinate_contract='physical_lidar_xyz',
                                           driver_transform_identity=True)))
            with self.assertRaises(ValueError):
                read_contract(file)

    def test_launch_path_comes_from_resolved_parameters_not_assumed_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)/'custom_driver.json'
            config.write_text(json.dumps({'lidar_configs': [{}]}))
            result = subprocess.run([sys.executable, str(NAV/'driver_geometry.py'), '--launch-config-path'],
                                    input=json.dumps({'/user_config_path': str(config)}),
                                    capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.strip(), str(config))


if __name__ == '__main__':
    unittest.main()
