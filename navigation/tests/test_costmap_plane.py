"""Keep hard road masks and padded footprints in the same navigation plane.

The synthetic old-path reproduction follows Humble KeepoutFilter::process:
local cell coordinates are transformed as (x, y, 0), even when map<-odom tilts.
These are geometry/configuration regressions, not a robot/ROS collision test.
"""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

GO2 = Path(__file__).resolve().parents[1] / 'original_go2/go2_3d'
sys.path.insert(0, str(GO2))
from corridor_boundary import PADDED_FOOTPRINT, recorded_footprint_cells
from geometry import pose_matrix
from navigation_diagnostics import ControlHistory
from test_nav2_terrain_height import generated_config


def turn(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


class CostmapPlane(unittest.TestCase):
    def test_generated_both_costmaps_use_footprint_and_mask_map_plane(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = generated_config(tmp)
        for key in ('global_costmap', 'local_costmap'):
            params = config[key][key]['ros__parameters']
            self.assertEqual(params['global_frame'], 'map')
            self.assertEqual(params['robot_base_frame'], 'base_footprint')
            self.assertEqual(params['footprint_padding'], .01)
            self.assertIn('obstacle_layer', params['plugins'])
            self.assertEqual(params['filters'], ['corridor_keepout'] +
                             (['corridor_preference'] if key == 'global_costmap' else []))
        local = config['local_costmap']['local_costmap']['ros__parameters']
        self.assertTrue(local['rolling_window'])
        self.assertEqual((local['width'], local['height']), (4, 4))

    def test_tilted_odom_projection_can_hit_startcap_with_all_center_probes_free(self):
        for origin, yaw in [((0., 0.), 0.), ((10., -7.), math.pi/2)]:
            for pitch in (0., math.radians(-10.)):
                with self.subTest(map_origin=origin, map_heading=yaw, pitch=pitch):
                    map_pose = pose_matrix([*origin, 0.],
                        [0., 0., math.sin(yaw/2), math.cos(yaw/2)])
                    tilt = pose_matrix([0., 0., .35],
                        [0., math.sin(pitch/2), 0., math.cos(pitch/2)])
                    correction = map_pose @ tilt
                    odom_pose = np.linalg.inv(correction) @ map_pose
                    true_corners = PADDED_FOOTPRINT @ turn(yaw).T + origin
                    road = np.array([[0., -.5], [0., .5], [5., .5], [5., -.5]])
                    road = road @ turn(yaw).T + origin
                    allowed = set(map(tuple, recorded_footprint_cells(true_corners, .05)))
                    allowed.update(map(tuple, recorded_footprint_cells(road, .05)))

                    def permitted(xy):
                        return tuple(np.floor(xy/.05).astype(int)) in allowed

                    # A map-frame costmap scores the real physical footprint.
                    self.assertTrue(all(permitted(p) for p in true_corners))
                    odom_yaw = math.atan2(odom_pose[1, 0], odom_pose[0, 0])
                    old_corners = PADDED_FOOTPRINT @ turn(odom_yaw).T + odom_pose[:2, 3]
                    sampled = (np.c_[old_corners, np.zeros(4)] @
                               correction[:3, :3].T + correction[:3, 3])[:, :2]
                    if pitch:
                        self.assertFalse(all(permitted(p) for p in sampled))
                    else:
                        np.testing.assert_allclose(sampled, true_corners, atol=1e-12)
                    for distance in (0., .4, .8, 1.2):
                        probe = odom_pose[:2, 3] + turn(odom_yaw) @ [distance, 0.]
                        projected = (correction @ [*probe, 0., 1.])[:2]
                        self.assertTrue(permitted(projected))


class DiagnosticGridFrames(unittest.TestCase):
    def test_map_probes_use_actual_map_footprint_tf_on_two_map_origins(self):
        for origin, yaw in [((0., 0.), 0.), ((10., -7.), .3)]:
            with self.subTest(map_origin=origin, grid_heading=yaw):
                history = ControlHistory()
                history.odom('odom', 999., -999., 2., (0., 0., 0.), 100., 100.)
                values = [0] * (80*80)
                values[10*80+18] = 100
                history.local_grid('map', 80, 80, .05, (*origin, yaw), values, 100., 100.)
                xy = np.asarray(origin) + turn(yaw) @ [.525, .525]
                history.grid_pose('map', (*xy, yaw), 100., 100.)
                report = history.snapshot(100., ros_now=100.)['local_costmap']
                self.assertTrue(report['available'], report)
                self.assertEqual([p['cell'] for p in report['heading_probes']],
                                 [[10, 10], [18, 10], [26, 10], [34, 10]])
                self.assertEqual([p['value'] for p in report['heading_probes']], [0, 100, 0, 0])

    def test_map_probes_never_use_odom_coordinates_when_tf_missing_or_stale(self):
        history = ControlHistory()
        history.odom('odom', 0., 0., 0., (0., 0., 0.), 100., 100.)
        history.local_grid('map', 80, 80, .05, (-2., -2., 0.), [0]*6400, 100., 100.)
        for pose_stamp in (None, 99.3):
            if pose_stamp is not None:
                history.grid_pose('map', (0., 0., 0.), 100., pose_stamp)
            report = history.snapshot(100., ros_now=100.)['local_costmap']
            self.assertFalse(report['available'])
            self.assertNotIn('heading_probes', report)


if __name__ == '__main__':
    unittest.main()
