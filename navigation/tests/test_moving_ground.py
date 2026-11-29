"""Ground follows the surveyed surface, never the initial map's Z plane."""
from pathlib import Path
import sys
import unittest

import numpy as np

GO2 = Path(__file__).resolve().parents[1] / 'original_go2/go2_3d'
sys.path.insert(0, str(GO2))
from live_ground import ground_candidates, grounded_components, measured_ground


def patch(xrange=(-2.4, 2.4), yrange=(-2.4, 2.4), spacing=.06):
    x,y = np.meshgrid(np.arange(*xrange, spacing)+.013,
                      np.arange(*yrange, spacing)+.017)
    return np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))


def road_height(x):
    return np.clip((x-10.)*.08, 0., .8)


class MovingGroundTests(unittest.TestCase):
    def test_flat_start_then_rise_and_descent_in_two_map_frames(self):
        for name,translation,yaw in [('yard', [0.,0.,0.], 0.),
                                      ('farm', [132.7,-57.2,8.3], .73)]:
            rotation = np.array([[np.cos(yaw),-np.sin(yaw),0.],
                                 [np.sin(yaw),np.cos(yaw),0.], [0.,0.,1.]])
            translation = np.asarray(translation)
            for body_x in (0.,12.,18.,30.,18.,12.,0.):
                with self.subTest(map=name,body_x=body_x):
                    points = patch()
                    points[:,0] += body_x
                    points[:,2] = road_height(points[:,0])
                    transformed = points@rotation.T+translation
                    body = np.array([body_x,0.,road_height(body_x)+.327])@rotation.T+translation
                    original = transformed.copy()
                    model = measured_ground(transformed,body,.327)
                    self.assertIsNotNone(model)
                    height,supported = model.evaluate(transformed)
                    self.assertGreater(supported.mean(),.90)
                    self.assertLess(np.max(np.abs(height[supported])),.035)
                    np.testing.assert_array_equal(transformed,original)
                    self.assertGreater(model.statistics['supported_cells'], 0)

    def test_bounce_does_not_select_nearby_step_even_if_step_prior_is_closer(self):
        # Most front returns are on a 15 cm raised surface. Its height is
        # closer to the +12 cm body-height prior than the genuine floor.
        points = patch()
        points[points[:,0] > .35,2] = .15
        for bounce in (-.12, 0., .12):
            with self.subTest(bounce=bounce):
                model = measured_ground(points,[0.,0.,.327+bounce],.327)
                self.assertIsNotNone(model)
                height,support = model.evaluate([[-.7,.1,0.], [1.5,.1,.15]])
                self.assertTrue(support[0])
                self.assertAlmostEqual(height[0],0.,places=7)
                self.assertFalse(support[1])
                self.assertEqual(model.statistics['ground_components'], 1)

    def test_obstacle_above_floor_keeps_measured_height(self):
        points = patch()
        box = patch((.5,1.1),(-.3,.3))
        box[:,2] = .15
        tabletop = patch((-.9,.9),(-.8,.8))
        tabletop[:,2] = .8
        model = measured_ground(np.concatenate((points,box,tabletop)),[0,0,.447],.327)
        height,support = model.evaluate([[.7,0,.15],[0,0,.8],[.7,0,0]])
        self.assertTrue(support.all())
        np.testing.assert_allclose(height,[.15,.8,0],atol=1e-7)
        self.assertIsNone(measured_ground(tabletop,[0,0,.327],.327))

    def test_narrow_front_only_scan_has_ground_without_rear_points(self):
        points = patch((.12,3.2),(-.55,.55),.04)
        points[:,2] = .14*points[:,0]
        for shift in ([0,0,0],[31.17,4.13,.75]):
            shifted = points+shift
            model = measured_ground(shifted,np.asarray(shift)+[0,0,.447],.327)
            self.assertIsNotNone(model)
            height,supported = model.evaluate(shifted)
            self.assertGreater(supported.mean(),.9)
            self.assertLess(abs(height[supported]).max(),1e-7)

    def test_front_ground_after_one_meter_blind_gap_uses_supported_fallback(self):
        points = patch((1.,3.8),(-.55,.55),.04)
        points[:,2] = .12*points[:,0]
        for shift in ([0,0,0],[31.17,4.13,.75]):
            shifted = points+shift
            model = measured_ground(shifted,np.asarray(shift)+[0,0,.447],.327)
            self.assertIsNotNone(model)
            height,supported = model.evaluate(shifted)
            self.assertGreater(supported.mean(),.9)
            self.assertLess(abs(height[supported]).max(),1e-7)
            _,blind_support = model.evaluate(np.array([[.4,0,.048]])+shift)
            self.assertFalse(blind_support[0])
            self.assertEqual(model.statistics['expanded_anchor_searches'],1)

    def test_wider_search_does_not_replace_close_floor_with_far_step(self):
        points = patch()
        points[points[:,0]>.95,2] = .15
        for bounce in (-.12,.12):
            model = measured_ground(points,[0,0,.327+bounce],.327)
            self.assertIsNotNone(model)
            h,supported = model.evaluate([[.1,.1,0.],[1.5,.1,.15]])
            self.assertTrue(supported[0])
            self.assertAlmostEqual(h[0],0.,places=7)
            self.assertFalse(supported[1])
            self.assertEqual(model.statistics['expanded_anchor_searches'],0)
        tabletop = patch((1.,3.),(-1.,1.))
        tabletop[:,2] = .8
        self.assertIsNone(measured_ground(tabletop,[0,0,.327],.327))

    def test_sparse_and_missing_near_ground_preserve_unknown(self):
        points = patch()
        # A broad patch far away cannot seed ground beneath the robot.
        points[:,0] += 8.
        self.assertIsNone(measured_ground(points,[0,0,.327],.327,radius=12.))
        self.assertIsNone(measured_ground(patch((.5,.8),(-.1,.1)),[0,0,.327],.327))

    def test_full_snapshot_uses_historical_anchors_not_current_ground_everywhere(self):
        points = patch((-1.,33.),(-1.2,1.2),.08)
        points[:,2] = road_height(points[:,0])
        candidates,parameters = ground_candidates(points)
        x = np.arange(0.,32.,1.)
        anchors = np.column_stack((x,np.zeros(len(x)),road_height(x)))
        model = grounded_components(candidates,anchors,parameters)
        height,supported = model.evaluate(points)
        self.assertGreater(supported.mean(),.9)
        self.assertLess(np.abs(height[supported]).max(),.035)
        z,ok = model.height_at([[1.,0.],[30.,0.]])
        self.assertTrue(ok.all())
        np.testing.assert_allclose(z,[0.,.8],atol=1e-7)

    def test_complete_cell_slabs_equal_single_candidate_fit(self):
        points = patch((-1.,5.),(-1.,1.),.05)
        points[:,2] = .08*points[:,0]
        points += [31.2,-18.4,10000.]
        all_candidates,p = ground_candidates(points)
        merged = {}
        xcells = np.floor(points[:,0]/p['resolution']).astype(int)
        for cell in np.unique(xcells):
            candidates,_ = ground_candidates(points[xcells==cell],p)
            merged.update(candidates)
        self.assertEqual(set(merged),set(all_candidates))
        for cell in merged:
            np.testing.assert_allclose(merged[cell],all_candidates[cell],atol=1e-8)

    def test_tilted_sensor_input_is_classified_only_after_pose_alignment(self):
        floor = patch()
        floor[:,2] = .1*floor[:,0]
        theta = np.deg2rad(30.)
        body_from_lidar = np.array([[np.cos(theta),0,np.sin(theta)],
                                    [0,1,0],[-np.sin(theta),0,np.cos(theta)]])
        translation = np.array([.215,0,.577])
        lidar = (floor-translation)@body_from_lidar
        aligned = lidar@body_from_lidar.T+translation
        model = measured_ground(aligned,[0,0,.327],.327)
        h,supported = model.evaluate(aligned)
        self.assertGreater(supported.mean(),.9)
        self.assertLess(np.abs(h[supported]).max(),1e-7)
        np.testing.assert_allclose(aligned,floor,atol=1e-14)

    def test_bad_geometry_is_rejected(self):
        for body in ([0,0,float('nan')],[0,0],[[0,0,.3]]):
            with self.assertRaises(ValueError):
                measured_ground(patch(),body,.327)
        for anchors in ([[0,0,float('nan')]], [0,0,0]):
            with self.assertRaises(ValueError):
                grounded_components({(0,0):np.array([0,0,0])},anchors)


if __name__ == '__main__':
    unittest.main()
