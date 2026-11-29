import math
from pathlib import Path
import sys
from types import SimpleNamespace as N
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_collision import Grid, apply_transform, bounded_latest_tf


def message(data, resolution=.1, xy=(0.,0.), yaw=0., frame='map'):
    data=np.asarray(data,dtype=int)
    return N(header=N(frame_id=frame),data=data.ravel().tolist(),info=N(
        width=data.shape[1],height=data.shape[0],resolution=resolution,
        origin=N(position=N(x=xy[0],y=xy[1],z=0.),orientation=N(
            x=0.,y=0.,z=math.sin(yaw/2),w=math.cos(yaw/2)))))


class CollisionProbeTests(unittest.TestCase):
    def test_soft97_not_obstacle_and_interior_island_detected(self):
        data=np.full((20,20),97)
        data[10,10]=100
        grid=Grid(message(data))
        cells,centers,values,report=grid.footprint([[.8001,.8001,0],[1.1999,.8001,0],[1.1999,1.1999,0],[.8001,1.1999,0]])
        self.assertEqual(report['lethal'],1)
        self.assertEqual(report['inscribed'],0)
        self.assertEqual(report['cells'],16)
        self.assertEqual(report['values'],{'97':15,'100':1})
        self.assertEqual(report['dwb_edge_lethal'],0)

    def test_exact_boundary_obstacle_hits_dwb_despite_clear_polygon_interior(self):
        data=np.zeros((8,8),int)
        data[:,4]=100
        grid=Grid(message(data))
        _,_,_,report=grid.footprint([[.2,.2,0],[.4,.2,0],[.4,.4,0],[.2,.4,0]])
        self.assertGreater(report['extra_boundary_cells'],0)
        self.assertGreater(report['dwb_edge_lethal'],0)

    def test_rotated_origin_and_different_map_keep_same_cell(self):
        data=np.zeros((8,12),int)
        data[3,5]=100
        for xy,yaw in (((0.,0.),0.),((35.,-21.),1.2)):
            grid=Grid(message(data,xy=xy,yaw=yaw,frame='arbitrary_map'))
            xyz=grid.centers(np.array([[5,3],[4,3]]))
            np.testing.assert_array_equal(grid.values(xyz),[100,0])

    def test_unknown_and_outside_are_not_conflated(self):
        grid=Grid(message([[-1,99,100]]))
        np.testing.assert_array_equal(grid.values([[.05,.05,0],[.15,.05,0],[.25,.05,0],[-.1,0,0]]),[-1,99,100,-2])

    def test_tf_signed_rotation_not_absolute_value(self):
        tf=N(translation=N(x=3.,y=4.,z=1.),rotation=N(x=0.,y=0.,z=math.sqrt(.5),w=math.sqrt(.5)))
        np.testing.assert_allclose(apply_transform([[1,0,0],[-1,0,0]],tf),[[3,5,1],[3,3,1]],atol=1e-12)

    def test_bounded_latest_tf_reports_actual_time_and_rejects_stale_or_shifted(self):
        timing=bounded_latest_tf(100.0,99.8,100.1)
        self.assertTrue(timing['fallback'])
        self.assertEqual(timing['used_stamp_s'],99.8)
        self.assertAlmostEqual(timing['tf_age_s'],.3)
        self.assertAlmostEqual(timing['requested_minus_used_s'],.2)
        for requested,latest,now in ((100.,99.4,100.),(100.,100.,100.6),
                                     (100.,100.2,100.),(99.,100.,100.1),
                                     (math.nan,100.,100.)):
            with self.subTest(times=(requested,latest,now)):
                with self.assertRaises(ValueError):
                    bounded_latest_tf(requested,latest,now)


if __name__=='__main__':
    unittest.main()
