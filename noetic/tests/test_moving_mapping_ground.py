"""Moving ground reaches both mapping displays without changing geometry."""
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dense_map import Archive
from local_detail import Window, local_cloud, single_xyzi
from mapping_ground import fit_snapshot, obstacle_selection, standing_height
from mapping_obstacles import GroundReference, cloud_coordinates, filtered_cloud
from test_mapping_obstacles import organized_cloud


MOUNT = dict(parent='base_link', child='livox_frame',
             xyz=[.215, 0., .25], xyzw=[0., 0., 0., 1.])


def floor_patch(x=0., y=0., z=0., slope=.08):
    u, v = np.meshgrid(np.arange(-2.4, 2.4, .08)+.013,
                       np.arange(-2.4, 2.4, .08)+.017)
    return np.column_stack((u.ravel()+x, v.ravel()+y, z+slope*u.ravel()))


class MovingMappingGround(unittest.TestCase):
    def test_two_maps_ground_moves_and_whole_point_records_do_not(self):
        for name, x, y, z, endian in [('yard', 0., 0., 0., False),
                                      ('farm', 30., -15., .8, True)]:
            with self.subTest(map=name):
                floor = floor_patch(x, y, z)
                # Test obstacles at every height and a drop. Their XY fall in
                # the observed floor support, so these aren't unknown points.
                extras = np.array([[x+.5,y+.2,z+.04+.15],
                                   [x+.5,y+.2,z+12.],
                                   [x+.5,y+.2,z-.4],
                                   [x+.5,y+.2,z+.04]])
                points = np.vstack((floor, extras))
                msg, records = organized_cloud(points, endian)
                raw = msg.data
                model = fit_snapshot(points, [[x, y, z+.327]], .327)
                self.assertIsNotNone(model)
                result = filtered_cloud(msg, ground=model, require_measured=True)
                self.assertEqual(result.data, b''.join(records[-4:-1]))
                self.assertIs(result.header, msg.header)
                self.assertEqual(result.fields, msg.fields)
                self.assertEqual(result.is_bigendian, msg.is_bigendian)
                self.assertEqual(msg.data, raw)
                np.testing.assert_array_equal(cloud_coordinates(result), extras[:3].astype(float))

    def test_accumulated_map_fits_both_start_and_high_end_not_current_z(self):
        first = floor_patch()
        second = floor_patch(30., 2., .8)
        raw = np.concatenate((first, second))
        model = fit_snapshot(raw, [[0.,0.,.327], [30.,2.,1.127]], .327)
        self.assertIsNotNone(model)
        np.testing.assert_allclose(model.height_at([[0,0],[30,2]])[0], [0,.8],atol=1e-8)
        self.assertFalse(obstacle_selection(raw, model).any())
        self.assertTrue(obstacle_selection([[0,0,.2],[30,2,1.]], model).all())

    def test_unknown_ground_never_falls_back_to_initial_z(self):
        raw = np.array([[0.,0.,0.],[0.,0.,-.3],[0.,0.,.2],[float('nan'),0.,0.]])
        msg, records = organized_cloud(raw, False)
        out = filtered_cloud(msg, require_measured=True)
        self.assertEqual(out.data,b''.join(records[:3]))

    def test_local_detail_keeps_downhill_obstacle_and_prefiltered_fallback(self):
        floor = floor_patch(0,0,-.8)
        obstacle = np.array([[.5,.2,-.61,42.]])  # floor -.76, obstacle +.15
        cloud = np.vstack((np.column_stack((floor,np.ones(len(floor)))),obstacle))
        ground = fit_snapshot(cloud[:,:3], [[0,0,-.473]], .327)
        displayed,_,_ = local_cloud([cloud], np.array([0,0,-.473]), 0.,
                                    ground=ground, require_measured=True)
        np.testing.assert_array_equal(displayed,obstacle)
        msg,_ = organized_cloud([[.5,.2,-.61],[.6,.2,-.6]],False)
        fallback = single_xyzi(msg,0.,already_filtered=True)
        self.assertEqual(len(fallback),2)
        np.testing.assert_allclose(fallback[:,:3],[[.5,.2,-.61],[.6,.2,-.6]],atol=1e-7)

    def test_archive_detail_recomputes_after_optimized_pose_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Archive(Path(tmp)/'dense')
            window = None
            try:
                a,b = 1_000_000_000,5_000_000_000
                pose_a = [.215,0.,.577,0.,0.,0.,1.]
                pose_b = [30.215,0.,1.377,0.,0.,0.,1.]
                archive.path('odom',{a:pose_a,b:pose_b})
                archive.enable_corridor(MOUNT)
                floor = floor_patch(slope=0.)
                world = np.vstack((np.column_stack((floor,np.ones(len(floor)))),
                                   [[.5,.2,.15,42.]]))
                raw = world.copy()
                raw[:,:3] -= np.array(pose_a[:3])
                raw = raw.astype('<f4')
                archive.add(a,a,raw)
                archive.add(b,b,raw)
                archive.db.commit()
                before = archive.db.execute('SELECT points FROM scans WHERE stamp=?',(b,)).fetchone()[0]
                window = Window(archive.file)
                tf = (0.,0.,0.,0.,0.,0.,1.)
                _, shown, _ = window.read(b,{a,b},'odom',tf,0.)
                np.testing.assert_allclose(shown,[[30.5,.2,.95,42.]],atol=1e-6)
                corrected_pose = list(pose_b)
                corrected_pose[0] += .2
                corrected_pose[2] += .1
                archive.path('odom',{a:pose_a,b:corrected_pose})
                archive.db.commit()
                _, corrected, _ = window.read(b,{a,b},'odom',tf,0.)
                np.testing.assert_allclose(corrected,[[30.7,.2,1.05,42.]],atol=2e-6)
                self.assertEqual(before,archive.db.execute('SELECT points FROM scans WHERE stamp=?',(b,)).fetchone()[0])
            finally:
                if window is not None:
                    window.close()
                archive.db.close()

    def test_standing_height_requires_physical_mount_and_initial_calibration(self):
        pose = np.eye(4)
        pose[:3,3] = [.215,0,.577]
        self.assertAlmostEqual(standing_height(np.eye(4),pose,MOUNT),.327)
        with self.assertRaises(ValueError):
            standing_height(np.eye(4),np.eye(4),MOUNT)

    def test_reference_waits_for_path_and_uses_actual_scan_stamp(self):
        reference = GroundReference()
        stamp = SimpleNamespace(to_nsec=lambda:2_000_000_000)
        message = SimpleNamespace(header=SimpleNamespace(stamp=stamp))
        with self.assertRaises(ValueError):
            reference.snapshot(message,None,None,MOUNT)
        pose = SimpleNamespace(position=SimpleNamespace(x=.215,y=0.,z=.577),
                               orientation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.))
        reference.update(SimpleNamespace(header=SimpleNamespace(frame_id='odom'),
                                         poses=[SimpleNamespace(pose=pose)]))
        calls=[]
        def lookup(*args):
            calls.append(args)
            return SimpleNamespace(transform=SimpleNamespace(
                translation=SimpleNamespace(x=0.,y=0.,z=0.),rotation=pose.orientation))
        buffer=SimpleNamespace(lookup_transform=lookup)
        ros=SimpleNamespace(Duration=lambda x:x)
        _,_,height,body=reference.snapshot(message,buffer,ros,MOUNT)
        self.assertAlmostEqual(height,.327)
        np.testing.assert_allclose(body,[0.,0.,.327],atol=1e-8)
        self.assertIs(calls[0][2],stamp)
        self.assertEqual(calls[0][:2],('go2_ground','odom'))
        with self.assertRaises(ValueError):
            reference.snapshot(message,buffer,ros,None)


if __name__ == '__main__':
    unittest.main()
