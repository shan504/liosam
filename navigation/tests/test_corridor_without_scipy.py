"""Exercise the actual map-preparation path with SciPy unavailable."""
import ast
import builtins
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT/'navigation', ROOT/'noetic', ROOT/'navigation/original_go2/go2_3d'):
    sys.path.insert(0, str(path))
from corridor_boundary import center_preference, validate_boundary
from grid_io import read_pgm
from prepare_go2_map import prepare
from test_surveyed_corridor_map import make_recording, save_recording, digest_tree


def no_scipy():
    original = builtins.__import__

    def checked(name, *args, **kwargs):
        if name == 'scipy' or name.startswith('scipy.'):
            raise ModuleNotFoundError("No module named 'scipy'")
        return original(name, *args, **kwargs)

    return patch('builtins.__import__', side_effect=checked)


def expected_costs(allowed, distances, resolution):
    # Independent public cost policy, with exact distances supplied by the
    # geometry oracle rather than the implementation's distance transform.
    clearance = np.maximum(0., distances*resolution - .5*resolution)
    grade = np.rint(99*np.clip((.5-clearance)/(.5-.23), 0., 1.)**2).astype('u1')
    return np.where(allowed, grade, 100).astype('u1')


def brute_distances(allowed):
    padded = np.pad(allowed, 1, constant_values=False)
    forbidden = np.argwhere(~padded)-1
    result = np.zeros(allowed.shape)
    for y, x in np.argwhere(allowed):
        result[y, x] = np.sqrt(np.min(np.sum((forbidden-[y, x])**2, axis=1)))
    return result


class WithoutScipy(unittest.TestCase):
    def test_exact_grades_on_different_roads_and_resolutions(self):
        straight = np.zeros((32, 40), dtype=bool)
        straight[:, 10:30] = True
        turning = np.zeros((31, 36), dtype=bool)
        turning[2:13, 2:31] = True
        turning[10:29, 20:33] = True
        turning[11, 24] = False
        open_area = np.ones((26, 30), dtype=bool)
        for name, allowed in [('straight', straight), ('turning', turning), ('open', open_area)]:
            distance = brute_distances(allowed)
            for resolution in (.02, .05, .20, .75):
                with self.subTest(map=name, resolution=resolution), no_scipy():
                    mask = np.where(allowed, 0, 100).astype('u1')
                    center_preference(mask, resolution)
                    np.testing.assert_array_equal(mask, expected_costs(allowed, distance, resolution))
                    np.testing.assert_array_equal(mask < 100, allowed)

    def test_tiling_has_no_seam_and_nearby_hole_stays_forbidden(self):
        # At this width center_preference changes tiles every 728 rows.
        # The single blocked return lies inside the halo just before that seam.
        height, width = 1500, 90
        yy, xx = np.indices((height, width))
        allowed = (xx >= 30) & (xx < 60)
        allowed[721, 45] = False
        distance = np.minimum.reduce([
            xx-29., 60.-xx, yy+1., height-yy,
            np.hypot(yy-721., xx-45.),
        ])
        distance = np.maximum(distance, 0.)
        mask = np.where(allowed, 0, 100).astype('u1')
        with no_scipy():
            center_preference(mask, .05)
        np.testing.assert_array_equal(mask, expected_costs(allowed, distance, .05))

    def test_real_prepare_two_map_frames_and_cache_without_scipy(self):
        with tempfile.TemporaryDirectory() as tmp, no_scipy():
            root = Path(tmp)
            for name, tilted in [('no_scipy_level', False), ('no_scipy_tilted', True)]:
                with self.subTest(map=name):
                    recording = make_recording(root, name, tilted=tilted)
                    save_recording(recording)
                    original = digest_tree(recording['version'])
                    bundle = prepare(recording['version'], root/'cache')
                    meta = yaml.safe_load((bundle/'metadata.yaml').read_text())
                    validate_boundary(bundle, meta)
                    self.assertEqual(prepare(recording['version'], root/'cache'), bundle)
                    self.assertEqual(digest_tree(recording['version']), original)
                    mask = read_pgm(bundle/'corridor_keepout.pgm')
                    try:
                        self.assertTrue(np.any(mask == 100))
                        self.assertTrue(np.any((mask > 0) & (mask < 100)))
                    finally:
                        mask._mmap.close()

    def test_replay_seed_preserves_tilt_and_near_pi_without_scipy(self):
        path = ROOT/'navigation/replay_inputs.py'
        with no_scipy():
            spec = importlib.util.spec_from_file_location('no_scipy_replay', path)
            replay = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(replay)
            # Run the real odometry callback, substituting only ROS message
            # containers and publishers so the test needs no installed ROS.
            tree = ast.parse(path.read_text())
            callback = next(node for node in ast.walk(tree)
                            if isinstance(node, ast.FunctionDef) and node.name == 'odom')
            namespace = dict(replay.__dict__)
            def vector():
                return NS(x=0., y=0., z=0., w=1.)
            namespace['TransformStamped'] = lambda: NS(transform=NS(translation=vector()))
            namespace['PoseWithCovarianceStamped'] = lambda: NS(
                header=NS(), pose=NS(pose=NS(position=vector(), orientation=vector()),
                                    covariance=[0.]*36))
            exec(compile(ast.Module(body=[callback], type_ignores=[]), str(path), 'exec'), namespace)
            for rotation in ([.2, -.3, .4, .8], [np.sin((np.pi-1e-8)/2), 0., 0., np.cos((np.pi-1e-8)/2)]):
                rotation = np.asarray(rotation)/np.linalg.norm(rotation)
                pose = replay.pose_matrix([2., -3., 1.7], rotation)
                published = []
                node = NS(seed={'stamp_ns':1, 'matrix':pose.tolist()},
                          tf=NS(sendTransform=lambda msg:None), initial=NS(publish=published.append))
                message = NS(header=NS(frame_id='odom', stamp=NS(sec=1, nanosec=0)),
                             child_frame_id='base_link',
                             pose=NS(pose=NS(position=vector(), orientation=vector())))
                namespace['odom'](node, message)
                self.assertEqual(len(published), 1)
                value = published[0].pose.pose
                p, q = value.position, value.orientation
                np.testing.assert_allclose(replay.pose_matrix([p.x,p.y,p.z], [q.x,q.y,q.z,q.w]), pose, atol=1e-12)
                self.assertIsNone(node.seed)


if __name__ == '__main__':
    unittest.main()
