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
from corridor_boundary import validate_boundary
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


class WithoutScipy(unittest.TestCase):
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
                        self.assertTrue(np.any(mask == 0))
                        self.assertTrue(np.isin(mask, [0, 100]).all())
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
