"""Numerical cache/geometry checks; no ROS hardware or Open3D timing claims."""
import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'tested_runtime_map_cache', ROOT/'original_go2/go2_3d/runtime_map_cache.py')
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


def write_pcd(path, points):
    values = np.c_[points, np.arange(len(points),dtype=np.float32)].astype('<f4')
    header = (f'VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\n'
              f'TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(points)}\nHEIGHT 1\n'
              f'POINTS {len(points)}\nDATA binary\n').encode()
    Path(path).write_bytes(header+values.tobytes())
    return values[:,:3]


def voxel_centroids(points, voxel):
    # Injection tests persistence/identity independently of the installed
    # Open3D version. Production passes its unchanged registration.cloud.
    keys = np.floor(np.asarray(points)/voxel).astype(np.int64)
    _, inverse = np.unique(keys,axis=0,return_inverse=True)
    sums = np.zeros((inverse.max()+1,3))
    np.add.at(sums,inverse,points)
    return sums/np.bincount(inverse)[:,None]


def canonical(points):
    return points[np.lexsort((points[:,2],points[:,1],points[:,0]))]


class RuntimeMapCacheTests(unittest.TestCase):
    def test_boundary_revision_hardlink_reuses_exact_assets_without_point_read(self):
        points = np.random.default_rng(181).uniform(-15.,15.,(3000,3))
        with tempfile.TemporaryDirectory() as folder:
            before = Path(folder)/'boundary_first'
            after = Path(folder)/'boundary_second'
            before.mkdir();after.mkdir()
            write_pcd(before/'map.pcd',points)
            cache.prepare_localization_assets(before,.2,'test',voxel_centroids,progress=lambda _:None)
            signature = cache.map_signature(before/'map.pcd')
            os.link(before/'map.pcd',after/'map.pcd')
            self.assertEqual(cache.map_signature(after/'map.pcd'),signature)
            # Creating the new boundary's hardlink must not invalidate the
            # previously valid map either. No decode/voxel work is necessary.
            cache.load_localization_assets(before,.2,'test')
            with mock.patch.object(cache,'pcd_xyz',side_effect=AssertionError('reread full PCD')):
                reused = cache.prepare_localization_assets(after,.2,'test',
                    lambda *_:self.fail('revoxelized boundary-only revision'),progress=lambda _:None)
            first_array = next((before/'runtime_assets').glob('localization-*/points.npy'))
            second_array = next((after/'runtime_assets').glob('localization-*/points.npy'))
            self.assertEqual(first_array.stat().st_ino,second_array.stat().st_ino)
            self.assertGreater(len(reused.points),100)
            cache.load_localization_assets(before,.2,'test')
            # A replacement PCD (even equal bytes) needs its own verification;
            # no filename-based reuse is permitted across different geometry.
            replacement = after/'replacement.pcd'
            write_pcd(replacement,points)
            os.replace(replacement,after/'map.pcd')
            with self.assertRaises(FileNotFoundError):
                cache.load_localization_assets(after,.2,'test')
    def test_two_map_frames_exact_geometry_repeat_load_and_no_source_write(self):
        rng = np.random.default_rng(80)
        points = rng.uniform([-18.,-9.,-.3],[18.,9.,3.],(14000,3))
        angle = .41
        rotation = np.array([[np.cos(angle),0,np.sin(angle)],
                             [0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        with tempfile.TemporaryDirectory() as folder:
            for name,geometry in (('room_alpha',points),
                                  ('outdoor_beta',points@rotation.T+[83.,-27.,8.])):
                with self.subTest(map=name):
                    directory = Path(folder)/name
                    directory.mkdir()
                    expected = write_pcd(directory/'map.pcd',geometry)
                    source_hash = hashlib.sha256((directory/'map.pcd').read_bytes()).digest()
                    original = cache.pcd_xyz(directory/'map.pcd')
                    self.assertIsInstance(original,np.memmap)
                    self.assertFalse(original.flags.writeable)
                    np.testing.assert_array_equal(original,expected)
                    prepared = cache.prepare_localization_assets(
                        directory,.2,'numeric-test',voxel_centroids,progress=lambda _:None)
                    np.testing.assert_allclose(canonical(prepared.points),
                                               canonical(voxel_centroids(expected,.2)))
                    with mock.patch.object(cache,'pcd_xyz',side_effect=AssertionError('reparsed source')):
                        again = cache.prepare_localization_assets(
                            directory,.2,'numeric-test',lambda *_:self.fail('revoxelized'),
                            progress=lambda _:None)
                    self.assertIsInstance(again.points,np.memmap)
                    self.assertFalse(again.points.flags.writeable)
                    self.assertEqual(hashlib.sha256((directory/'map.pcd').read_bytes()).digest(),source_hash)
                    center = geometry.mean(axis=0)
                    for radius in (.8, 7., 100000.):
                        indices = again.radius_indices(center,radius)
                        truth = np.flatnonzero(np.sum((again.points-center)**2,axis=1)<radius**2)
                        np.testing.assert_array_equal(np.sort(indices),truth)
                    # Tile ordering can change point order, not the bounded
                    # voxel geometry or the full selected-map extent.
                    from test_localization_target import target_module
                    legacy = target_module.LocalizationTarget(
                        voxel_centroids(expected,.2),radius=10.,coarse_limit=300,fine_limit=800)
                    cached = target_module.LocalizationTarget(
                        again.points,radius=10.,coarse_limit=300,fine_limit=800,spatial_index=again)
                    a,b = legacy.get(center),cached.get(center)
                    np.testing.assert_allclose(canonical(a.fine.points),canonical(b.fine.points),atol=1e-12)
                    np.testing.assert_allclose(canonical(a.coarse.points),canonical(b.coarse.points),atol=1e-12)

    def test_only_matching_map_voxel_and_backend_reuse_assets(self):
        points = np.random.default_rng(9).uniform(-20.,20.,(1500,3))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            write_pcd(directory/'map.pcd',points)
            cache.prepare_localization_assets(directory,.2,'one',voxel_centroids,progress=lambda _:None)
            for voxel,backend in ((.3,'one'),(.2,'two')):
                with self.assertRaises(FileNotFoundError):
                    cache.load_localization_assets(directory,voxel,backend)
            write_pcd(directory/'map.pcd',points+[10.,0.,0.])
            with self.assertRaises(FileNotFoundError):
                cache.load_localization_assets(directory,.2,'one')
            rebuilt = cache.prepare_localization_assets(directory,.2,'one',voxel_centroids,progress=lambda _:None)
            self.assertGreater(rebuilt.points[:,0].mean(),8.)

    def test_truncated_payload_and_cache_are_rejected_then_cache_repaired(self):
        points = np.random.default_rng(67).uniform(-10.,10.,(1200,3))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            write_pcd(directory/'map.pcd',points)
            cache.prepare_localization_assets(directory,.2,'test',voxel_centroids,progress=lambda _:None)
            array = next((directory/'runtime_assets').glob('localization-*/points.npy'))
            array.write_bytes(array.read_bytes()[:150])
            with self.assertRaises(ValueError):
                cache.load_localization_assets(directory,.2,'test')
            repaired = cache.prepare_localization_assets(directory,.2,'test',voxel_centroids,progress=lambda _:None)
            self.assertGreater(len(repaired.points),100)
            self.assertEqual(len(list((directory/'runtime_assets').glob('*.invalid-*'))),1)
            pcd = directory/'map.pcd'
            pcd.write_bytes(pcd.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,'payload size'):
                cache.pcd_xyz(pcd)

    def test_target_queries_use_persistent_index_without_global_kdtree(self):
        # Existing numerical Open3D substitute verifies the target consumes
        # exactly the same local support while skipping a whole-map KD-tree.
        from test_localization_target import target_module
        points = np.random.default_rng(31).uniform(-20.,20.,(8000,3))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            write_pcd(directory/'map.pcd',points)
            index = cache.prepare_localization_assets(directory,.2,'test',voxel_centroids,progress=lambda _:None)
            with mock.patch.object(target_module.o3d.geometry,'KDTreeFlann',
                                   side_effect=AssertionError('rebuilt global KD-tree')):
                target = target_module.LocalizationTarget(index.points,radius=10.,
                    coarse_limit=300,fine_limit=800,spatial_index=index)
                result = target.get([2.,3.,1.])
            truth = index.points[np.sum((index.points-[2.,3.,1.])**2,axis=1)<12.**2]
            np.testing.assert_array_equal(canonical(target._cached_support),canonical(truth))
            self.assertLessEqual(len(result.fine.points),800)


if __name__ == '__main__':
    unittest.main()
