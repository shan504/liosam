"""Completed map conversion survives late export failure and is reused globally."""
from pathlib import Path
import sys
import tempfile
import unittest
import yaml
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT/'navigation',ROOT/'noetic',ROOT/'navigation/original_go2/go2_3d'):
    sys.path.insert(0,str(directory))
import prepare_go2_map as maps
from test_surveyed_corridor_map import make_recording,save_recording,digest_tree


class ConversionCheckpointTests(unittest.TestCase):
    def test_localization_tuning_preserves_map_cache_but_voxel_change_invalidates(self):
        original_read = Path.read_text
        dense_path = maps.GO2 / 'gicp_dense.yaml'
        dense = yaml.safe_load(original_read(dense_path))
        def changed_config(path, *args, **kwargs):
            if path == dense_path:
                return yaml.safe_dump(dense)
            return original_read(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, 'read_text', changed_config):
            for name in ('orchard', 'warehouse'):
                version = Path(tmp) / name
                version.mkdir()
                (version / 'map.pcd').write_text(name)
                for geometry_only in (False, True):
                    with self.subTest(name=name, geometry_only=geometry_only):
                        params = dense['go2_gicp']['ros__parameters']
                        before = maps.cache_key(version, ['map.pcd'], geometry_only=geometry_only)
                        params['localization_odom_timeout'] = 0.6
                        params['localization_max_source_points'] = 2345
                        self.assertEqual(before, maps.cache_key(version, ['map.pcd'], geometry_only=geometry_only))
                        voxel = params['map_voxel_size']
                        params['map_voxel_size'] = voxel * 2
                        self.assertNotEqual(before, maps.cache_key(version, ['map.pcd'], geometry_only=geometry_only))
                        params['map_voxel_size'] = voxel

    def test_late_failure_reuses_conversion_two_map_frames_and_final_hit_is_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name,tilted in [('resume_level',False),('resume_tilted',True)]:
                with self.subTest(name=name):
                    recording = make_recording(root,name,tilted=tilted)
                    save_recording(recording)
                    source_before = digest_tree(recording['version'])
                    cache = root/name/'cache'
                    actual_export = maps.export_boundary
                    def fail_after_mutating_grid(*args,**kwargs):
                        actual_export(*args,**kwargs)
                        raise RuntimeError('simulated late boundary failure')
                    with patch.object(maps,'trace_archive',wraps=maps.trace_archive) as trace:
                        with patch.object(maps,'export_boundary',side_effect=fail_after_mutating_grid):
                            with self.assertRaisesRegex(RuntimeError,'late boundary failure'):
                                maps.prepare(recording['version'],cache)
                        self.assertEqual(trace.call_count,1)
                    cores = list(cache.glob('original-go2-core-*'))
                    self.assertEqual(len(cores),1)
                    core = cores[0]
                    core_before = digest_tree(core)
                    self.assertFalse((core/'corridor_keepout.pgm').exists())
                    with patch.object(maps,'trace_archive',side_effect=AssertionError('must reuse conversion')):
                        final = maps.prepare(recording['version'],cache)
                    self.assertEqual(digest_tree(core),core_before)
                    self.assertEqual((core/'map.pcd').stat().st_ino,(final/'map.pcd').stat().st_ino)
                    for mutable in ('nav.pgm','metadata.yaml','observed_free.npz'):
                        self.assertNotEqual((core/mutable).stat().st_ino,(final/mutable).stat().st_ino)
                    with patch.object(maps,'trace_archive',side_effect=AssertionError('no conversion on hit')),\
                            patch.object(maps,'export_boundary',side_effect=AssertionError('no boundary on hit')):
                        self.assertEqual(maps.prepare(recording['version'],cache),final)
                    self.assertEqual(digest_tree(recording['version']),source_before)

    def test_boundary_only_change_reuses_geometry_but_geometry_change_rebuilds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            recording=make_recording(root,'fingerprint_road',tilted=True)
            save_recording(recording)
            cache=root/'cache'
            first=maps.prepare(recording['version'],cache)
            original_read=Path.read_bytes
            def boundary_change(path):
                value=original_read(path)
                return value+b'\n# boundary-cost-only revision\n' if path == maps.GO2/'corridor_boundary.py' else value
            with patch.object(Path,'read_bytes',boundary_change),\
                    patch.object(maps,'trace_archive',side_effect=AssertionError('geometry must survive cost change')):
                second=maps.prepare(recording['version'],cache)
            self.assertNotEqual(first,second)
            self.assertEqual((first/'map.pcd').stat().st_ino,(second/'map.pcd').stat().st_ino)
            self.assertEqual(len(list(cache.glob('original-go2-core-*'))),1)
            def geometry_change(path):
                value=original_read(path)
                return value+b'\n# new geometry policy\n' if path == maps.GO2/'navigation_grid.yaml' else value
            with patch.object(Path,'read_bytes',geometry_change),\
                    patch.object(maps,'trace_archive',wraps=maps.trace_archive) as trace:
                third=maps.prepare(recording['version'],cache)
            self.assertEqual(trace.call_count,1)
            self.assertNotEqual(second,third)
            self.assertEqual(len(list(cache.glob('original-go2-core-*'))),2)

    def test_incomplete_checkpoint_is_not_reused_or_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            recording=make_recording(root,'incomplete_road',tilted=False)
            save_recording(recording)
            cache=root/'cache'
            with patch.object(maps,'export_boundary',side_effect=RuntimeError('export failed')):
                with self.assertRaisesRegex(RuntimeError,'export failed'):
                    maps.prepare(recording['version'],cache)
            core=next(cache.glob('original-go2-core-*'))
            (core/'corridor_cells.npz').write_bytes(b'broken checkpoint')
            with patch.object(maps,'trace_archive',side_effect=AssertionError('must report invalid cache')):
                with self.assertRaisesRegex(ValueError,'校验失败'):
                    maps.prepare(recording['version'],cache)
            self.assertEqual([p for p in cache.glob('original-go2-*') if not p.name.startswith('original-go2-core-')],[])


if __name__ == '__main__':
    unittest.main()
