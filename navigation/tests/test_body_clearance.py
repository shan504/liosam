"""Recorded-body clearance fixes tight start caps without erasing live obstacles.

The first footprint comes from the reported collision snapshot. Its synthetic
recorded pose is offset by 6cm to reproduce the observed 186/11 and 41/6 counts;
this does not assert that the field localization error was exactly 6cm.
"""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT/'navigation', ROOT/'noetic', ROOT/'navigation/original_go2/go2_3d'):
    sys.path.insert(0, str(path))
from corridor_boundary import (BoundaryGrid, PADDED_FOOTPRINT, export_boundary,
                               recorded_footprint_cells, validate_boundary)
from check_collision import dwb_edge_cells
from grid_io import create_pgm, read_pgm
import prepare_go2_map as maps
from test_surveyed_corridor_map import make_recording, save_recording, digest_tree


OBSERVED_FOOTPRINT = np.array([[.4249, .4994], [.6835, .119],
                               [.0053, -.3419], [-.2533, .0385]])


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def cells(polygon):
    return set(map(tuple, recorded_footprint_cells(polygon, .05)))


def make_grid(directory, offset):
    directory.mkdir()
    origin = np.asarray(offset) - 5.
    source = create_pgm(directory/'nav.pgm', 200, 200, fill=205)
    source.flush()
    source._mmap.close()
    (directory/'nav.yaml').write_text(yaml.safe_dump(dict(
        image='nav.pgm', resolution=.05, origin=[*origin.tolist(), 0.], mode='trinary',
        negate=0, occupied_thresh=.65, free_thresh=.25)))
    return origin


class RecordedBodyClearance(unittest.TestCase):
    def test_body_margin_expands_all_bounds_without_clipping_or_origin_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, old_lower in enumerate((np.array([0, 0]), np.array([237, -413]))):
                with self.subTest(origin=old_lower.tolist()):
                    directory = Path(tmp)/str(index)
                    directory.mkdir()
                    image = create_pgm(directory/'nav.pgm', 4, 3, fill=254)
                    image.flush()
                    image._mmap.close()
                    (directory/'nav.yaml').write_text(yaml.safe_dump(dict(
                        image='nav.pgm', resolution=.05, origin=[*(old_lower*.05).tolist(), 0.],
                        mode='trinary', negate=0, occupied_thresh=.65, free_thresh=.25)))
                    body = {tuple(old_lower), tuple(old_lower+[3, 2])}
                    allowed = body | {tuple(old_lower+[1, 1])}
                    for repeat in range(2):
                        descriptor = export_boundary(directory, allowed, body_cells=body)
                        validate_boundary(directory, {'corridor_boundary': descriptor})
                        nav = yaml.safe_load((directory/'nav.yaml').read_text())
                        lower = np.rint(np.array(nav['origin'][:2])/.05).astype(int)
                        # The unchanged 15 cm body core is now accompanied
                        # by a separately authorized 1 m outer buffer.
                        np.testing.assert_array_equal(lower, old_lower-23)
                        mask = read_pgm(directory/'corridor_keepout.pgm')
                        core = read_pgm(directory/'corridor_core.pgm')
                        static = read_pgm(directory/'nav.pgm')
                        try:
                            self.assertEqual(mask.shape, (49, 50))
                            self.assertEqual(core.shape, mask.shape)
                            self.assertEqual(descriptor['body_clearance_m'], .15)
                            self.assertEqual(descriptor['buffer_width_m'], 1.)
                            np.testing.assert_array_equal(static, np.where(mask == 0, 254, 0))
                            y, x = np.nonzero(mask[::-1] == 0)
                            exported = set(map(tuple, np.column_stack((x, y))+lower))
                            y, x = np.nonzero(core[::-1] == 0)
                            exported_core = set(map(tuple, np.column_stack((x, y))+lower))
                            expected_core = set(allowed)
                            # Geometric radius in world metres, independent
                            # of image row reversal and old/new origin offsets.
                            for col in range(10):
                                for row in range(9):
                                    candidate = old_lower-3+[col, row]
                                    if any(np.linalg.norm((candidate-np.array(p))*.05) <= .150000001
                                           for p in body):
                                        expected_core.add(tuple(candidate))
                            self.assertEqual(exported_core, expected_core)
                            # Check the separate outer permissions against
                            # direct physical distances, not the production
                            # row-block distance-transform implementation.
                            core_centres = np.asarray(list(expected_core))
                            expected = set()
                            for row, col in np.ndindex(mask.shape):
                                candidate = lower+[col, row]
                                distance = np.linalg.norm((core_centres-candidate)*.05, axis=1).min()
                                if distance <= 1.000000001:
                                    expected.add(tuple(candidate))
                            self.assertEqual(exported, expected)
                            with np.load(directory/'observed_free.npz') as archive:
                                self.assertEqual(set(map(tuple, archive['cells'])), expected)
                            self.assertTrue(all(tuple(np.array(p)+[dx, dy]) in exported_core
                                                for p in body for dx, dy in
                                                ((-3, 0), (3, 0), (0, -3), (0, 3))))
                        finally:
                            mask._mmap.close()
                            core._mmap.close()
                            static._mmap.close()

    def test_reported_edge_strip_and_small_pose_jitter_free_on_two_map_origins(self):
        yaw = math.atan2(*(OBSERVED_FOOTPRINT[2]-OBSERVED_FOOTPRINT[1])[::-1])
        turn = rotation(yaw)
        with tempfile.TemporaryDirectory() as tmp:
            for name, offset in [('start_alpha', np.array([0., 0.])),
                                 ('start_beta', np.array([25., -13.]))]:
                with self.subTest(map=name):
                    actual = OBSERVED_FOOTPRINT + offset
                    actual_center = actual.mean(axis=0)
                    recorded_center = actual_center + turn @ [0., -.06]
                    body = cells(PADDED_FOOTPRINT @ turn.T + recorded_center)
                    road = cells(np.array([[0., -.5], [0., .5], [3., .5], [3., -.5]]) @
                                 turn.T + recorded_center)
                    allowed = body | road
                    physical = cells(actual)
                    edges = set(map(tuple, dwb_edge_cells(actual, .05)))
                    self.assertEqual(len(physical), 186)
                    self.assertEqual(len(physical-allowed), 11)
                    self.assertEqual(len(edges), 41)
                    self.assertEqual(len(edges-allowed), 6)

                    directory = Path(tmp)/name
                    make_grid(directory, offset)
                    descriptor = export_boundary(directory, allowed, body_cells=body)
                    validate_boundary(directory, {'corridor_boundary': descriptor})
                    origin = yaml.safe_load((directory/'nav.yaml').read_text())['origin'][:2]
                    mask = read_pgm(directory/'corridor_keepout.pgm')
                    core = read_pgm(directory/'corridor_core.pgm')
                    static = read_pgm(directory/'nav.pgm')
                    try:
                        grid = BoundaryGrid(np.array(mask[::-1] == 0), .05, origin)
                        core_grid = BoundaryGrid(np.array(core[::-1] == 0), .05, origin)
                        np.testing.assert_array_equal(static[::-1][grid.allowed], 254)
                        np.testing.assert_array_equal(static[::-1][~grid.allowed], 0)
                        # The exact collision snapshot and modest restart pose
                        # variation are now free, including DWB edge samples.
                        for forward, lateral, angle in [(0., 0., 0.), (.02, .02, 3.),
                                                        (-.02, -.02, -3.)]:
                            center = actual_center + turn @ [forward, lateral]
                            heading = yaw+math.radians(angle)
                            self.assertTrue(core_grid.footprint_allowed(*center, heading))
                            self.assertTrue(grid.footprint_allowed(*center, heading))
                            polygon = PADDED_FOOTPRINT @ rotation(heading).T + center
                            edge_centers = (dwb_edge_cells(polygon, .05)+.5)*.05
                            self.assertTrue(core_grid.contains(edge_centers).all())
                            self.assertTrue(grid.contains(edge_centers).all())
                        # Body-only core is unchanged. These locations became
                        # permitted only through the new, separate 1 m buffer.
                        shoulder = (np.array([[-.25, .65], [1., .70], [-1., 0.]]) @
                                     turn.T + recorded_center)
                        self.assertFalse(core_grid.contains(shoulder).any())
                        self.assertTrue(grid.contains(shoulder).all())
                        forbidden = (np.array([[-2., 0.], [1., 1.7]]) @
                                     turn.T + recorded_center)
                        self.assertFalse(grid.contains(forbidden).any())
                        # A live marking still wins the max merge inside the
                        # newly allowed static cells; no runtime erase bubble.
                        position = tuple(np.argwhere(grid.allowed)[0])
                        live = np.zeros_like(grid.allowed, dtype=np.uint8)
                        live[position] = 254
                        merged = np.maximum(live, np.where(grid.allowed, 0, 254))
                        self.assertEqual(merged[position], 254)
                    finally:
                        mask._mmap.close()
                        core._mmap.close()
                        static._mmap.close()

    def test_boundary_reexport_reuses_core_geometry_for_both_map_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, tilted in [('clearance_level', False), ('clearance_tilted', True)]:
                with self.subTest(map=name):
                    record = make_recording(root, name, tilted=tilted)
                    save_recording(record)
                    source_before = digest_tree(record['version'])
                    cache = root/name/'cache'
                    with patch.object(maps, 'export_boundary', side_effect=RuntimeError('stop after core')):
                        with self.assertRaisesRegex(RuntimeError, 'stop after core'):
                            maps.prepare(record['version'], cache)
                    core = next(cache.glob('original-go2-core-*'))
                    core_before = digest_tree(core)
                    with patch.object(maps, 'trace_archive', side_effect=AssertionError('must reuse core')):
                        final = maps.prepare(record['version'], cache)
                    self.assertEqual(digest_tree(core), core_before)
                    self.assertEqual((core/'map.pcd').stat().st_ino, (final/'map.pcd').stat().st_ino)
                    meta = yaml.safe_load((final/'metadata.yaml').read_text())
                    validate_boundary(final, meta)
                    with patch.object(maps, 'trace_archive', side_effect=AssertionError('cached geometry')), \
                            patch.object(maps, 'export_boundary', side_effect=AssertionError('cached boundary')):
                        self.assertEqual(maps.prepare(record['version'], cache), final)
                    self.assertEqual(digest_tree(record['version']), source_before)


if __name__ == '__main__':
    unittest.main()
